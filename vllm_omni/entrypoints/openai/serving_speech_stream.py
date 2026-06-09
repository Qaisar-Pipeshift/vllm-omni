"""WebSocket handler for streaming text input TTS.

Accepts text incrementally via WebSocket, buffers and splits at sentence
boundaries, and generates audio per sentence using the existing TTS pipeline.

Protocol (one connection may carry MULTIPLE sequential turns):
    Client -> Server:
        {"type": "session.config", ...}   # Start a turn (sent first, once per turn)
        {"type": "input.text", "text": "..."} # Text chunks
        {"type": "input.done"}            # End of input for this turn
        {"type": "session.close"}         # End the whole session (optional)

    Server -> Client:
        {"type": "audio.start", "sentence_index": 0, "sentence_text": "...", "format": "wav"}
        <binary frame: audio bytes>
        {"type": "audio.done", "sentence_index": 0}
        {"type": "session.done", "total_sentences": N}  # Turn done; socket stays OPEN
        {"type": "error", "message": "..."}

After ``session.done`` the connection stays open and the server waits for the
next ``session.config``. The client ends the session by sending
``session.close`` or closing the socket; the server then performs a graceful
WebSocket close with code 1000. Error / abnormal terminations close with a
non-1000 code (1011) so the client can distinguish a normal end from a fault.
"""

import asyncio
import json
import os
from contextlib import aclosing

from fastapi import WebSocket, WebSocketDisconnect
from pydantic import ValidationError
from vllm.logger import init_logger

from vllm_omni.entrypoints.openai.protocol.audio import (
    OpenAICreateSpeechRequest,
    StreamingSpeechSessionConfig,
)
from vllm_omni.entrypoints.openai.serving_speech import OmniOpenAIServingSpeech
from vllm_omni.entrypoints.openai.text_splitter import (
    SPLIT_CLAUSE,
    SPLIT_SENTENCE,
    SentenceSplitter,
)

logger = init_logger(__name__)

def _env_float(name: str, default: float) -> float:
    """Read a float from the environment, falling back to default if unset/invalid."""
    raw = os.environ.get(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return float(raw)
    except ValueError:
        logger.warning("Ignoring invalid %s=%r; using default %.1f", name, raw, default)
        return default


# Timeouts (seconds). Overridable via env so they can be tuned per deployment
# without rebuilding. Defaults preserve the original upstream behaviour, except
# the new between-turn idle which defaults to 5 min so a live call can pause
# between utterances without the socket being reaped.
_DEFAULT_IDLE_TIMEOUT = _env_float("VLLM_OMNI_TTS_IDLE_TIMEOUT", 30.0)
_DEFAULT_CONFIG_TIMEOUT = _env_float("VLLM_OMNI_TTS_CONFIG_TIMEOUT", 10.0)
_DEFAULT_SESSION_IDLE_TIMEOUT = _env_float("VLLM_OMNI_TTS_SESSION_IDLE_TIMEOUT", 300.0)
_PCM_SAMPLE_RATE = 24000
_MAX_CONFIG_MESSAGE_SIZE = 4 * 1024 * 1024  # allow large ref_audio payloads
_MAX_INPUT_TEXT_MESSAGE_SIZE = 128 * 1024


class OmniStreamingSpeechHandler:
    """Handles WebSocket sessions for streaming text-input TTS.

    A WebSocket connection may carry multiple sequential turns. Each turn is
    ``session.config`` -> ``input.text*`` -> ``input.done`` (answered with
    ``session.done``); after a turn the socket stays open for the next
    ``session.config``. Text is split at sentence boundaries and audio is
    generated per sentence using the existing OmniOpenAIServingSpeech pipeline.

    Args:
        speech_service: The existing TTS serving instance (reused for
            validation and audio generation).
        idle_timeout: Max seconds to wait for the next message *within* a turn
            (e.g. between input.text chunks) before closing. Env override:
            VLLM_OMNI_TTS_IDLE_TIMEOUT.
        config_timeout: Max seconds to wait for the very first session.config.
            Env override: VLLM_OMNI_TTS_CONFIG_TIMEOUT.
        session_idle_timeout: Max seconds to wait *between* turns for the next
            session.config before closing. Defaults to 300s so a live call can
            pause between utterances. Env override:
            VLLM_OMNI_TTS_SESSION_IDLE_TIMEOUT.
    """

    def __init__(
        self,
        speech_service: OmniOpenAIServingSpeech,
        idle_timeout: float = _DEFAULT_IDLE_TIMEOUT,
        config_timeout: float = _DEFAULT_CONFIG_TIMEOUT,
        session_idle_timeout: float = _DEFAULT_SESSION_IDLE_TIMEOUT,
    ) -> None:
        self._speech_service = speech_service
        self._idle_timeout = idle_timeout
        self._config_timeout = config_timeout
        self._session_idle_timeout = session_idle_timeout

    async def handle_session(self, websocket: WebSocket) -> None:
        """Main loop for a WebSocket connection.

        Handles one or more sequential turns on the same connection. After each
        ``input.done`` the server emits ``session.done`` and keeps the socket
        open, looping back to wait for the next ``session.config``. The session
        ends with a graceful close (code 1000) when the client sends
        ``session.close``, closes the socket, or goes idle past the timeout.
        """
        await websocket.accept()

        first_turn = True
        try:
            while True:
                # 1. Wait for the next session.config (or session.close to end).
                #    The first turn uses the short config_timeout; later turns
                #    use the longer session_idle_timeout so a live call can have
                #    natural gaps between utterances.
                config = await self._receive_config(
                    websocket,
                    timeout=self._config_timeout if first_turn else self._session_idle_timeout,
                )
                if config is None:
                    # _receive_config already closed the socket (client sent
                    # session.close, a timeout fired, or the config was invalid).
                    return
                first_turn = False

                # Validate model if specified
                if config.model and hasattr(self._speech_service, "_check_model"):
                    error = await self._speech_service._check_model(
                        OpenAICreateSpeechRequest(input="ping", model=config.model)
                    )
                    if error is not None:
                        await self._send_error(websocket, str(error))
                        await websocket.close(code=1011)
                        return

                boundary_re = SPLIT_CLAUSE if config.split_granularity == "clause" else SPLIT_SENTENCE
                splitter = SentenceSplitter(boundary_re=boundary_re)
                sentence_index = 0

                # 2. Receive text chunks until input.done ends this turn.
                turn_active = True
                while turn_active:
                    try:
                        raw = await asyncio.wait_for(
                            websocket.receive_text(),
                            timeout=self._idle_timeout,
                        )
                    except asyncio.TimeoutError:
                        await self._send_error(websocket, "Idle timeout: no message received")
                        await websocket.close(code=1000)
                        return

                    if len(raw) > _MAX_INPUT_TEXT_MESSAGE_SIZE:
                        await self._send_error(websocket, "input.text message too large")
                        continue

                    try:
                        msg = json.loads(raw)
                    except json.JSONDecodeError:
                        await self._send_error(websocket, "Invalid JSON message")
                        continue

                    if not isinstance(msg, dict):
                        await self._send_error(websocket, "WebSocket messages must be JSON objects")
                        continue

                    msg_type = msg.get("type")

                    if msg_type == "input.text":
                        text = msg.get("text", "")
                        if not isinstance(text, str):
                            await self._send_error(websocket, "input.text requires a string value")
                            continue
                        sentences = splitter.add_text(text)
                        for sentence in sentences:
                            await self._generate_and_send(websocket, config, sentence, sentence_index)
                            sentence_index += 1

                    elif msg_type == "input.done":
                        # Flush remaining buffer
                        remaining = splitter.flush()
                        if remaining:
                            await self._generate_and_send(websocket, config, remaining, sentence_index)
                            sentence_index += 1

                        # Send session.done and end THIS turn, but keep the
                        # socket open for the next session.config.
                        await websocket.send_json(
                            {
                                "type": "session.done",
                                "total_sentences": sentence_index,
                            }
                        )
                        turn_active = False

                    elif msg_type == "session.close":
                        # Client is done with the whole session: close cleanly.
                        await websocket.close(code=1000)
                        return

                    else:
                        await self._send_error(
                            websocket,
                            f"Unknown message type: {msg_type}",
                        )

        except WebSocketDisconnect:
            logger.info("Streaming speech: client disconnected")
        except Exception as e:
            logger.exception("Streaming speech session error: %s", e)
            try:
                await self._send_error(websocket, f"Internal error: {e}")
                await websocket.close(code=1011)
            except Exception:
                logger.debug("Failed to send error to streaming speech client", exc_info=True)

    async def _receive_config(
        self,
        websocket: WebSocket,
        timeout: float | None = None,
    ) -> StreamingSpeechSessionConfig | None:
        """Wait for and validate the next session.config message.

        Returns the parsed config, or None if the session should end. In the
        None case this method has already closed the socket: code 1000 for a
        clean end (session.close or timeout), 1011 for an invalid message.
        """
        if timeout is None:
            timeout = self._config_timeout
        try:
            raw = await asyncio.wait_for(
                websocket.receive_text(),
                timeout=timeout,
            )
        except asyncio.TimeoutError:
            await self._send_error(websocket, "Timeout waiting for session.config")
            await websocket.close(code=1000)
            return None

        if len(raw) > _MAX_CONFIG_MESSAGE_SIZE:
            await self._send_error(websocket, "session.config message too large")
            await websocket.close(code=1011)
            return None

        try:
            msg = json.loads(raw)
        except json.JSONDecodeError:
            await self._send_error(websocket, "Invalid JSON in session.config")
            await websocket.close(code=1011)
            return None

        if not isinstance(msg, dict):
            await self._send_error(websocket, "session.config must be a JSON object")
            await websocket.close(code=1011)
            return None

        msg_type = msg.get("type")

        # Allow the client to end the whole session cleanly between turns.
        if msg_type == "session.close":
            await websocket.close(code=1000)
            return None

        if msg_type != "session.config":
            await self._send_error(
                websocket,
                f"Expected session.config, got: {msg_type}",
            )
            await websocket.close(code=1011)
            return None

        try:
            config = StreamingSpeechSessionConfig(**{k: v for k, v in msg.items() if k != "type"})
        except ValidationError as e:
            await self._send_error(websocket, f"Invalid session config: {e}")
            await websocket.close(code=1011)
            return None

        return config

    async def _generate_and_send(
        self,
        websocket: WebSocket,
        config: StreamingSpeechSessionConfig,
        sentence_text: str,
        sentence_index: int,
    ) -> None:
        """Generate audio for a single sentence and send it over WebSocket."""
        response_format = config.response_format or "wav"

        request = OpenAICreateSpeechRequest(
            input=sentence_text,
            model=config.model,
            voice=config.voice,
            task_type=config.task_type,
            language=config.language,
            instructions=config.instructions,
            response_format=response_format,
            speed=config.speed,
            max_new_tokens=config.max_new_tokens,
            initial_codec_chunk_frames=config.initial_codec_chunk_frames,
            ref_audio=config.ref_audio,
            ref_text=config.ref_text,
            x_vector_only_mode=config.x_vector_only_mode,
            speaker_embedding=config.speaker_embedding,
            stream=config.stream_audio,
        )

        start_payload = {
            "type": "audio.start",
            "sentence_index": sentence_index,
            "sentence_text": sentence_text,
            "format": response_format,
        }
        if config.stream_audio and response_format == "pcm":
            start_payload["sample_rate"] = _PCM_SAMPLE_RATE
        await websocket.send_json(start_payload)

        total_bytes = 0
        generation_failed = False
        request_id = None
        try:
            if config.stream_audio:
                request_id, generator, _ = await self._speech_service._prepare_speech_generation(request)
                async with aclosing(self._speech_service._generate_pcm_chunks(generator, request_id)) as stream:
                    async for chunk in stream:
                        total_bytes += len(chunk)
                        await websocket.send_bytes(chunk)
            else:
                audio_bytes, _ = await self._speech_service._generate_audio_bytes(request)
                total_bytes = len(audio_bytes)
                await websocket.send_bytes(audio_bytes)
        except WebSocketDisconnect:
            if request_id is not None:
                try:
                    await self._speech_service.engine_client.abort(request_id)
                except Exception:
                    logger.debug("Failed to abort streaming speech request %s", request_id, exc_info=True)
            raise
        except Exception as e:
            generation_failed = True
            logger.error("Generation failed for sentence %d: %s", sentence_index, e)
            await self._send_error(websocket, f"Generation failed for sentence {sentence_index}: {e}")
        finally:
            try:
                await websocket.send_json(
                    {
                        "type": "audio.done",
                        "sentence_index": sentence_index,
                        "total_bytes": total_bytes,
                        "error": generation_failed,
                    }
                )
            except Exception:
                logger.debug("Failed to send audio.done for sentence %d", sentence_index, exc_info=True)

    @staticmethod
    async def _send_error(websocket: WebSocket, message: str) -> None:
        """Send an error message to the client."""
        try:
            await websocket.send_json(
                {
                    "type": "error",
                    "message": message,
                }
            )
        except Exception:
            pass  # Connection may already be closed; safe to ignore
