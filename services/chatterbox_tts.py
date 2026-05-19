import asyncio
import threading
from collections.abc import AsyncGenerator
from dataclasses import dataclass

import numpy as np
from loguru import logger

from pipecat.audio.utils import create_stream_resampler
from pipecat.frames.frames import ErrorFrame, Frame, TTSAudioRawFrame
from pipecat.services.settings import TTSSettings
from pipecat.services.tts_service import TTSService
from pipecat.transcriptions.language import Language
from pipecat.utils.tracing.service_decorators import traced_tts

try:
    from mlx_audio.tts.utils import load_model
except ModuleNotFoundError as e:
    logger.error(f"Exception: {e}")
    logger.error("Install mlx-audio: pip install mlx-audio")
    raise Exception(f"Missing module: {e}")


CHATTERBOX_SAMPLE_RATE = 24000


@dataclass
class ChatterboxTTSSettings(TTSSettings):
    pass


class ChatterboxTTSService(TTSService):
    """Local TTS using Chatterbox via mlx-audio on Apple Silicon.

    Supports both the English-only Turbo model and the multilingual model.
    Use set_language() to switch languages at runtime (multilingual model only).

    The model is loaded and run on a dedicated worker thread to keep MLX GPU
    streams on a single thread (MLX streams are thread-local).
    """

    Settings = ChatterboxTTSSettings
    _settings: Settings

    def __init__(
        self,
        *,
        model_id: str = "mlx-community/Chatterbox-Turbo-TTS-fp16",
        ref_audio: str | None = None,
        exaggeration: float = 0.5,
        lang_code: str = "en",
        settings: Settings | None = None,
        **kwargs,
    ):
        default_settings = self.Settings(
            model=model_id,
            voice=None,
            language=Language.EN,
        )

        if settings is not None:
            default_settings.apply_update(settings)

        super().__init__(
            push_start_frame=True,
            push_stop_frames=True,
            settings=default_settings,
            **kwargs,
        )

        self._model_id = model_id
        self._ref_audio = ref_audio
        self._exaggeration = exaggeration
        self._lang_code = lang_code
        self._model = None
        self._model_lock = threading.Lock()
        self._resampler = create_stream_resampler()

    def set_language(self, lang_code: str):
        """Switch TTS language at runtime (e.g. 'hi' for Hindi, 'en' for English)."""
        self._lang_code = lang_code
        logger.info(f"TTS language set to: {lang_code}")

    def _ensure_model(self):
        if self._model is None:
            with self._model_lock:
                if self._model is None:
                    logger.info(f"Loading Chatterbox model: {self._model_id}")
                    self._model = load_model(self._model_id)
                    logger.info("Chatterbox model loaded")

    def _synthesize_blocking(self, text: str, lang_code: str) -> list[np.ndarray]:
        """Run synthesis on the calling thread. Model load + generate stay on
        the same thread so MLX GPU streams are consistent."""
        self._ensure_model()

        generate_kwargs = {"text": text, "lang_code": lang_code}
        if self._ref_audio:
            generate_kwargs["audio_prompt_path"] = self._ref_audio

        audio_chunks = []
        for result in self._model.generate(**generate_kwargs):
            if hasattr(result, "audio") and result.audio is not None:
                audio_np = np.array(result.audio, dtype=np.float32)
                if audio_np.ndim > 1:
                    audio_np = audio_np.squeeze()
                audio_chunks.append(audio_np)

        return audio_chunks

    def can_generate_metrics(self) -> bool:
        return True

    @traced_tts
    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        logger.debug(f"{self}: Generating TTS [{text}]")

        try:
            await self.start_tts_usage_metrics(text)

            lang_code = self._lang_code
            chunks = await asyncio.to_thread(self._synthesize_blocking, text, lang_code)

            if not chunks:
                yield ErrorFrame(error="Chatterbox produced no audio")
                return

            await self.stop_ttfb_metrics()

            for audio_np in chunks:
                samples = np.clip(audio_np, -1.0, 1.0)
                audio_int16 = (samples * 32767).astype(np.int16).tobytes()
                audio_data = await self._resampler.resample(
                    audio_int16, CHATTERBOX_SAMPLE_RATE, self.sample_rate
                )

                yield TTSAudioRawFrame(
                    audio=audio_data,
                    sample_rate=self.sample_rate,
                    num_channels=1,
                    context_id=context_id,
                )

        except Exception as e:
            logger.error(f"Chatterbox TTS error: {e}")
            yield ErrorFrame(error=f"Chatterbox TTS error: {e}")
        finally:
            await self.stop_ttfb_metrics()
