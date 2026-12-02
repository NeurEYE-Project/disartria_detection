import asyncio
from typing import AsyncGenerator, Optional
import numpy as np
import ptts
import re

from pipecat.frames.frames import (
    ErrorFrame,
    Frame,
    TTSAudioRawFrame,
    TTSStartedFrame,
    TTSStoppedFrame,
)
from pipecat.services.tts_service import TTSService
from pipecat.services.settings import TTSSettings


class PhononTTSService(TTSService):
    def __init__(
        self,
        *,
        model: str = "hf://gradium/phonon-40m-es",
        lang: str = "es",
        voice: Optional[str] = None,
        quant: str = "q8",
        **kwargs,
    ):
        self._tts = ptts.TTS(model, lang=lang, quant=quant)
        resolved_voice = voice or (self._tts.voices[0] if self._tts.voices else None)
        self._voice = resolved_voice
        self._target_sr = int(getattr(self._tts, "sample_rate", 24000))
        super().__init__(
            sample_rate=self._target_sr,
            settings=TTSSettings(
                model=model,
                voice=resolved_voice,
                language=lang,
            ),
            **kwargs,
        )
    def can_generate_metrics(self) -> bool:
        return True

    async def run_tts(self, text: str, context_id: str) -> AsyncGenerator[Frame, None]:
        clean_text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
        clean_text = clean_text.replace("<think>", "").replace("</think>", "")
        clean_text = clean_text.replace("<no_think>", "").replace("</no_think>", "")
        clean_text = clean_text.replace("*", "").replace("#", "").strip()
        if not clean_text:
            return

        yield TTSStartedFrame(context_id=context_id)
        await self.start_ttfb_metrics()

        try:
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue[Optional[tuple[bytes, int]]] = asyncio.Queue()

            def _produce_chunks():
                try:
                    with self._tts.stream(clean_text, voice=self._voice) as audio_stream:
                        sr = getattr(audio_stream, "sample_rate", self._target_sr)
                        for pcm_f32 in audio_stream:
                            pcm_i16 = (np.clip(pcm_f32, -1.0, 1.0) * 32767.0).astype(np.int16)
                            loop.call_soon_threadsafe(queue.put_nowait, (pcm_i16.tobytes(), sr))
                finally:
                    loop.call_soon_threadsafe(queue.put_nowait, None)

            producer_task = asyncio.create_task(asyncio.to_thread(_produce_chunks))
            first_chunk = True

            while True:
                item = await queue.get()
                if item is None:
                    break
                raw_bytes, sr = item
                if first_chunk:
                    await self.stop_ttfb_metrics()
                    first_chunk = False
                yield TTSAudioRawFrame(
                    audio=raw_bytes,
                    sample_rate=sr,
                    num_channels=1,
                    context_id=context_id,
                )

            await producer_task
        except asyncio.CancelledError:
            raise
        except Exception as e:
            yield ErrorFrame(f"Error en Phonon TTS: {e}")
        finally:
            yield TTSStoppedFrame(context_id=context_id)