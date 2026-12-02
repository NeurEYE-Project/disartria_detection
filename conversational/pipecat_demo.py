import asyncio
import os
import platform
from dotenv import load_dotenv

from pipecat.services.ollama.llm import OLLamaLLMService
from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.task import PipelineParams
from pipecat.processors.aggregators.llm_response_universal import LLMContextAggregatorPair
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.whisper.stt import Model, WhisperSTTService
from pipecat.transports.local.audio import LocalAudioTransport, LocalAudioTransportParams
from pipecat.transcriptions.language import Language
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.workers.runner import WorkerRunner
from phonon_tts_service import PhononTTSService

from pipecat.frames.frames import TranscriptionFrame, TextFrame, UserStartedSpeakingFrame, UserStoppedSpeakingFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor


from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)

load_dotenv()

SYSTEM_PROMPT = (
    "/no_think\n"
    "Eres un asistente de voz conversacional en español. "
    "Responde de forma directa, natural y concisa en 1 a 3 frases cortas. "
    "No uses listas, viñetas, asteriscos, emojis ni formato Markdown, "
    "ya que tu respuesta se leerá en voz alta en tiempo real."
)


class DebugLogger(FrameProcessor):
    async def process_frame(self, frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, UserStartedSpeakingFrame):
            print("\n🎙️  [VAD] Escuchando...")
        elif isinstance(frame, UserStoppedSpeakingFrame):
            print("⏸️  [VAD] Fin de turno, transcribiendo...")
        elif isinstance(frame, TranscriptionFrame):
            print(f"📝 [STT] Usuario: {frame.text}")
        elif isinstance(frame, TextFrame):
            print(frame.text, end="", flush=True)
        await self.push_frame(frame, direction)

async def main():
    # 1. Transporte de audio local con Silero VAD para barge-in (interrupciones)
    vad = SileroVADAnalyzer(
        params=VADParams(
            confidence=0.85,
            start_secs=0.25,
            stop_secs=0.2,
            min_volume=0.75,
        )
    )
    transport = LocalAudioTransport(
        LocalAudioTransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_in_sample_rate=16000,
            audio_out_sample_rate=24000,
            input_device_index=0,
            output_device_index=1,  # Sustituye por el índice real de salida
        )
    )

    # 2. STT: Faster-Whisper en GPU (RTX 3090)
    if platform.system() == "Darwin":
        from pipecat.services.whisper.stt import MLXModel, WhisperSTTServiceMLX

        stt = WhisperSTTServiceMLX(
            settings=WhisperSTTServiceMLX.Settings(
                model=MLXModel.LARGE_V3_TURBO,
                language=Language.ES,
            )
        )
    else:
        from pipecat.services.whisper.stt import Model, WhisperSTTService

        stt = WhisperSTTService(
            device="cuda",
            compute_type="float16",
            settings=WhisperSTTService.Settings(
                model=Model.LARGE_V3_TURBO,
                language=Language.ES,
            ),
        )

    # 3. LLM: Gemma-3-4B servido localmente (Ollama / llama.cpp / vLLM)
    llm = OpenAILLMService(
        api_key="local-no-key",
        base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
        settings=OpenAILLMService.Settings(
            model=os.getenv("LLM_MODEL", "gemma3:4b"),
        ),
    )

    # 4. TTS: Phonon 40M en español (streaming chunk a chunk)
    tts = PhononTTSService(
        model="hf://gradium/phonon-40m-es",
        lang="es",
        quant="q8",
    )

    # Contexto conversacional
    context = LLMContext(
        messages=[{"role": "system", "content": SYSTEM_PROMPT}]
    )
    context_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(vad_analyzer=vad),
    )

    # 5. Grafo de procesamiento en streaming
    pipeline = Pipeline(
        [
            transport.input(),               # Micrófono + VAD
            stt,                             # Audio -> Texto (Faster-Whisper)
            DebugLogger(),                   # Log de eventos y transcripciones
            context_aggregator.user(),       # Añade turno del usuario al historial
            llm,                             # Texto -> Stream de tokens (Gemma-3-4B)
            DebugLogger(),                   # Log de eventos y transcripciones
            tts,                             # Frases -> Chunks de audio (Phonon)
            transport.output(),              # Altavoz (se corta si transport.input() detecta voz)
            context_aggregator.assistant(),  # Guarda respuesta en historial
        ]
    )

    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(
            allow_interruptions=True,
            enable_metrics=True,
        ),
    )

    runner = WorkerRunner()
    await runner.add_workers(worker)
    await runner.run()


if __name__ == "__main__":
    asyncio.run(main())