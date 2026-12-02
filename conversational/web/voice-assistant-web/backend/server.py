import os
import re
import platform
import uvicorn
from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import (
    Frame,
    InputAudioRawFrame,
    LLMTextFrame,
    OutputAudioRawFrame,
    TranscriptionFrame,
    UserStartedSpeakingFrame,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import PipelineRunner
from pipecat.transcriptions.language import Language
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.workers.runner import WorkerRunner
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.serializers.base_serializer import FrameSerializer
from pipecat.services.openai.llm import OpenAILLMService
from pipecat.services.whisper.stt import WhisperSTTServiceMLX
from pipecat.transports.websocket.fastapi import (
    FastAPIWebsocketParams,
    FastAPIWebsocketTransport,
)

from phonon_tts_service import PhononTTSService

app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

SYSTEM_PROMPT = (
    "/no_think\n"
    "Eres un asistente de voz conversacional en español. "
    "Responde de forma directa, natural y concisa en 1 a 3 frases cortas. "
    "No uses listas, viñetas, asteriscos, emojis ni formato Markdown,"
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
        
class RawPCMSerializer(FrameSerializer):
    """Serializa directamente frames de audio PCM crudo (16k entrada / 24k salida)."""

    async def serialize(self, frame: Frame) -> str | bytes | None:
        if isinstance(frame, OutputAudioRawFrame):
            return frame.audio
        return None

    async def deserialize(self, data: str | bytes) -> Frame | None:
        if isinstance(data, bytes):
            return InputAudioRawFrame(audio=data, sample_rate=16000, num_channels=1)
        return None


class TranscriptBridge(FrameProcessor):
    """Envía transcripciones y eventos de interrupción al cliente React por WebSocket."""

    def __init__(self, websocket: WebSocket):
        super().__init__()
        self._ws = websocket

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)

        if isinstance(frame, UserStartedSpeakingFrame):
            await self._ws.send_json({"type": "interruption"})
        elif isinstance(frame, TranscriptionFrame) and frame.text.strip():
            await self._ws.send_json({
                "type": "transcript",
                "role": "user",
                "text": frame.text.strip(),
            })
        elif isinstance(frame, LLMTextFrame) and frame.text:
            clean = re.sub(r"</?think>", "", frame.text)
            if clean:
                await self._ws.send_json({
                    "type": "transcript",
                    "role": "assistant",
                    "text": clean,
                })

        await self.push_frame(frame, direction)


@app.websocket("/ws")
async def websocket_endpoint(websocket: WebSocket):
    await websocket.accept()

    vad = SileroVADAnalyzer(
        params=VADParams(confidence=0.8, start_secs=0.2, stop_secs=0.2, min_volume=0.6)
    )

    transport = FastAPIWebsocketTransport(
        websocket=websocket,
        params=FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            audio_in_sample_rate=16000,
            audio_out_sample_rate=24000,
            add_wav_header=False,
            serializer=RawPCMSerializer(),
        ),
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

    llm = OpenAILLMService(
        api_key="ollama",
        base_url=os.getenv("LLM_BASE_URL", "http://localhost:11434/v1"),
        settings=OpenAILLMService.Settings(
            model=os.getenv("LLM_MODEL", "gemma3:4b"),
        ),
    )

    tts = PhononTTSService()

    context = LLMContext(messages=[{"role": "system", "content": SYSTEM_PROMPT}])
    context_aggregator = LLMContextAggregatorPair(
        context,
        user_params=LLMUserAggregatorParams(vad_analyzer=vad),
    )

    bridge = TranscriptBridge(websocket)

    pipeline = Pipeline([
        transport.input(),
        stt,
        TranscriptBridge(websocket),   # Instancia 1: captura TranscriptionFrame
        context_aggregator.user(),
        llm,
        TranscriptBridge(websocket),   # Instancia 2: captura LLMTextFrame
        tts,
        transport.output(),
        context_aggregator.assistant(),
    ])

    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(
            allow_interruptions=True,
            audio_in_sample_rate=16000,
            audio_out_sample_rate=24000,
        ),
    )

    runner = WorkerRunner()
    await runner.add_workers(worker)
    await runner.run()


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8765)
