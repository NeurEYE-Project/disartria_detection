from pipecat.frames.frames import TranscriptionFrame, TextFrame, UserStartedSpeakingFrame, UserStoppedSpeakingFrame
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor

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