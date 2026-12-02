import { useEffect, useRef, useState } from "react";
import { Mic, MicOff } from "lucide-react";
import { AudioSpectrum } from "./components/AudioSpectrum";

interface ChatMessage {
  id: string;
  role: "user" | "assistant";
  text: string;
}

export default function App() {
  const [isActive, setIsActive] = useState(false);
  const [status, setStatus] = useState<"idle" | "listening" | "speaking">("idle");
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [analyser, setAnalyser] = useState<AnalyserNode | null>(null);

  const wsRef = useRef<WebSocket | null>(null);
  const inputCtxRef = useRef<AudioContext | null>(null);
  const outputCtxRef = useRef<AudioContext | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const activeSourcesRef = useRef<AudioBufferSourceNode[]>([]);
  const nextPlayTimeRef = useRef<number>(0);
  const chatEndRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const stopPlayback = () => {
    activeSourcesRef.current.forEach((src) => {
      try {
        src.stop();
      } catch {}
    });
    activeSourcesRef.current = [];
    if (outputCtxRef.current) {
      nextPlayTimeRef.current = outputCtxRef.current.currentTime;
    }
  };

  const playPcm24k = (arrayBuffer: ArrayBuffer) => {
    const ctx = outputCtxRef.current;
    if (!ctx) return;

    const int16 = new Int16Array(arrayBuffer);
    const float32 = new Float32Array(int16.length);
    for (let i = 0; i < int16.length; i++) {
      float32[i] = int16[i] / 32768;
    }

    const buffer = ctx.createBuffer(1, float32.length, 24000);
    buffer.copyToChannel(float32, 0);

    const source = ctx.createBufferSource();
    source.buffer = buffer;
    source.connect(ctx.destination);

    const startTime = Math.max(ctx.currentTime, nextPlayTimeRef.current);
    source.start(startTime);
    nextPlayTimeRef.current = startTime + buffer.duration;
    activeSourcesRef.current.push(source);
    setStatus("speaking");

    source.onended = () => {
      activeSourcesRef.current = activeSourcesRef.current.filter((s) => s !== source);
      if (activeSourcesRef.current.length === 0) {
        setStatus("listening");
      }
    };
  };

  const startSession = async () => {
    const ws = new WebSocket("ws://localhost:8765/ws");
    ws.binaryType = "arraybuffer";
    wsRef.current = ws;

    outputCtxRef.current = new AudioContext({ sampleRate: 24000 });
    nextPlayTimeRef.current = 0;

    ws.onmessage = (event) => {
      if (event.data instanceof ArrayBuffer) {
        playPcm24k(event.data);
        return;
      }

      const msg = JSON.parse(event.data);
      if (msg.type === "interruption") {
        stopPlayback();
        setStatus("listening");
        return;
      }

      if (msg.type === "transcript") {
        setMessages((prev) => {
          const last = prev[prev.length - 1];
          if (msg.role === "assistant" && last && last.role === "assistant") {
            return [...prev.slice(0, -1), { ...last, text: last.text + msg.text }];
          }
          return [...prev, { id: crypto.randomUUID(), role: msg.role, text: msg.text }];
        });
      }
    };

    const inputCtx = new AudioContext({ sampleRate: 16000 });
    inputCtxRef.current = inputCtx;

    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        sampleRate: 16000,
        echoCancellation: true,
        noiseSuppression: true,
      },
    });
    streamRef.current = stream;

    const source = inputCtx.createMediaStreamSource(stream);
    const analyserNode = inputCtx.createAnalyser();
    analyserNode.fftSize = 256;
    source.connect(analyserNode);
    setAnalyser(analyserNode);

    const processor = inputCtx.createScriptProcessor(2048, 1, 1);
    processor.onaudioprocess = (e) => {
      if (ws.readyState !== WebSocket.OPEN) return;
      const input = e.inputBuffer.getChannelData(0);
      const srcRate = inputCtx.sampleRate;
      const targetRate = 16000;

      // Downsampling si el navegador abrió el micrófono a 44.1k o 48k
      const ratio = srcRate / targetRate;
      const outLength = Math.floor(input.length / ratio);
      const pcm16 = new Int16Array(outLength);

      for (let i = 0; i < outLength; i++) {
        const sample = input[Math.floor(i * ratio)];
        const s = Math.max(-1, Math.min(1, sample));
        pcm16[i] = s < 0 ? s * 0x8000 : s * 0x7fff;
      }
      ws.send(pcm16.buffer);
    };

    source.connect(processor);
    processor.connect(inputCtx.destination);

    setIsActive(true);
    setStatus("listening");
  };

  const stopSession = () => {
    stopPlayback();
    wsRef.current?.close();
    streamRef.current?.getTracks().forEach((t) => t.stop());
    inputCtxRef.current?.close();
    outputCtxRef.current?.close();
    setAnalyser(null);
    setIsActive(false);
    setStatus("idle");
  };

  return (
    <div style={styles.container}>
      <header style={styles.visualizerSection}>
        <div style={styles.badge}>
          {status === "idle" && "En espera"}
          {status === "listening" && "Escuchando..."}
          {status === "speaking" && "Asistente hablando..."}
        </div>

        <AudioSpectrum analyser={analyser} isListening={isActive} />

        <button
          onClick={isActive ? stopSession : startSession}
          style={{
            ...styles.micButton,
            backgroundColor: isActive ? "#ef4444" : "#0284c7",
          }}
        >
          {isActive ? <MicOff size={20} /> : <Mic size={20} />}
          <span>{isActive ? "Detener" : "Iniciar conversación"}</span>
        </button>
      </header>

      <main style={styles.chatSection}>
        {messages.length === 0 ? (
          <p style={styles.placeholder}>
            Pulsa «Iniciar conversación» y empieza a hablar. La transcripción aparecerá aquí.
          </p>
        ) : (
          messages.map((m) => (
            <div
              key={m.id}
              style={{
                ...styles.bubble,
                alignSelf: m.role === "user" ? "flex-end" : "flex-start",
                backgroundColor: m.role === "user" ? "#0284c7" : "#1e293b",
              }}
            >
              <small style={styles.roleLabel}>
                {m.role === "user" ? "Tú" : "Asistente"}
              </small>
              <div>{m.text}</div>
            </div>
          ))
        )}
        <div ref={chatEndRef} />
      </main>
    </div>
  );
}

const styles: Record<string, React.CSSProperties> = {
  container: {
    display: "flex",
    flexDirection: "column",
    height: "100vh",
    backgroundColor: "#0f172a",
    color: "#f8fafc",
    fontFamily: "system-ui, -apple-system, sans-serif",
  },
  visualizerSection: {
    display: "flex",
    flexDirection: "column",
    alignItems: "center",
    justifyContent: "center",
    padding: "2rem 1rem",
    borderBottom: "1px solid #1e293b",
    gap: "1rem",
  },
  badge: {
    fontSize: "0.85rem",
    color: "#94a3b8",
    letterSpacing: "0.04em",
    textTransform: "uppercase",
  },
  micButton: {
    display: "flex",
    alignItems: "center",
    gap: "0.5rem",
    padding: "0.75rem 1.5rem",
    borderRadius: "9999px",
    border: "none",
    color: "#fff",
    fontWeight: 600,
    cursor: "pointer",
  },
  chatSection: {
    flex: 1,
    overflowY: "auto",
    padding: "1.5rem",
    display: "flex",
    flexDirection: "column",
    gap: "0.75rem",
    maxWidth: "760px",
    width: "100%",
    margin: "0 auto",
  },
  placeholder: {
    textAlign: "center",
    color: "#64748b",
    marginTop: "2rem",
  },
  bubble: {
    maxWidth: "75%",
    padding: "0.75rem 1rem",
    borderRadius: "1rem",
    lineHeight: 1.45,
  },
  roleLabel: {
    display: "block",
    fontSize: "0.7rem",
    opacity: 0.7,
    marginBottom: "0.2rem",
  },
};
