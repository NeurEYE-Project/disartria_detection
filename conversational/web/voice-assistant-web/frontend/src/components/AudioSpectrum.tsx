import { useEffect, useRef } from "react";

interface AudioSpectrumProps {
  analyser: AnalyserNode | null;
  isListening: boolean;
}

export function AudioSpectrum({ analyser, isListening }: AudioSpectrumProps) {
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let animationId: number;
    const bufferLength = analyser ? analyser.frequencyBinCount : 64;
    const dataArray = new Uint8Array(bufferLength);

    const render = () => {
      animationId = requestAnimationFrame(render);
      const { width, height } = canvas;
      ctx.clearRect(0, 0, width, height);

      if (analyser && isListening) {
        analyser.getByteFrequencyData(dataArray);
      } else {
        dataArray.fill(4);
      }

      const bars = 48;
      const step = Math.floor(bufferLength / bars);
      const barWidth = (width / bars) * 0.65;
      const gap = (width / bars) * 0.35;

      for (let i = 0; i < bars; i++) {
        const distFromCenter = Math.abs(i - bars / 2);
        const freqIndex = Math.min(bufferLength - 1, Math.floor(distFromCenter * step));
        const value = dataArray[freqIndex] / 255;

        const barHeight = Math.max(6, value * height * 0.85);
        const x = i * (barWidth + gap);
        const y = (height - barHeight) / 2;

        ctx.fillStyle = isListening
          ? `rgba(56, 189, 248, ${0.35 + value * 0.65})`
          : "rgba(148, 163, 184, 0.25)";

        ctx.beginPath();
        ctx.roundRect(x, y, barWidth, barHeight, 4);
        ctx.fill();
      }
    };

    render();
    return () => cancelAnimationFrame(animationId);
  }, [analyser, isListening]);

  return (
    <canvas
      ref={canvasRef}
      width={560}
      height={120}
      style={{ width: "100%", maxWidth: "560px", height: "112px" }}
    />
  );
}
