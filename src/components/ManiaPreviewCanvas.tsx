import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Pause, Play, RotateCcw } from 'lucide-react';
import type { GeneratedManiaNote, TimingPoint } from '../types/mania';
import { buildTimingGrid } from '../utils/maniaEngine';

interface ManiaPreviewCanvasProps {
  notes: GeneratedManiaNote[];
  keyCount: number;
  bpm: number;
  offsetMs: number;
  durationMs: number;
  audioUrl: string | null;
  timingPoints?: TimingPoint[];
  sliderVelocity?: number;
}

export const ManiaPreviewCanvas: React.FC<ManiaPreviewCanvasProps> = ({
  notes,
  keyCount,
  bpm,
  offsetMs,
  durationMs,
  audioUrl,
  timingPoints,
  sliderVelocity,
}) => {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const audioRef = useRef<HTMLAudioElement>(null);
  const rafRef = useRef<number | null>(null);
  const lastFrameTimeRef = useRef<number>(0);

  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [currentTimeMs, setCurrentTimeMs] = useState<number>(0);
  const [scrollSpeed, setScrollSpeed] = useState<number>(22);

  const beatGrid = useMemo(
    () =>
      buildTimingGrid({
        bpm,
        offset: offsetMs,
        durationMs: Math.max(durationMs, 1000),
        divisor: 2,
        baseSliderVelocity: sliderVelocity || 1.4,
        timingPoints,
      }),
    [bpm, offsetMs, durationMs, timingPoints, sliderVelocity],
  );

  useEffect(() => {
    setIsPlaying(false);
    setCurrentTimeMs(0);
    if (audioRef.current) {
      audioRef.current.pause();
      audioRef.current.currentTime = 0;
    }
  }, [notes, audioUrl]);

  useEffect(() => {
    const draw = () => {
      const canvas = canvasRef.current;
      if (!canvas) return;
      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      const w = canvas.width;
      const h = canvas.height;
      ctx.fillStyle = '#070A11';
      ctx.fillRect(0, 0, w, h);

      const laneWidth = Math.min(54, Math.floor((w - 40) / Math.max(1, keyCount)));
      const totalPlayfieldW = laneWidth * keyCount;
      const startX = Math.floor((w - totalPlayfieldW) / 2);
      const receptorY = h - 42;
      const pxPerMs = 0.25 + scrollSpeed * 0.025;

      // Lane backgrounds
      for (let k = 0; k < keyCount; k++) {
        const x = startX + k * laneWidth;
        ctx.fillStyle = k % 2 === 0 ? '#0D1320' : '#0A0F1A';
        ctx.fillRect(x, 0, laneWidth, h);
        ctx.strokeStyle = '#1E293B';
        ctx.lineWidth = 1;
        ctx.strokeRect(x, 0, laneWidth, h);
      }

      // Multi-BPM beat grid lines (binary search visible window)
      const visibleTimeSpan = receptorY / pxPerMs;
      const minTime = currentTimeMs - 150;
      const maxTime = currentTimeMs + visibleTimeSpan;

      const ts = beatGrid.timestamps;
      let lo = 0;
      let hi = ts.length;
      while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (ts[mid] < minTime) lo = mid + 1;
        else hi = mid;
      }

      for (let idx = lo; idx < ts.length && ts[idx] <= maxTime; idx++) {
        const t = ts[idx];
        const y = receptorY - (t - currentTimeMs) * pxPerMs;
        if (y >= 0 && y <= receptorY) {
          const isWholeBeat = beatGrid.divIndices[idx] === 0;
          ctx.strokeStyle = isWholeBeat ? '#334155' : '#162032';
          ctx.lineWidth = isWholeBeat ? 1.25 : 1;
          ctx.beginPath();
          ctx.moveTo(startX, y);
          ctx.lineTo(startX + totalPlayfieldW, y);
          ctx.stroke();
        }
      }

      // Notes & Holds
      for (const note of notes) {
        if (note.end < minTime || note.begin > maxTime) continue;
        const x = startX + note.key * laneWidth + 3;
        const nw = laneWidth - 6;
        const yHead = receptorY - (note.begin - currentTimeMs) * pxPerMs;
        const yTail = receptorY - (note.end - currentTimeMs) * pxPerMs;

        const isCenter = keyCount % 2 === 1 && note.key === Math.floor(keyCount / 2);
        const isAccentCol = note.key % 2 === 1;
        const noteColor = isCenter ? '#F59E0B' : isAccentCol ? '#38BDF8' : '#E2E8F0';

        if (note.isHold && note.end > note.begin) {
          const bodyTop = Math.max(0, yTail);
          const bodyBot = Math.min(receptorY, yHead);
          if (bodyBot > bodyTop) {
            ctx.fillStyle = isCenter
              ? 'rgba(245, 158, 11, 0.35)'
              : isAccentCol
              ? 'rgba(56, 189, 248, 0.35)'
              : 'rgba(226, 232, 240, 0.3)';
            ctx.fillRect(x + 4, bodyTop, nw - 8, bodyBot - bodyTop);
          }
          // LN tail release cap
          if (yTail >= -6 && yTail <= receptorY) {
            ctx.fillStyle = noteColor;
            ctx.fillRect(x + 2, yTail - 3, nw - 4, 4);
          }
        }

        if (yHead >= -14 && yHead <= h) {
          ctx.fillStyle = noteColor;
          ctx.fillRect(x, yHead - 10, nw, 10);
        }
      }

      // Receptors
      ctx.fillStyle = '#0F172A';
      ctx.fillRect(startX, receptorY, totalPlayfieldW, h - receptorY);
      ctx.strokeStyle = '#38BDF8';
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(startX, receptorY);
      ctx.lineTo(startX + totalPlayfieldW, receptorY);
      ctx.stroke();

      for (let k = 0; k < keyCount; k++) {
        const x = startX + k * laneWidth + 4;
        ctx.strokeStyle = '#475569';
        ctx.lineWidth = 1;
        ctx.strokeRect(x, receptorY + 8, laneWidth - 8, 22);
        ctx.fillStyle = '#94A3B8';
        ctx.font = '11px "JetBrains Mono", monospace';
        ctx.textAlign = 'center';
        ctx.fillText(`K${k + 1}`, startX + k * laneWidth + laneWidth / 2, receptorY + 23);
      }
    };

    draw();
  }, [notes, keyCount, beatGrid, currentTimeMs, scrollSpeed]);

  useEffect(() => {
    if (!isPlaying) {
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
      return;
    }

    lastFrameTimeRef.current = performance.now();

    const tick = (now: number) => {
      const dt = now - lastFrameTimeRef.current;
      lastFrameTimeRef.current = now;

      if (audioRef.current && audioUrl) {
        const ms = audioRef.current.currentTime * 1000;
        setCurrentTimeMs(ms);
        if (audioRef.current.ended) {
          setIsPlaying(false);
          return;
        }
      } else {
        setCurrentTimeMs((prev) => {
          const next = prev + dt;
          if (next >= durationMs) {
            setIsPlaying(false);
            return durationMs;
          }
          return next;
        });
      }

      rafRef.current = requestAnimationFrame(tick);
    };

    rafRef.current = requestAnimationFrame(tick);
    return () => {
      if (rafRef.current) cancelAnimationFrame(rafRef.current);
    };
  }, [isPlaying, audioUrl, durationMs]);

  const togglePlay = () => {
    if (isPlaying) {
      setIsPlaying(false);
      audioRef.current?.pause();
    } else {
      if (currentTimeMs >= durationMs - 100) {
        setCurrentTimeMs(0);
        if (audioRef.current) audioRef.current.currentTime = 0;
      }
      setIsPlaying(true);
      if (audioRef.current && audioUrl) {
        audioRef.current.play().catch(() => {});
      }
    }
  };

  const handleScrub = (val: number) => {
    setCurrentTimeMs(val);
    if (audioRef.current && audioUrl) {
      audioRef.current.currentTime = val / 1000;
    }
  };

  const handleReset = () => {
    setIsPlaying(false);
    setCurrentTimeMs(0);
    if (audioRef.current) {
      audioRef.current.pause();
      audioRef.current.currentTime = 0;
    }
  };

  const formatMs = (ms: number) => {
    const s = Math.floor(ms / 1000);
    const m = Math.floor(s / 60);
    const rem = s % 60;
    return `${m}:${String(rem).padStart(2, '0')}`;
  };

  return (
    <div className="bg-[#0B0F17] border border-slate-800 rounded-xl overflow-hidden">
      {audioUrl && <audio ref={audioRef} src={audioUrl} className="hidden" />}

      <div className="px-4 py-3 border-b border-slate-800 flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={togglePlay}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg bg-sky-600 hover:bg-sky-500 text-white whitespace-nowrap shrink-0"
          >
            {isPlaying ? <Pause className="w-3.5 h-3.5" /> : <Play className="w-3.5 h-3.5" />}
            {isPlaying ? 'Pause' : 'Play Preview'}
          </button>
          <button
            type="button"
            onClick={handleReset}
            className="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 border border-slate-700"
            title="Restart from beginning"
          >
            <RotateCcw className="w-3.5 h-3.5" />
          </button>
          <span className="text-xs font-mono text-slate-300 tabular-nums ml-1">
            {formatMs(currentTimeMs)} / {formatMs(durationMs)}
          </span>
        </div>

        <div className="flex items-center gap-2 text-xs text-slate-400">
          <span>Scroll Speed</span>
          <input
            type="range"
            min={10}
            max={40}
            value={scrollSpeed}
            onChange={(e) => setScrollSpeed(Number(e.target.value))}
            className="w-24 accent-sky-500"
          />
          <span className="font-mono text-slate-200 tabular-nums w-6 text-right">{scrollSpeed}</span>
        </div>
      </div>

      <div className="flex justify-center bg-[#070A11]">
        <canvas ref={canvasRef} width={580} height={360} className="max-w-full h-[360px]" />
      </div>

      <div className="px-4 py-2.5 border-t border-slate-800 flex items-center gap-3">
        <input
          type="range"
          min={0}
          max={Math.max(1000, durationMs)}
          step={50}
          value={currentTimeMs}
          onChange={(e) => handleScrub(Number(e.target.value))}
          className="w-full accent-sky-500"
        />
      </div>
    </div>
  );
};
