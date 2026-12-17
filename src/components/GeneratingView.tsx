import React, { useEffect, useMemo, useRef, useState } from 'react';
import { Download, Music, Play, RotateCcw, Upload } from 'lucide-react';
import type {
  GeneratingJobState,
  GeneratingParams,
  GenerationReport,
  ImprovisationStyle,
  PresetInfo,
  TrainedManiaModel,
} from '../types/mania';
import { ManiaPreviewCanvas } from './ManiaPreviewCanvas';

interface GeneratingViewProps {
  activeModel: TrainedManiaModel | null;
  presets: PresetInfo | null;
  params: GeneratingParams;
  setParams: React.Dispatch<React.SetStateAction<GeneratingParams>>;
  selectedModelSource: string;
  setSelectedModelSource: (source: string) => void;
  patternSource: 'server-v7' | 'trained-model';
  setPatternSource: React.Dispatch<React.SetStateAction<'server-v7' | 'trained-model'>>;
  syncedDefaultsNote: string;
  onApplyModelDefaults: () => void;
  audioFile: File | null;
  audioUrl: string | null;
  report: GenerationReport | null;
  generatingJob: GeneratingJobState;
  onUploadAudio: (file: File) => Promise<void>;
  onUploadTimedOsu: (file: File) => Promise<void>;
  onClearTimedOsu: () => void;
  onGenerate: () => Promise<void>;
}

function getDivisorSnapLabel(divisor: number, idx: number): string {
  if (divisor === 1) return '1/1 (White)';
  if (divisor === 2) return idx === 0 ? '1/1 (White)' : '1/2 (Red)';
  if (divisor === 3) return ['1/1 (White)', '1/3 (Purple)', '2/3 (Purple)'][idx] || `Tick ${idx + 1}`;
  if (divisor === 4) {
    return ['1/1 (White)', '1/4 (Blue)', '1/2 (Red)', '3/4 (Blue)'][idx] || `Tick ${idx + 1}`;
  }
  if (divisor === 6) {
    return ['1/1 (White)', '1/6', '1/3 (Purple)', '1/2 (Red)', '2/3 (Purple)', '5/6'][idx] || `Tick ${idx + 1}`;
  }
  if (divisor === 8) {
    return ['1/1 (White)', '1/8', '1/4 (Blue)', '3/8', '1/2 (Red)', '5/8', '3/4 (Blue)', '7/8'][idx] || `Tick ${idx + 1}`;
  }
  return idx === 0 ? '1/1 (White)' : `${idx}/${divisor}`;
}

export const GeneratingView: React.FC<GeneratingViewProps> = ({
  activeModel,
  params,
  setParams,
  selectedModelSource,
  setSelectedModelSource,
  patternSource,
  setPatternSource,
  syncedDefaultsNote,
  onApplyModelDefaults,
  audioFile,
  audioUrl,
  report,
  generatingJob,
  onUploadAudio,
  onUploadTimedOsu,
  onClearTimedOsu,
  onGenerate,
}) => {
  const audioInputRef = useRef<HTMLInputElement>(null);
  const osuInputRef = useRef<HTMLInputElement>(null);
  const [showRawOsu, setShowRawOsu] = useState<boolean>(false);
  const [bpmDraft, setBpmDraft] = useState<string>(String(params.bpm));
  const [offsetDraft, setOffsetDraft] = useState<string>(String(params.offset));

  useEffect(() => {
    setBpmDraft(String(params.bpm));
  }, [params.bpm]);

  useEffect(() => {
    setOffsetDraft(String(params.offset));
  }, [params.offset]);

  const handleAudioChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    e.target.value = '';
    await onUploadAudio(file);
  };

  const handleTimedOsuChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    e.target.value = '';
    await onUploadTimedOsu(file);
  };

  const handleDivisorChange = (newDivisor: number) => {
    const d = Math.max(1, Math.min(8, newDivisor));
    setParams((prev) => {
      const nextFavor = Array.from({ length: d }, (_, i) => prev.divisor_favor[i] ?? 0);
      const ratio = d / Math.max(1, prev.divisor);
      const nextHoldMax = Math.max(1, Math.min(64, Math.round(prev.hold_max_ticks * ratio)));
      return { ...prev, divisor: d, divisor_favor: nextFavor, hold_max_ticks: nextHoldMax };
    });
  };

  const handleDownloadOsu = () => {
    if (!report) return;
    const blob = new Blob([report.osuText], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = report.filename;
    a.click();
    URL.revokeObjectURL(url);
  };

  const maxColCount = useMemo(() => {
    if (!report) return 1;
    return Math.max(1, ...report.stats.columnCounts);
  }, [report]);

  return (
    <div className="space-y-6">
      <input
        ref={audioInputRef}
        type="file"
        className="hidden"
        accept=".mp3,.ogg,.wav,.flac"
        onChange={handleAudioChange}
      />
      <input
        ref={osuInputRef}
        type="file"
        className="hidden"
        accept=".osu"
        onChange={handleTimedOsuChange}
      />

      {/* Top Input Card: Step 4 New Map Reader & Timing */}
      <div className="bg-[#111827] border border-slate-800 rounded-xl p-6 space-y-5">
        <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
          <div className="space-y-1">
            <h1 className="text-xl font-semibold text-slate-100">
              03. Generating osu!mania Beatmap (Ref: mania_Mapmaking.ipynb)
            </h1>
            <p className="text-sm text-slate-400">
              Upload an audio file (<span className="font-mono text-slate-300">.mp3/.ogg/.wav</span>) for auto-timing or a timed <span className="font-mono text-slate-300">.osu</span> chart, then configure <span className="font-mono text-slate-300">step5_set_params</span> and <span className="font-mono text-slate-300">mania_modding</span>. Runs asynchronously in the background.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2.5 shrink-0">
            <button
              type="button"
              onClick={() => audioInputRef.current?.click()}
              disabled={generatingJob.isDecodingAudio}
              className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium rounded-lg bg-sky-600 hover:bg-sky-500 text-white transition-colors whitespace-nowrap shrink-0 disabled:opacity-50"
            >
              <Music className="w-4 h-4" />
              {generatingJob.isDecodingAudio
                ? 'Decoding Audio...'
                : audioFile
                ? 'Change Audio'
                : 'Upload Audio (.mp3/.ogg/.wav)'}
            </button>
            <button
              type="button"
              onClick={() => osuInputRef.current?.click()}
              className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 transition-colors whitespace-nowrap shrink-0"
            >
              <Upload className="w-4 h-4" />
              Upload Timed .osu
            </button>
          </div>
        </div>

        {/* Timing & Read-Only Metadata Fields */}
        <div className="pt-4 border-t border-slate-800/80 space-y-3">
          <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
            <span>
              {generatingJob.timedOsuFileName
                ? `Timing & Metadata locked from uploaded .osu: ${generatingJob.timedOsuFileName}`
                : 'Metadata is read-only (populated automatically from uploaded .osu or audio).'}
            </span>
            {generatingJob.timedOsuFileName && (
              <button
                type="button"
                onClick={onClearTimedOsu}
                className="text-sky-400 hover:text-sky-300 underline-offset-2 hover:underline"
              >
                Unlock timing fields
              </button>
            )}
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 lg:grid-cols-8 gap-3 text-sm">
            <div>
              <label className="block text-xs text-slate-400 mb-1">mania_key_count</label>
              {generatingJob.timedOsuFileName ? (
                <div className="w-full font-mono bg-[#0B0F17]/70 border border-slate-800/80 rounded-lg px-2.5 py-2 text-slate-300">
                  {params.mania_key_count}K
                </div>
              ) : (
                <select
                  value={params.mania_key_count}
                  onChange={(e) => {
                    const k = Number(e.target.value);
                    setParams({
                      ...params,
                      mania_key_count: k,
                      version: /^\d+K$/i.test(params.version.trim()) ? `${k}K` : params.version,
                      key_fix: k <= 5 ? 0 : 3,
                    });
                  }}
                  className="w-full font-mono bg-[#0B0F17] border border-slate-800 rounded-lg px-2.5 py-2 text-slate-100"
                >
                  {[4, 5, 6, 7, 8, 9, 10].map((k) => (
                    <option key={k} value={k}>
                      {k}K
                    </option>
                  ))}
                </select>
              )}
              <p className="text-[11px] text-slate-500 mt-1">Number of mania lanes (4K–10K).</p>
            </div>

            <div>
              <div className="flex items-center justify-between mb-1">
                <label className="text-xs text-slate-400">BPM</label>
                {!generatingJob.timedOsuFileName && (
                  <div className="flex items-center gap-1">
                    <button
                      type="button"
                      onClick={() =>
                        setParams((prev) => ({
                          ...prev,
                          bpm: Math.max(30, Number((prev.bpm / 2).toFixed(2))),
                        }))
                      }
                      className="px-1.5 py-0.5 text-[10px] font-mono rounded bg-slate-800 hover:bg-slate-700 text-slate-300"
                      title="Halve BPM (if estimated at double time)"
                    >
                      ×½
                    </button>
                    <button
                      type="button"
                      onClick={() =>
                        setParams((prev) => ({
                          ...prev,
                          bpm: Math.min(400, Number((prev.bpm * 2).toFixed(2))),
                        }))
                      }
                      className="px-1.5 py-0.5 text-[10px] font-mono rounded bg-slate-800 hover:bg-slate-700 text-slate-300"
                      title="Double BPM (if estimated at half time)"
                    >
                      ×2
                    </button>
                  </div>
                )}
              </div>
              {generatingJob.timedOsuFileName ? (
                <div className="w-full font-mono bg-[#0B0F17]/70 border border-slate-800/80 rounded-lg px-2.5 py-2 text-slate-300 tabular-nums">
                  {params.bpm}
                </div>
              ) : (
                <input
                  type="number"
                  min={30}
                  max={400}
                  step="0.05"
                  value={bpmDraft}
                  onChange={(e) => {
                    const val = e.target.value;
                    setBpmDraft(val);
                    const num = Number(val);
                    if (val.trim() !== '' && Number.isFinite(num) && num >= 30 && num <= 400) {
                      setParams((prev) => ({ ...prev, bpm: num }));
                    }
                  }}
                  onBlur={() => {
                    const num = Number(bpmDraft);
                    const clamped =
                      Number.isFinite(num) && num > 0
                        ? Math.max(30, Math.min(400, num))
                        : params.bpm || 120;
                    setBpmDraft(String(clamped));
                    setParams((prev) => ({ ...prev, bpm: clamped }));
                  }}
                  className="w-full font-mono bg-[#0B0F17] border border-slate-800 rounded-lg px-2.5 py-2 text-slate-100"
                />
              )}
              <p className="text-[11px] text-slate-500 mt-1">Tempo grid in beats per minute.</p>
            </div>

            <div>
              <label className="block text-xs text-slate-400 mb-1">Offset (ms)</label>
              {generatingJob.timedOsuFileName ? (
                <div className="w-full font-mono bg-[#0B0F17]/70 border border-slate-800/80 rounded-lg px-2.5 py-2 text-slate-300 tabular-nums">
                  {params.offset}
                </div>
              ) : (
                <input
                  type="number"
                  step="1"
                  value={offsetDraft}
                  onChange={(e) => {
                    const val = e.target.value;
                    setOffsetDraft(val);
                    if (val === '' || val === '-') return;
                    const num = Number(val);
                    if (Number.isFinite(num)) {
                      setParams((prev) => ({ ...prev, offset: Math.round(num) }));
                    }
                  }}
                  onBlur={() => {
                    const num = Number(offsetDraft);
                    const valid = Number.isFinite(num) ? Math.round(num) : params.offset;
                    setOffsetDraft(String(valid));
                    setParams((prev) => ({ ...prev, offset: valid }));
                  }}
                  className="w-full font-mono bg-[#0B0F17] border border-slate-800 rounded-lg px-2.5 py-2 text-slate-100"
                />
              )}
              <p className="text-[11px] text-slate-500 mt-1">First downbeat timing offset (supports negative).</p>
            </div>

            <div>
              <label className="block text-xs text-slate-400 mb-1">Duration (sec)</label>
              {generatingJob.timedOsuFileName ? (
                <div className="w-full font-mono bg-[#0B0F17]/70 border border-slate-800/80 rounded-lg px-2.5 py-2 text-slate-300 tabular-nums">
                  {Math.round(params.durationMs / 1000)}
                </div>
              ) : (
                <input
                  type="number"
                  min={15}
                  max={600}
                  value={Math.round(params.durationMs / 1000)}
                  onChange={(e) =>
                    setParams({ ...params, durationMs: Math.max(15, Number(e.target.value) || 90) * 1000 })
                  }
                  className="w-full font-mono bg-[#0B0F17] border border-slate-800 rounded-lg px-2.5 py-2 text-slate-100"
                />
              )}
              <p className="text-[11px] text-slate-500 mt-1">Total mapped audio length.</p>
            </div>

            <div className="col-span-2">
              <label className="block text-xs text-slate-400 mb-1">Song Title (Read-Only)</label>
              <div
                className="w-full bg-[#0B0F17]/70 border border-slate-800/80 rounded-lg px-2.5 py-2 text-slate-300 truncate"
                title={params.title}
              >
                {params.title}
              </div>
              <p className="text-[11px] text-slate-500 mt-1">Preserved from uploaded .osu or audio filename.</p>
            </div>

            <div>
              <label className="block text-xs text-slate-400 mb-1">Artist (Read-Only)</label>
              <div
                className="w-full bg-[#0B0F17]/70 border border-slate-800/80 rounded-lg px-2.5 py-2 text-slate-300 truncate"
                title={params.artist}
              >
                {params.artist}
              </div>
              <p className="text-[11px] text-slate-500 mt-1">Locked from source metadata.</p>
            </div>

            <div>
              <label className="block text-xs text-slate-400 mb-1">Version (Read-Only)</label>
              <div
                className="w-full bg-[#0B0F17]/70 border border-slate-800/80 rounded-lg px-2.5 py-2 text-slate-300 truncate"
                title={params.version}
              >
                {params.version}
              </div>
              <p className="text-[11px] text-slate-500 mt-1">Kept identical to .osu Version for clean export.</p>
            </div>
          </div>
        </div>

        {(generatingJob.inputStatus || generatingJob.error) && (
          <div className="text-xs">
            {generatingJob.inputStatus && (
              <p className="text-emerald-400">{generatingJob.inputStatus}</p>
            )}
            {generatingJob.error && <p className="text-rose-400">{generatingJob.error}</p>}
          </div>
        )}
      </div>

      {/* Main Split: Left 4 cols (Parameters) + Right 8 cols (Preview, Process, Results, Recommendations) */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        {/* Left 4 cols */}
        <div className="xl:col-span-4 space-y-6">
          <div className="bg-[#111827] border border-slate-800 rounded-xl p-5 space-y-4">
            <div className="flex items-center justify-between">
              <h2 className="text-base font-semibold text-slate-100">
                mania_Mapmaking.ipynb Parameters
              </h2>
              <button
                type="button"
                onClick={onApplyModelDefaults}
                className="inline-flex items-center gap-1 text-xs text-slate-400 hover:text-slate-200"
                title="Reset parameters to defaults derived from the selected Rhythm Model"
              >
                <RotateCcw className="w-3.5 h-3.5" /> Reset to Model
              </button>
            </div>

            {/* Model Selection */}
            <div className="space-y-3 pb-3 border-b border-slate-800/80 text-sm">
              <div>
                <label className="block text-xs text-slate-400 mb-1">Rhythm Model</label>
                <select
                  value={selectedModelSource}
                  onChange={(e) => setSelectedModelSource(e.target.value)}
                  className="w-full bg-[#0B0F17] border border-slate-800 rounded-lg px-3 py-2 text-slate-200 text-xs"
                >
                  {activeModel && (
                    <option value="active">Active Model: {activeModel.name}</option>
                  )}
                  <option value="mania_lowkey">Preset v7.0 · mania_lowkey (4K–5K)</option>
                  <option value="mania_highkey">Preset v7.0 · mania_highkey (6K–10K)</option>
                </select>
                <p className="text-[11px] text-slate-500 mt-1">
                  Neural/v7.0 rhythm predictor deciding where notes, Long Notes, and releases fall on the beat grid.
                </p>
                <div className="mt-1.5 flex items-center justify-between gap-2 text-[11px] bg-[#0B0F17] border border-slate-800/80 rounded-md px-2.5 py-1.5">
                  <span className="text-sky-300 truncate" title={syncedDefaultsNote}>
                    Defaults synced from: {syncedDefaultsNote}
                  </span>
                  <button
                    type="button"
                    onClick={onApplyModelDefaults}
                    className="text-slate-300 hover:text-white underline-offset-2 hover:underline shrink-0"
                  >
                    Re-apply
                  </button>
                </div>
              </div>

              <div>
                <label className="block text-xs text-slate-400 mb-1">Pattern Dataset</label>
                <select
                  value={patternSource}
                  onChange={(e) => setPatternSource(e.target.value as 'server-v7' | 'trained-model')}
                  className="w-full bg-[#0B0F17] border border-slate-800 rounded-lg px-3 py-2 text-slate-200 text-xs"
                >
                  <option value="server-v7">
                    v7.0 mania_pattern_dataset.npz (84,280 real patterns)
                  </option>
                  {activeModel?.customPatterns && (
                    <option value="trained-model">Custom Trained Patterns</option>
                  )}
                </select>
                <p className="text-[11px] text-slate-500 mt-1">
                  Source library of 16-tick column shapes blended with improvised osu!mania archetypes.
                </p>
              </div>
            </div>

            {/* note_density */}
            <div>
              <div className="flex items-center justify-between text-xs mb-1">
                <span className="font-mono text-slate-300">note_density</span>
                <span className="font-mono text-sky-400 tabular-nums">{params.note_density.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={0.05}
                max={1.0}
                step={0.05}
                value={params.note_density}
                onChange={(e) => setParams({ ...params, note_density: Number(e.target.value) })}
                className="w-full accent-sky-500"
              />
              <p className="text-[11px] text-slate-500">
                Fraction of active ticks populated with notes (0–1, notebook default: 0.7). Higher increases overall chart density.
              </p>
            </div>

            {/* hold_favor */}
            <div>
              <div className="flex items-center justify-between text-xs mb-1">
                <span className="font-mono text-slate-300">hold_favor</span>
                <span className="font-mono text-sky-400 tabular-nums">{params.hold_favor.toFixed(2)}</span>
              </div>
              <input
                type="range"
                min={-1.0}
                max={1.0}
                step={0.05}
                value={params.hold_favor}
                onChange={(e) => setParams({ ...params, hold_favor: Number(e.target.value) })}
                className="w-full accent-sky-500"
              />
              <p className="text-[11px] text-slate-500">
                Bias toward Long Notes (LN) over tap notes (-1 = pure rice/taps, +1 = heavy LN, default: 0.5).
              </p>
            </div>

            {/* divisor_favor */}
            <div className="space-y-2 pt-1">
              <div className="flex items-center justify-between text-xs">
                <span className="font-mono text-slate-300">divisor_favor (length {params.divisor})</span>
                <select
                  value={params.divisor}
                  onChange={(e) => handleDivisorChange(Number(e.target.value))}
                  className="font-mono bg-[#0B0F17] border border-slate-800 rounded px-2 py-0.5 text-slate-200"
                >
                  <option value={1}>divisor=1 (1/1)</option>
                  <option value={2}>divisor=2 (1/2)</option>
                  <option value={3}>divisor=3 (1/3)</option>
                  <option value={4}>divisor=4 (1/4)</option>
                  <option value={6}>divisor=6 (1/6)</option>
                  <option value={8}>divisor=8 (1/8)</option>
                </select>
              </div>
              <div className="grid grid-cols-2 gap-2">
                {params.divisor_favor.map((val, idx) => {
                  const snapLabel = getDivisorSnapLabel(params.divisor, idx);
                  return (
                    <div key={idx} className="bg-[#0B0F17] border border-slate-800 rounded-lg p-2">
                      <div className="flex justify-between text-[11px] text-slate-400 mb-1">
                        <span>{snapLabel}</span>
                        <span className="font-mono text-slate-200 tabular-nums">{val.toFixed(1)}</span>
                      </div>
                      <input
                        type="range"
                        min={-1}
                        max={1}
                        step={0.1}
                        value={val}
                        onChange={(e) => {
                          const next = [...params.divisor_favor];
                          next[idx] = Number(e.target.value);
                          setParams({ ...params, divisor_favor: next });
                        }}
                        className="w-full accent-sky-500"
                      />
                    </div>
                  );
                })}
              </div>
              <p className="text-[11px] text-slate-500">
                Subdivision grid (<span className="font-mono">divisor</span>) and per-snap preference (-1 suppresses that beat snap, +1 boosts it).
              </p>
            </div>

            {/* hold_max_ticks & hold_min_return */}
            <div className="grid grid-cols-2 gap-3 text-sm">
              <div>
                <label className="block text-xs font-mono text-slate-400 mb-1">
                  hold_max_ticks
                </label>
                <input
                  type="number"
                  min={1}
                  max={64}
                  value={params.hold_max_ticks}
                  onChange={(e) =>
                    setParams({ ...params, hold_max_ticks: Math.max(1, Number(e.target.value) || 8) })
                  }
                  className="w-full font-mono bg-[#0B0F17] border border-slate-800 rounded-lg px-3 py-2 text-slate-200"
                />
                <p className="text-[11px] text-slate-500 mt-1">
                  Max Long Note duration ({(params.hold_max_ticks / Math.max(1, params.divisor)).toFixed(2)} beats at 1/{params.divisor}) before release.
                </p>
              </div>
              <div>
                <label className="block text-xs font-mono text-slate-400 mb-1">
                  hold_min_return
                </label>
                <input
                  type="number"
                  min={1}
                  max={32}
                  value={params.hold_min_return}
                  onChange={(e) =>
                    setParams({ ...params, hold_min_return: Math.max(1, Number(e.target.value) || 1) })
                  }
                  className="w-full font-mono bg-[#0B0F17] border border-slate-800 rounded-lg px-3 py-2 text-slate-200"
                />
                <p className="text-[11px] text-slate-500 mt-1">
                  Minimum hold-pattern matches needed per 16-tick bar before archetype synthesis.
                </p>
              </div>
            </div>

            {/* rotate_mode */}
            <div>
              <label className="block text-xs font-mono text-slate-400 mb-1">rotate_mode</label>
              <select
                value={params.rotate_mode}
                onChange={(e) =>
                  setParams({ ...params, rotate_mode: Number(e.target.value) as 0 | 1 | 2 | 3 | 4 })
                }
                className="w-full bg-[#0B0F17] border border-slate-800 rounded-lg px-3 py-2 text-xs text-slate-200"
              >
                <option value={0}>0 · No rotation</option>
                <option value={1}>1 · Random</option>
                <option value={2}>2 · Mirror</option>
                <option value={3}>3 · Circulate</option>
                <option value={4}>4 · Circulate + Mirror (Default)</option>
              </select>
              <p className="text-[11px] text-slate-500 mt-1">
                Column permutation applied between bars for lane variety while keeping bar-to-bar hand flow clean.
              </p>
            </div>

            {/* key_fix modding */}
            <div>
              <label className="block text-xs font-mono text-slate-400 mb-1">
                modding_params.key_fix
              </label>
              <select
                value={params.key_fix}
                onChange={(e) =>
                  setParams({ ...params, key_fix: Number(e.target.value) as 0 | 1 | 2 | 3 })
                }
                className="w-full bg-[#0B0F17] border border-slate-800 rounded-lg px-3 py-2 text-xs text-slate-200"
              >
                <option value={0}>0 · Inactive (recommended for 4K–5K)</option>
                <option value={1}>1 · Remove late note</option>
                <option value={2}>2 · Remove early note</option>
                <option value={3}>3 · Divert (Default high-key)</option>
              </select>
              <p className="text-[11px] text-slate-500 mt-1">
                Post-processing rule for back-to-back same-lane hits: removes overlaps or diverts unintended jacks to a free lane (auto-preserves intentional jack sections).
              </p>
            </div>

            {/* Musical Improvisation & Song Dynamics (Added without altering base parameters) */}
            <div className="pt-3 border-t border-slate-800/80 space-y-3.5">
              <div className="text-xs font-semibold text-slate-300">
                Musical Improvisation &amp; Song Dynamics
              </div>

              <div>
                <label className="block text-xs font-mono text-slate-400 mb-1">
                  style_preference
                </label>
                <select
                  value={params.style_preference}
                  onChange={(e) =>
                    setParams({ ...params, style_preference: e.target.value as ImprovisationStyle })
                  }
                  className="w-full bg-[#0B0F17] border border-slate-800 rounded-lg px-3 py-2 text-xs text-slate-200"
                >
                  <option value="auto">Auto-Detect per Section (All osu!mania Styles)</option>
                  <option value="balanced">Balanced Mixed (Stairs, Trill, Runningman, JS)</option>
                  <option value="stream">Stream &amp; Stairs Focus (Flowing alternation)</option>
                  <option value="jumpstream">Jumpstream Focus (1/4 stream + beat jumps)</option>
                  <option value="handstream">Handstream Focus (Heavy stream + hands)</option>
                  <option value="jack">Jack &amp; Runningman Focus (Punchy anchors)</option>
                  <option value="chordjack">Chordjack Focus (Dense chord-jacks)</option>
                  <option value="trill">Trill &amp; Split-Trill Focus (Two-lane oscillation)</option>
                  <option value="technical">Technical &amp; Bracket Focus (Syncopated snaps)</option>
                  <option value="ln">LN / Hybrid Focus (Sustained holds + taps)</option>
                </select>
                <p className="text-[11px] text-slate-500 mt-1">
                  Choose Auto to let the full-song FFT match each section dynamically, or lock the chart to a specific osu!mania pattern discipline.
                </p>
              </div>

              <div>
                <label className="block text-xs font-mono text-slate-400 mb-1">
                  dominant_focus (Vocal vs Instrumental)
                </label>
                <select
                  value={params.dominant_focus || 'auto'}
                  onChange={(e) =>
                    setParams({
                      ...params,
                      dominant_focus: e.target.value as 'auto' | 'vocal' | 'instrumental',
                    })
                  }
                  className="w-full bg-[#0B0F17] border border-slate-800 rounded-lg px-3 py-2 text-xs text-slate-200"
                >
                  <option value="auto">Auto-Detect Vocal/Instrumental Balance (Default)</option>
                  <option value="vocal">Vocal Dominant (Prioritize vocal sustain &amp; melodic LNs)</option>
                  <option value="instrumental">Instrumental Dominant (Prioritize drums, bass &amp; rhythm streams)</option>
                </select>
                <p className="text-[11px] text-slate-500 mt-1">
                  When vocals are present in the song, tune whether notes follow vocal melodies/sustains or instrumental accompaniment.
                </p>
              </div>

              <div>
                <div className="flex items-center justify-between text-xs mb-1">
                  <span className="font-mono text-slate-300">silence_gate</span>
                  <span className="font-mono text-sky-400 tabular-nums">
                    {params.silence_gate.toFixed(2)}
                  </span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={params.silence_gate}
                  onChange={(e) => setParams({ ...params, silence_gate: Number(e.target.value) })}
                  className="w-full accent-sky-500"
                />
                <p className="text-[11px] text-slate-500">
                  Skips weak/absent vocals &amp; quiet instrument breaks instead of forcing phantom notes.
                </p>
              </div>

              <div>
                <div className="flex items-center justify-between text-xs mb-1">
                  <span className="font-mono text-slate-300">vocal_restraint</span>
                  <span className="font-mono text-sky-400 tabular-nums">
                    {(params.vocal_restraint ?? 0.75).toFixed(2)}
                  </span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={params.vocal_restraint ?? 0.75}
                  onChange={(e) => setParams({ ...params, vocal_restraint: Number(e.target.value) })}
                  className="w-full accent-sky-500"
                />
                <p className="text-[11px] text-slate-500">
                  Keeps vocal-only passages (when drums/bass drop out) natural, spaced, and 1-key melodic instead of overcharting chords or dense streams.
                </p>
              </div>

              <div>
                <div className="flex items-center justify-between text-xs mb-1">
                  <span className="font-mono text-slate-300">improvisation_level</span>
                  <span className="font-mono text-sky-400 tabular-nums">
                    {params.improvisation_level.toFixed(2)}
                  </span>
                </div>
                <input
                  type="range"
                  min={0}
                  max={1}
                  step={0.05}
                  value={params.improvisation_level}
                  onChange={(e) =>
                    setParams({ ...params, improvisation_level: Number(e.target.value) })
                  }
                  className="w-full accent-sky-500"
                />
                <p className="text-[11px] text-slate-500">
                  Blends osu!mania pattern archetypes (stairs, trills, jumpstreams, handstreams, runningman, chordjacks, brackets) and smooth bar transitions organically.
                </p>
              </div>

              <div className="space-y-1 pt-0.5">
                <label className="flex items-center justify-between text-xs text-slate-300 cursor-pointer">
                  <span>Full-Song Dynamic Contour (dynamic_density)</span>
                  <input
                    type="checkbox"
                    checked={params.dynamic_density}
                    onChange={(e) => setParams({ ...params, dynamic_density: e.target.checked })}
                    className="w-4 h-4 accent-sky-500"
                  />
                </label>
                <p className="text-[11px] text-slate-500">
                  Adapts density across song intensity so drops peak cleanly while soft verses breathe.
                </p>
              </div>
            </div>

            <button
              type="button"
              onClick={onGenerate}
              disabled={generatingJob.isGenerating || generatingJob.isDecodingAudio}
              className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 text-sm font-semibold rounded-lg bg-sky-600 hover:bg-sky-500 text-white transition-colors whitespace-nowrap shrink-0 disabled:opacity-40"
            >
              <Play className="w-4 h-4" />
              {generatingJob.isGenerating
                ? 'Generating in Background...'
                : 'Generate osu!mania Beatmap'}
            </button>
          </div>
        </div>

        {/* Right 8 cols: Preview, Process, Results, Recommendations */}
        <div className="xl:col-span-8 space-y-6">
          {report ? (
            <>
              {/* Interactive Chart Preview */}
              <ManiaPreviewCanvas
                notes={report.notes}
                keyCount={report.keyCount}
                bpm={params.bpm}
                offsetMs={params.offset}
                durationMs={params.durationMs}
                audioUrl={audioUrl}
                timingPoints={params.timingPoints}
                sliderVelocity={params.slider_velocity}
              />

              {/* 1. Process */}
              <div className="bg-[#111827] border border-slate-800 rounded-xl p-5 space-y-3">
                <h2 className="text-base font-semibold text-slate-100">
                  Generation Process (mania_Mapmaking.ipynb)
                </h2>
                <div className="space-y-2">
                  {report.processLogs.map((item, idx) => (
                    <div
                      key={idx}
                      className="flex flex-col sm:flex-row sm:items-center sm:justify-between gap-1 px-3.5 py-2.5 rounded-lg bg-[#0B0F17] border border-slate-800 text-xs"
                    >
                      <div>
                        <span className="font-semibold text-slate-200">{item.step}</span>
                        <span className="text-slate-400 block sm:inline sm:ml-2">{item.detail}</span>
                      </div>
                      <span className="font-mono text-sky-400 tabular-nums shrink-0">
                        {item.durationMs} ms
                      </span>
                    </div>
                  ))}
                </div>
              </div>

              {/* 2. Results */}
              <div className="bg-[#111827] border border-slate-800 rounded-xl p-5 space-y-5">
                <div className="flex flex-wrap items-center justify-between gap-3">
                  <div>
                    <h2 className="text-base font-semibold text-slate-100">
                      Beatmap Results &amp; Statistics
                    </h2>
                    <p className="text-xs font-mono text-slate-400 mt-0.5">{report.filename}</p>
                  </div>

                  <div className="flex items-center gap-2">
                    <button
                      type="button"
                      onClick={() => setShowRawOsu((v) => !v)}
                      className="px-3 py-2 text-xs font-medium rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 whitespace-nowrap shrink-0"
                    >
                      {showRawOsu ? 'Hide .osu Source' : 'View .osu Source'}
                    </button>
                    <button
                      type="button"
                      onClick={handleDownloadOsu}
                      className="inline-flex items-center gap-1.5 px-4 py-2 text-xs font-semibold rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white whitespace-nowrap shrink-0"
                    >
                      <Download className="w-3.5 h-3.5" />
                      Download .osu File
                    </button>
                  </div>
                </div>

                {/* KPI Grid */}
                <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 py-3 border-y border-slate-800/80 text-sm">
                  <div>
                    <div className="text-xs text-slate-400">Total Notes</div>
                    <div className="text-lg font-mono font-semibold text-slate-100 tabular-nums">
                      {report.stats.totalNotes}
                    </div>
                  </div>
                  <div>
                    <div className="text-xs text-slate-400">Tap / Hold (LN)</div>
                    <div className="text-lg font-mono font-semibold text-slate-100 tabular-nums">
                      {report.stats.tapCount} / {report.stats.holdCount}
                      <span className="text-xs text-sky-400 ml-1.5">
                        ({(report.stats.holdRatio * 100).toFixed(0)}%)
                      </span>
                    </div>
                  </div>
                  <div>
                    <div className="text-xs text-slate-400">Avg / Peak NPS</div>
                    <div className="text-lg font-mono font-semibold text-slate-100 tabular-nums">
                      {report.stats.avgNps.toFixed(1)} / {report.stats.peakNps}
                    </div>
                  </div>
                  <div>
                    <div className="text-xs text-slate-400">Pattern Match / Mod</div>
                    <div className="text-lg font-mono font-semibold text-slate-100 tabular-nums">
                      {report.stats.matchedPatternGroups}/
                      {report.stats.matchedPatternGroups + report.stats.fallbackPatternGroups}
                      <span className="text-xs text-slate-400 ml-1.5">
                        ({report.stats.moddingAdjusted} fix)
                      </span>
                    </div>
                  </div>
                </div>

                {/* Detected Song Dynamics & Section Style Summary */}
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-3 text-xs bg-[#0B0F17] border border-slate-800 rounded-lg p-3">
                  <div>
                    <span className="text-slate-400">Song Profile: </span>
                    <span className="font-medium text-sky-300">{report.stats.dominantSongStyle}</span>
                    <span className="text-slate-500 ml-2 font-mono">
                      ({report.stats.restedQuietTicks} quiet ticks rested)
                    </span>
                  </div>
                  <div className="font-mono text-slate-300 sm:text-right tabular-nums">
                    Stream/Tech {report.stats.sectionStyleCounts.stream} · Jack/CJ{' '}
                    {report.stats.sectionStyleCounts.jack} · LN {report.stats.sectionStyleCounts.ln}{' '}
                    · Vocal-Solo {report.stats.sectionStyleCounts.vocal_solo} · Quiet{' '}
                    {report.stats.sectionStyleCounts.quiet}
                  </div>
                </div>

                {/* Column Distribution */}
                <div className="space-y-2">
                  <div className="text-xs font-medium text-slate-300">
                    Column Distribution ({report.keyCount}K)
                  </div>
                  <div className="grid grid-cols-4 sm:grid-cols-5 md:grid-cols-10 gap-2">
                    {report.stats.columnCounts.map((count, idx) => (
                      <div
                        key={idx}
                        className="bg-[#0B0F17] border border-slate-800 rounded-lg p-2 text-center"
                      >
                        <div className="text-[11px] font-mono text-slate-400">K{idx + 1}</div>
                        <div className="h-12 flex items-end justify-center my-1">
                          <div
                            className="w-4 bg-sky-500/80 rounded-t"
                            style={{ height: `${Math.max(8, Math.round((count / maxColCount) * 44))}px` }}
                          />
                        </div>
                        <div className="text-xs font-mono text-slate-200 tabular-nums">{count}</div>
                      </div>
                    ))}
                  </div>
                </div>

                {showRawOsu && (
                  <textarea
                    readOnly
                    value={report.osuText}
                    rows={12}
                    className="w-full bg-[#0B0F17] border border-slate-800 rounded-lg p-3 text-xs font-mono text-slate-300"
                  />
                )}
              </div>

              {/* 3. Recommendations */}
              <div className="bg-[#111827] border border-slate-800 rounded-xl p-5 space-y-3">
                <h2 className="text-base font-semibold text-slate-100">Generation Recommendations</h2>
                <ul className="space-y-2 text-sm text-slate-300 list-disc pl-5">
                  {report.recommendations.map((rec, idx) => (
                    <li key={idx}>{rec}</li>
                  ))}
                </ul>
              </div>
            </>
          ) : (
            <div className="bg-[#111827] border border-slate-800 rounded-xl p-10 text-center space-y-3">
              <p className="text-base font-medium text-slate-200">
                Ready to Generate osu!mania Beatmap
              </p>
              <p className="text-sm text-slate-400 max-w-lg mx-auto">
                Upload an audio track (<span className="font-mono text-slate-300">.mp3/.ogg/.wav</span>) or a timed <span className="font-mono text-slate-300">.osu</span> file above, tune <span className="font-mono text-slate-300">note_density</span>, <span className="font-mono text-slate-300">hold_favor</span>, <span className="font-mono text-slate-300">rotate_mode</span>, and <span className="font-mono text-slate-300">key_fix</span>, then click <span className="text-slate-200 font-medium">Generate osu!mania Beatmap</span>.
              </p>
            </div>
          )}
        </div>
      </div>
    </div>
  );
};
