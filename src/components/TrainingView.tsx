import React, { useEffect, useMemo, useRef } from 'react';
import { Download, Play, RotateCcw, Upload } from 'lucide-react';
import { DEFAULT_TRAINING_PARAMS } from '../App';
import type {
  EpochMetric,
  ManiaMapEntry,
  PresetInfo,
  TrainedManiaModel,
  TrainingJobState,
  TrainingParams,
} from '../types/mania';
import { exportPatternDatasetNpz } from '../utils/maniaEngine';

interface TrainingViewProps {
  trainingMaps: ManiaMapEntry[];
  params: TrainingParams;
  setParams: React.Dispatch<React.SetStateAction<TrainingParams>>;
  activeModel: TrainedManiaModel | null;
  trainingJob: TrainingJobState;
  hasDatasetCache: boolean;
  cachedDatasetInfo: {
    signature: string;
    totalTicks: number;
    audioProcessedCount: number;
  } | null;
  presets: PresetInfo | null;
  onStartTraining: () => Promise<void>;
  onImportModelFile: (file: File) => Promise<void>;
  onActivatePreset: (presetId: 'mania_lowkey' | 'mania_highkey') => void;
  onQuickOsuUpload: (files: FileList) => Promise<void>;
  onUseModelForGenerate: () => void;
}

export const TrainingView: React.FC<TrainingViewProps> = ({
  trainingMaps,
  params,
  setParams,
  activeModel,
  trainingJob,
  hasDatasetCache,
  cachedDatasetInfo,
  presets,
  onStartTraining,
  onImportModelFile,
  onActivatePreset,
  onQuickOsuUpload,
  onUseModelForGenerate,
}) => {
  const modelImportRef = useRef<HTMLInputElement>(null);
  const quickOsuUploadRef = useRef<HTMLInputElement>(null);
  const processLogRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (processLogRef.current) {
      processLogRef.current.scrollTop = processLogRef.current.scrollHeight;
    }
  }, [trainingJob.processLogs]);

  const keyBreakdown = useMemo(() => {
    const counts = new Map<number, number>();
    for (const m of trainingMaps) {
      counts.set(m.key_count, (counts.get(m.key_count) || 0) + 1);
    }
    return Array.from(counts.entries()).sort((a, b) => a[0] - b[0]);
  }, [trainingMaps]);

  const totalObjects = useMemo(
    () => trainingMaps.reduce((acc, m) => acc + m.n_objects, 0),
    [trainingMaps],
  );
  const audioLinkedCount = useMemo(
    () => trainingMaps.filter((m) => Boolean(m.audioFile)).length,
    [trainingMaps],
  );

  const displayHistory =
    trainingJob.liveEpochMetrics.length > 0
      ? trainingJob.liveEpochMetrics
      : activeModel?.history || [];

  const handleExportModelJson = () => {
    if (!activeModel) return;
    const payload = JSON.stringify(activeModel, null, 2);
    const blob = new Blob([payload], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `osumapper_mania_model_${activeModel.id}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleExportPatternNpz = async () => {
    if (!activeModel?.customPatterns) return;
    const blob = await exportPatternDatasetNpz(activeModel.customPatterns);
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'mania_pattern_dataset.npz';
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleImportChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    e.target.value = '';
    await onImportModelFile(file);
  };

  const handleQuickUploadChange = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files;
    if (!files || files.length === 0) return;
    await onQuickOsuUpload(files);
    e.target.value = '';
  };

  return (
    <div className="space-y-6">
      <input
        ref={modelImportRef}
        type="file"
        className="hidden"
        accept=".json,.h5,.npz"
        onChange={handleImportChange}
      />
      <input
        ref={quickOsuUploadRef}
        type="file"
        className="hidden"
        accept=".osu,.mp3,.ogg,.wav,.flac"
        multiple
        onChange={handleQuickUploadChange}
      />

      {/* Header & Dataset Readiness */}
      <div className="bg-[#111827] border border-slate-800 rounded-xl p-6">
        <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
          <div className="space-y-1">
            <h1 className="text-xl font-semibold text-slate-100">
              02. Training Rhythm &amp; Pattern Model (Ref: 01_Training.ipynb · osu!mania)
            </h1>
            <p className="text-sm text-slate-400">
              Runs Step 1 (<span className="font-mono text-slate-300">mania_act_data_prep</span>), Step 2 (<span className="font-mono text-slate-300">act_train_rhythm</span>), and Step 3 (<span className="font-mono text-slate-300">mania_pattern_dataset</span> without Flow GAN) asynchronously in the background.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2.5 shrink-0">
            <button
              type="button"
              onClick={() => modelImportRef.current?.click()}
              className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 transition-colors whitespace-nowrap shrink-0"
            >
              <Upload className="w-4 h-4" />
              Import Model (.json / .h5 / .npz)
            </button>
            <button
              type="button"
              onClick={handleExportModelJson}
              disabled={!activeModel}
              className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 transition-colors whitespace-nowrap shrink-0 disabled:opacity-40"
            >
              <Download className="w-4 h-4" />
              Export Model (.json)
            </button>
          </div>
        </div>

        {/* Dataset Summary Strip */}
        <div className="mt-5 pt-4 border-t border-slate-800/80 grid grid-cols-2 sm:grid-cols-4 gap-4 text-sm">
          <div>
            <div className="text-xs text-slate-400">Incoming Training Maps</div>
            <div className="text-lg font-mono font-semibold text-slate-100 tabular-nums">
              {trainingMaps.length} maps
            </div>
            {hasDatasetCache && cachedDatasetInfo && (
              <div className="text-[11px] font-mono text-emerald-400 mt-0.5">
                Dataset cached ({cachedDatasetInfo.totalTicks.toLocaleString()} ticks)
              </div>
            )}
          </div>
          <div>
            <div className="text-xs text-slate-400">Total Mania Objects</div>
            <div className="text-lg font-mono font-semibold text-slate-100 tabular-nums">
              {totalObjects.toLocaleString()}
            </div>
          </div>
          <div>
            <div className="text-xs text-slate-400">Key Distribution</div>
            <div className="text-sm font-mono text-sky-400 tabular-nums mt-1">
              {keyBreakdown.length > 0
                ? keyBreakdown.map(([k, c]) => `${k}K:${c}`).join(' · ')
                : 'No maps loaded'}
            </div>
          </div>
          <div>
            <div className="text-xs text-slate-400">Audio FFT Available</div>
            <div className="text-sm font-mono text-slate-200 tabular-nums mt-1">
              {audioLinkedCount} / {trainingMaps.length} maps
            </div>
          </div>
        </div>

        {trainingMaps.length === 0 && (
          <div className="mt-4 pt-4 border-t border-slate-800/80 flex flex-wrap items-center justify-between gap-3">
            <p className="text-xs text-amber-400">
              No maps sent from the Dataset tab yet. Send from Creating Dataset or upload osu!mania .osu files directly here.
            </p>
            <button
              type="button"
              onClick={() => quickOsuUploadRef.current?.click()}
              className="px-3 py-1.5 text-xs font-medium rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 whitespace-nowrap shrink-0"
            >
              Upload Mania .osu Files
            </button>
          </div>
        )}

        {trainingJob.importStatus && (
          <p className="mt-3 text-xs text-emerald-400">{trainingJob.importStatus}</p>
        )}
        {trainingJob.error && <p className="mt-3 text-xs text-rose-400">{trainingJob.error}</p>}
      </div>

      {/* Main Grid: Parameters & Presets (Left 4 cols) + Process/Results/Recommendations (Right 8 cols) */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        {/* Left 4 cols: 01_Training.ipynb Hyperparameters & Preset Models */}
        <div className="xl:col-span-4 space-y-6">
          <div className="bg-[#111827] border border-slate-800 rounded-xl p-5 space-y-4">
            <div className="flex items-center justify-between">
              <h2 className="text-base font-semibold text-slate-100">
                train_params_p2 Parameters
              </h2>
              <button
                type="button"
                onClick={() => setParams(DEFAULT_TRAINING_PARAMS)}
                className="inline-flex items-center gap-1 text-xs text-slate-400 hover:text-slate-200"
              >
                <RotateCcw className="w-3.5 h-3.5" /> Reset
              </button>
            </div>

            <div className="grid grid-cols-2 gap-3 text-sm">
              <div>
                <label className="block text-xs text-slate-400 mb-1">divisor</label>
                <input
                  type="number"
                  min={1}
                  max={8}
                  value={params.divisor}
                  onChange={(e) => setParams({ ...params, divisor: Math.max(1, Number(e.target.value) || 4) })}
                  className="w-full font-mono bg-[#0B0F17] border border-slate-800 rounded-lg px-3 py-2 text-slate-200"
                />
              </div>

              <div>
                <label className="block text-xs text-slate-400 mb-1">train_epochs</label>
                <input
                  type="number"
                  min={1}
                  max={100}
                  value={params.train_epochs}
                  onChange={(e) => setParams({ ...params, train_epochs: Math.max(1, Number(e.target.value) || 16) })}
                  className="w-full font-mono bg-[#0B0F17] border border-slate-800 rounded-lg px-3 py-2 text-slate-200"
                />
              </div>

              <div>
                <label className="block text-xs text-slate-400 mb-1">train_batch_size</label>
                <select
                  value={params.train_batch_size === null ? 'auto' : String(params.train_batch_size)}
                  onChange={(e) =>
                    setParams({
                      ...params,
                      train_batch_size: e.target.value === 'auto' ? null : Number(e.target.value),
                    })
                  }
                  className="w-full font-mono bg-[#0B0F17] border border-slate-800 rounded-lg px-3 py-2 text-slate-200"
                >
                  <option value="auto">None (Auto 32)</option>
                  <option value="16">16</option>
                  <option value="32">32</option>
                  <option value="64">64</option>
                  <option value="128">128</option>
                </select>
              </div>

              <div>
                <label className="block text-xs text-slate-400 mb-1">too_many_maps_threshold</label>
                <input
                  type="number"
                  min={10}
                  max={2000}
                  value={params.too_many_maps_threshold}
                  onChange={(e) =>
                    setParams({ ...params, too_many_maps_threshold: Math.max(10, Number(e.target.value) || 200) })
                  }
                  className="w-full font-mono bg-[#0B0F17] border border-slate-800 rounded-lg px-3 py-2 text-slate-200"
                />
              </div>

              <div>
                <label className="block text-xs text-slate-400 mb-1">train_epochs_many_maps</label>
                <input
                  type="number"
                  min={1}
                  max={50}
                  value={params.train_epochs_many_maps}
                  onChange={(e) =>
                    setParams({ ...params, train_epochs_many_maps: Math.max(1, Number(e.target.value) || 6) })
                  }
                  className="w-full font-mono bg-[#0B0F17] border border-slate-800 rounded-lg px-3 py-2 text-slate-200"
                />
              </div>

              <div>
                <label className="block text-xs text-slate-400 mb-1">data_split_count</label>
                <input
                  type="number"
                  min={10}
                  max={500}
                  value={params.data_split_count}
                  onChange={(e) =>
                    setParams({ ...params, data_split_count: Math.max(10, Number(e.target.value) || 80) })
                  }
                  className="w-full font-mono bg-[#0B0F17] border border-slate-800 rounded-lg px-3 py-2 text-slate-200"
                />
              </div>
            </div>

            <label className="flex items-center justify-between pt-2 text-sm text-slate-300 cursor-pointer">
              <span>plot_history (Loss &amp; MAE Chart)</span>
              <input
                type="checkbox"
                checked={params.plot_history}
                onChange={(e) => setParams({ ...params, plot_history: e.target.checked })}
                className="w-4 h-4 accent-sky-500"
              />
            </label>

            <button
              type="button"
              onClick={onStartTraining}
              disabled={trainingJob.isRunning || trainingMaps.length === 0}
              className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 text-sm font-semibold rounded-lg bg-sky-600 hover:bg-sky-500 text-white transition-colors whitespace-nowrap shrink-0 disabled:opacity-40"
            >
              <Play className="w-4 h-4" />
              {trainingJob.isRunning
                ? trainingJob.stage === 'preparing'
                  ? `Preparing Maps (${trainingJob.prepProcessed}/${trainingJob.prepTotal})...`
                  : `Training Epoch ${trainingJob.currentEpoch}/${trainingJob.totalEpochs}...`
                : hasDatasetCache
                ? 'Retrain Model (Cached Dataset)'
                : 'Start osu!mania Training'}
            </button>
            {hasDatasetCache && !trainingJob.isRunning && (
              <p className="text-[11px] text-emerald-400/90 text-center">
                Pre-extracted features &amp; FFTs are cached in memory — retraining skips dataset scanning unless maps or divisor change.
              </p>
            )}
          </div>

          {/* Built-in v7.0 Mania Models */}
          {presets && (
            <div className="bg-[#111827] border border-slate-800 rounded-xl p-5 space-y-3">
              <h2 className="text-base font-semibold text-slate-100">
                Built-in v7.0 Models (osu!mania)
              </h2>
              <p className="text-xs text-slate-400">
                Load or download the original HDF5 &amp; NPZ files from <span className="font-mono text-slate-300">v7.0/models/</span>.
              </p>

              <div className="space-y-2.5">
                {presets.rhythmModels.map((rm) => (
                  <div
                    key={rm.id}
                    className="p-3 rounded-lg bg-[#0B0F17] border border-slate-800 space-y-2"
                  >
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-sm font-medium text-slate-100">{rm.name}</span>
                      <span className="text-xs font-mono text-sky-400">{rm.keyRange}</span>
                    </div>
                    <p className="text-xs text-slate-400">
                      {rm.mapCount} maps · {(rm.fileSizeBytes / (1024 * 1024)).toFixed(2)} MB
                    </p>
                    <div className="flex items-center gap-2 pt-1">
                      <button
                        type="button"
                        onClick={() => onActivatePreset(rm.id)}
                        className="flex-1 px-2.5 py-1.5 text-xs font-medium rounded-md bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 whitespace-nowrap shrink-0"
                      >
                        Activate Model
                      </button>
                      <a
                        href={`/api/models/download/${rm.id}`}
                        className="px-2.5 py-1.5 text-xs font-medium rounded-md bg-slate-900 hover:bg-slate-800 text-slate-300 border border-slate-800 whitespace-nowrap shrink-0"
                      >
                        Download .h5
                      </a>
                    </div>
                  </div>
                ))}

                <div className="p-3 rounded-lg bg-[#0B0F17] border border-slate-800 space-y-2">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-sm font-medium text-slate-100">
                      {presets.patternDataset.name}
                    </span>
                    <span className="text-xs font-mono text-slate-400">
                      {(presets.patternDataset.fileSizeBytes / (1024 * 1024)).toFixed(2)} MB
                    </span>
                  </div>
                  <p className="text-xs font-mono text-slate-400 tabular-nums">
                    {Object.entries(presets.patternDataset.keyCounts)
                      .filter(([, count]) => count > 0)
                      .map(([k, count]) => `${k}: ${count.toLocaleString()}`)
                      .join(' · ')}
                  </p>
                  <div className="flex items-center gap-2 pt-1">
                    <a
                      href="/api/models/download/mania_pattern"
                      className="flex-1 text-center px-2.5 py-1.5 text-xs font-medium rounded-md bg-slate-900 hover:bg-slate-800 text-slate-300 border border-slate-800 whitespace-nowrap shrink-0"
                    >
                      Download .npz
                    </a>
                    {activeModel?.customPatterns && (
                      <button
                        type="button"
                        onClick={handleExportPatternNpz}
                        className="flex-1 px-2.5 py-1.5 text-xs font-medium rounded-md bg-sky-600/20 hover:bg-sky-600/30 text-sky-300 border border-sky-500/40 whitespace-nowrap shrink-0"
                      >
                        Export Trained .npz
                      </button>
                    )}
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Right 8 cols: Process, Results, Recommendations */}
        <div className="xl:col-span-8 space-y-6">
          {/* 1. Real-Time Pipeline Process */}
          <div className="bg-[#111827] border border-slate-800 rounded-xl p-5 space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <h2 className="text-base font-semibold text-slate-100">
                Real-Time Training Pipeline (01_Training.ipynb · Mania Branch)
              </h2>
              {(trainingJob.isRunning || trainingJob.elapsedMs > 0) && (
                <span className="text-xs font-mono text-sky-400 tabular-nums">
                  {trainingJob.isRunning ? 'Live · ' : 'Completed · '}
                  {(trainingJob.elapsedMs / 1000).toFixed(1)}s
                </span>
              )}
            </div>

            <div className="grid grid-cols-1 md:grid-cols-3 gap-3 text-xs">
              <div
                className={`p-3 rounded-lg border transition-colors ${
                  trainingJob.stage === 'preparing'
                    ? 'bg-sky-950/30 border-sky-500/70'
                    : trainingJob.stage === 'training' ||
                      trainingJob.stage === 'evaluating' ||
                      trainingJob.stage === 'patterns' ||
                      trainingJob.stage === 'done'
                    ? 'bg-[#0B0F17] border-emerald-700/60'
                    : 'bg-[#0B0F17] border-slate-800'
                }`}
              >
                <div className="flex items-center justify-between font-semibold text-slate-200">
                  <span>Stage 1 · Map Dataset Reader</span>
                  {trainingJob.datasetCacheHit && trainingJob.stage !== 'idle' && (
                    <span className="font-mono text-[10px] text-emerald-400">CACHED</span>
                  )}
                </div>
                <div className="text-slate-400 mt-1">
                  <span className="font-mono">mania_act_data_prep</span> reads ticks, BPM, SV, Tap/Hold labels, and 7-window FFT features.
                </div>
              </div>
              <div
                className={`p-3 rounded-lg border transition-colors ${
                  trainingJob.stage === 'training' || trainingJob.stage === 'evaluating'
                    ? 'bg-sky-950/30 border-sky-500/70'
                    : trainingJob.stage === 'patterns' || trainingJob.stage === 'done'
                    ? 'bg-[#0B0F17] border-emerald-700/60'
                    : 'bg-[#0B0F17] border-slate-800'
                }`}
              >
                <div className="font-semibold text-slate-200">Stage 2 · Rhythm Model</div>
                <div className="text-slate-400 mt-1">
                  <span className="font-mono">act_train_rhythm</span> trains CNN+Dense (RMSprop 0.001, MSE) &amp; computes ROC-AUC.
                </div>
              </div>
              <div
                className={`p-3 rounded-lg border transition-colors ${
                  trainingJob.stage === 'patterns'
                    ? 'bg-sky-950/30 border-sky-500/70'
                    : trainingJob.stage === 'done'
                    ? 'bg-[#0B0F17] border-emerald-700/60'
                    : 'bg-[#0B0F17] border-slate-800'
                }`}
              >
                <div className="font-semibold text-slate-200">Stage 3 · Pattern Dataset</div>
                <div className="text-slate-400 mt-1">
                  <span className="font-mono">step3_read_maps_pattern</span> indexes patterns per key count &amp; derives Generating defaults.
                </div>
              </div>
            </div>

            {/* Live Progress Bar & Metrics */}
            {trainingJob.stage !== 'idle' && (
              <div className="bg-[#0B0F17] border border-slate-800 rounded-lg p-3.5 space-y-2">
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                  <span className="font-medium text-slate-200">{trainingJob.stageLabel}</span>
                  <span className="font-mono text-slate-300 tabular-nums">
                    {trainingJob.stage === 'preparing' &&
                      `Maps ${trainingJob.prepProcessed}/${trainingJob.prepTotal}`}
                    {(trainingJob.stage === 'training' || trainingJob.stage === 'evaluating') &&
                      `Epoch ${trainingJob.currentEpoch}/${trainingJob.totalEpochs}${
                        trainingJob.batchTotal > 0
                          ? ` · Batch ${trainingJob.batchCurrent}/${trainingJob.batchTotal}`
                          : ''
                      }`}
                    {trainingJob.stage === 'patterns' && 'Indexing Patterns & Defaults...'}
                    {trainingJob.stage === 'done' &&
                      `Epoch ${trainingJob.totalEpochs}/${trainingJob.totalEpochs} Complete`}
                  </span>
                </div>
                <div className="w-full h-2 bg-slate-800 rounded-full overflow-hidden">
                  <div
                    className={`h-full transition-all duration-200 ${
                      trainingJob.stage === 'done'
                        ? 'bg-emerald-500'
                        : trainingJob.stage === 'error'
                        ? 'bg-rose-500'
                        : 'bg-sky-500'
                    }`}
                    style={{
                      width: `${
                        trainingJob.stage === 'done' || trainingJob.stage === 'error'
                          ? 100
                          : trainingJob.stage === 'preparing'
                          ? Math.max(
                              5,
                              Math.round(
                                (trainingJob.prepProcessed / Math.max(1, trainingJob.prepTotal)) * 25,
                              ),
                            )
                          : trainingJob.stage === 'training'
                          ? Math.min(
                              92,
                              25 +
                                Math.round(
                                  ((trainingJob.currentEpoch +
                                    (trainingJob.batchTotal > 0
                                      ? trainingJob.batchCurrent / trainingJob.batchTotal
                                      : 0)) /
                                    Math.max(1, trainingJob.totalEpochs)) *
                                    65,
                                ),
                            )
                          : 95
                      }%`,
                    }}
                  />
                </div>
              </div>
            )}

            <div
              ref={processLogRef}
              className="bg-[#0B0F17] border border-slate-800 rounded-lg p-3 max-h-48 overflow-y-auto font-mono text-xs space-y-1 text-slate-300"
            >
              {trainingJob.processLogs.length === 0 ? (
                <div className="text-slate-500">
                  Ready to train. Adjust parameters on the left and click Start osu!mania Training.
                </div>
              ) : (
                trainingJob.processLogs.map((log, i) => <div key={i}>{log}</div>)
              )}
            </div>
          </div>

          {/* 2. Results (Loss/MAE Chart + ROC-AUC Table + Pattern Stats) */}
          <div className="bg-[#111827] border border-slate-800 rounded-xl p-5 space-y-5">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h2 className="text-base font-semibold text-slate-100">
                  Training Results &amp; Model Evaluation
                </h2>
                {activeModel && (
                  <p className="text-xs text-slate-400 mt-0.5">
                    Active model: <span className="text-slate-200 font-medium">{activeModel.name}</span> ·{' '}
                    {activeModel.mapCount} maps · {activeModel.totalTicks.toLocaleString()} ticks
                  </p>
                )}
              </div>

              {activeModel && (
                <button
                  type="button"
                  onClick={onUseModelForGenerate}
                  className="px-3.5 py-2 text-xs font-semibold rounded-lg bg-sky-600 hover:bg-sky-500 text-white transition-colors whitespace-nowrap shrink-0"
                >
                  Continue to Beatmap Generator
                </button>
              )}
            </div>

            {params.plot_history && displayHistory.length > 0 && (
              <TrainingCurveSvg history={displayHistory} />
            )}

            {activeModel ? (
              <div className="grid grid-cols-1 md:grid-cols-2 gap-5">
                {/* AUC Evaluation Table */}
                <div className="border border-slate-800 rounded-lg overflow-hidden">
                  <div className="bg-[#0F1522] px-3.5 py-2 border-b border-slate-800 text-xs font-semibold text-slate-300">
                    ROC-AUC Evaluation (step2_evaluate)
                  </div>
                  <table className="w-full text-xs">
                    <tbody className="divide-y divide-slate-800/70">
                      {activeModel.aucScores.map((item) => (
                        <tr key={item.key}>
                          <td className="py-2 px-3.5 font-mono text-slate-200">{item.label}</td>
                          <td className="py-2 px-3.5 font-mono text-right font-semibold tabular-nums text-sky-400">
                            {item.auc !== null ? item.auc.toFixed(4) : 'N/A'}
                          </td>
                          <td className="py-2 px-3.5 text-slate-400">{item.note}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>

                {/* Pattern Stats Table */}
                <div className="border border-slate-800 rounded-lg overflow-hidden">
                  <div className="bg-[#0F1522] px-3.5 py-2 border-b border-slate-800 text-xs font-semibold text-slate-300">
                    Stored Patterns (mania_pattern_dataset)
                  </div>
                  <div className="p-3.5 text-xs space-y-2">
                    {Object.entries(activeModel.patternStats).filter(([, c]) => c > 0).length === 0 ? (
                      <p className="text-slate-500">No extracted patterns for this model.</p>
                    ) : (
                      <div className="grid grid-cols-2 gap-2 font-mono tabular-nums">
                        {Object.entries(activeModel.patternStats)
                          .filter(([, count]) => count > 0)
                          .map(([keyLabel, count]) => (
                            <div
                              key={keyLabel}
                              className="flex items-center justify-between px-2.5 py-1.5 rounded bg-[#0B0F17] border border-slate-800"
                            >
                              <span className="text-slate-300">{keyLabel}</span>
                              <span className="text-emerald-400">{count.toLocaleString()} patterns</span>
                            </div>
                          ))}
                      </div>
                    )}
                  </div>
                </div>
              </div>
            ) : (
              <div className="p-6 text-center border border-dashed border-slate-800 rounded-lg text-sm text-slate-500">
                No training results yet. Train on your dataset or activate a built-in v7.0 preset on the left.
              </div>
            )}
          </div>

          {/* 3. Recommendations */}
          <div className="bg-[#111827] border border-slate-800 rounded-xl p-5 space-y-3">
            <h2 className="text-base font-semibold text-slate-100">Training Recommendations</h2>
            {activeModel && activeModel.recommendations.length > 0 ? (
              <ul className="space-y-2 text-sm text-slate-300 list-disc pl-5">
                {activeModel.recommendations.map((rec, idx) => (
                  <li key={idx}>{rec}</li>
                ))}
              </ul>
            ) : (
              <ul className="space-y-2 text-sm text-slate-400 list-disc pl-5">
                <li>
                  Select 40–180 osu!mania beatmaps with similar difficulty and mapping style so <span className="font-mono text-slate-300">is_note_start</span> reaches the 0.80–0.90 target AUC.
                </li>
                <li>
                  Train Low-Key (4K–5K) and High-Key (6K–10K) datasets separately, matching the <span className="font-mono text-slate-300">v7.0/models/</span> split.
                </li>
                <li>
                  If map count exceeds <span className="font-mono text-slate-300">too_many_maps_threshold</span> (200), epochs automatically step down to <span className="font-mono text-slate-300">train_epochs_many_maps</span> (6).
                </li>
              </ul>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};

const TrainingCurveSvg: React.FC<{ history: EpochMetric[] }> = ({ history }) => {
  const width = 640;
  const height = 180;
  const pad = 28;

  const maxVal = Math.max(
    0.1,
    ...history.flatMap((h) => [h.loss, h.valLoss, h.mae, h.valMae]),
  );

  const toPoints = (getter: (h: EpochMetric) => number) =>
    history
      .map((h, i) => {
        const x =
          history.length === 1
            ? width / 2
            : pad + (i / (history.length - 1)) * (width - pad * 2);
        const y = height - pad - (getter(h) / maxVal) * (height - pad * 2);
        return `${x.toFixed(1)},${y.toFixed(1)}`;
      })
      .join(' ');

  const last = history[history.length - 1];

  return (
    <div className="bg-[#0B0F17] border border-slate-800 rounded-lg p-4 space-y-2">
      <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
        <div className="flex items-center gap-4">
          <span className="text-sky-400 font-mono">Train Loss: {last.loss.toFixed(4)}</span>
          <span className="text-amber-400 font-mono">Val Loss: {last.valLoss.toFixed(4)}</span>
          <span className="text-emerald-400 font-mono">Train MAE: {last.mae.toFixed(4)}</span>
          <span className="text-rose-400 font-mono">Val MAE: {last.valMae.toFixed(4)}</span>
        </div>
        <span className="text-slate-500 font-mono">Epoch 1..{history.length}</span>
      </div>

      <svg viewBox={`0 0 ${width} ${height}`} className="w-full h-44 overflow-visible">
        <line x1={pad} y1={height - pad} x2={width - pad} y2={height - pad} stroke="#1e293b" />
        <line x1={pad} y1={pad} x2={pad} y2={height - pad} stroke="#1e293b" />
        <polyline fill="none" stroke="#38bdf8" strokeWidth="2" points={toPoints((h) => h.loss)} />
        <polyline fill="none" stroke="#fbbf24" strokeWidth="2" strokeDasharray="4 3" points={toPoints((h) => h.valLoss)} />
        <polyline fill="none" stroke="#34d399" strokeWidth="1.5" points={toPoints((h) => h.mae)} />
        <polyline fill="none" stroke="#fb7185" strokeWidth="1.5" strokeDasharray="3 3" points={toPoints((h) => h.valMae)} />
      </svg>
    </div>
  );
};
