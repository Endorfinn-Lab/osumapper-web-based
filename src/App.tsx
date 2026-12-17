import React, { useEffect, useRef, useState } from 'react';
import { Loader2 } from 'lucide-react';
import { DatasetView } from './components/DatasetView';
import { GeneratingView } from './components/GeneratingView';
import { TrainingView } from './components/TrainingView';
import type {
  GeneratingJobState,
  GeneratingParams,
  GenerationReport,
  ManiaMapEntry,
  ModelDefaultGenParams,
  PresetInfo,
  PreparedTrainingCache,
  TrainedManiaModel,
  TrainingJobState,
  TrainingParams,
  UploadJobState,
} from './types/mania';
import { decodeAndAnalyzeAudio } from './utils/audioAnalyzer';
import {
  buildTrainingDatasetSignature,
  generateManiaChart,
  importModelFromFile,
  runManiaTrainingPipeline,
} from './utils/maniaEngine';
import {
  extractFilesFromDataTransfer,
  scanBrowserFiles,
  parseOsuText,
} from './utils/osuManiaParser';

type ActiveTab = 'dataset' | 'training' | 'generating';

export const DEFAULT_TRAINING_PARAMS: TrainingParams = {
  divisor: 4,
  train_epochs: 16,
  train_batch_size: null,
  plot_history: true,
  too_many_maps_threshold: 200,
  train_epochs_many_maps: 6,
  data_split_count: 80,
};

export const DEFAULT_GEN_PARAMS: GeneratingParams = {
  mania_key_count: 4,
  divisor: 4,
  bpm: 160,
  offset: 0,
  durationMs: 90000,
  note_density: 0.7,
  hold_favor: 0.5,
  divisor_favor: [0, 0, 0, 0],
  hold_max_ticks: 8,
  hold_min_return: 1,
  rotate_mode: 4,
  key_fix: 0,
  style_preference: 'auto',
  dominant_focus: 'auto',
  silence_gate: 0.55,
  vocal_restraint: 0.75,
  improvisation_level: 0.7,
  dynamic_density: true,
  title: 'Generated Mania Track',
  artist: 'Unknown Artist',
  creator: 'osumapper',
  version: '4K',
  hp_drain: 7.5,
  overall_difficulty: 8.0,
  slider_velocity: 1.4,
  audio_filename: 'audio.mp3',
};

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<ActiveTab>('dataset');
  const [presets, setPresets] = useState<PresetInfo | null>(null);

  // Dataset State
  const [libraryMaps, setLibraryMaps] = useState<ManiaMapEntry[]>([]);
  const [selectedIds, setSelectedIds] = useState<string[]>([]);
  const [maplistText, setMaplistText] = useState<string>('');
  const [osuRootPrefix, setOsuRootPrefix] = useState<string>('C:\\osu!\\Songs\\');
  const [uploadJob, setUploadJob] = useState<UploadJobState>({
    isRunning: false,
    scanned: 0,
    total: 0,
    maniaFound: 0,
    status: '',
    error: '',
  });
  const uploadRunIdRef = useRef(0);

  // Training State
  const [trainingMaps, setTrainingMaps] = useState<ManiaMapEntry[]>([]);
  const [trainParams, setTrainParams] = useState<TrainingParams>(DEFAULT_TRAINING_PARAMS);
  const [activeModel, setActiveModel] = useState<TrainedManiaModel | null>(null);
  const activeModelRef = useRef<TrainedManiaModel | null>(null);
  activeModelRef.current = activeModel;
  const preparedCacheRef = useRef<PreparedTrainingCache | null>(null);
  const [cachedDatasetInfo, setCachedDatasetInfo] = useState<{
    signature: string;
    totalTicks: number;
    audioProcessedCount: number;
  } | null>(null);

  const [trainingJob, setTrainingJob] = useState<TrainingJobState>({
    isRunning: false,
    stage: 'idle',
    stageLabel: 'Idle',
    datasetCacheHit: false,
    prepProcessed: 0,
    prepTotal: 0,
    currentEpoch: 0,
    totalEpochs: DEFAULT_TRAINING_PARAMS.train_epochs,
    batchCurrent: 0,
    batchTotal: 0,
    elapsedMs: 0,
    liveEpochMetrics: [],
    processLogs: [],
    error: '',
    importStatus: '',
  });
  const trainingRunIdRef = useRef(0);

  // Generating State
  const [genParams, setGenParams] = useState<GeneratingParams>(DEFAULT_GEN_PARAMS);
  const [selectedModelSource, setSelectedModelSource] = useState<string>('mania_lowkey');
  const [patternSource, setPatternSource] = useState<'server-v7' | 'trained-model'>('server-v7');
  const [syncedDefaultsNote, setSyncedDefaultsNote] = useState<string>(
    'Preset v7.0 · mania_lowkey (4K–5K)',
  );
  const [audioFile, setAudioFile] = useState<File | null>(null);
  const [audioBuffer, setAudioBuffer] = useState<AudioBuffer | null>(null);
  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const audioUrlRef = useRef<string | null>(null);
  const [generationReport, setGenerationReport] = useState<GenerationReport | null>(null);
  const [generatingJob, setGeneratingJob] = useState<GeneratingJobState>({
    isGenerating: false,
    isDecodingAudio: false,
    timedOsuFileName: null,
    inputStatus: '',
    error: '',
  });
  const generatingRunIdRef = useRef(0);
  const timedOsuLoadedRef = useRef(false);

  const resolveModelDefaultGenParams = (
    modelSource: string,
    modelObj: TrainedManiaModel | null,
    presetInfo: PresetInfo | null,
  ): { label: string; defaults: ModelDefaultGenParams } | null => {
    if (modelSource === 'active' && modelObj) {
      if (modelObj.defaultGenParams) {
        return { label: modelObj.name, defaults: modelObj.defaultGenParams };
      }
      const isHighKey = modelObj.keyProfile?.toLowerCase().includes('high');
      const div = modelObj.params?.divisor || 4;
      return {
        label: modelObj.name,
        defaults: {
          mania_key_count: isHighKey ? 7 : 4,
          divisor: div,
          note_density: isHighKey ? 0.7 : 0.65,
          hold_favor: isHighKey ? 0.5 : 0.25,
          divisor_favor: Array(div).fill(0),
          hold_max_ticks: 8,
          hold_min_return: 1,
          rotate_mode: 4,
          key_fix: isHighKey ? 3 : 0,
          style_preference: 'auto',
        },
      };
    }

    if (presetInfo && (modelSource === 'mania_lowkey' || modelSource === 'mania_highkey')) {
      const rm = presetInfo.rhythmModels.find((p) => p.id === modelSource);
      if (rm) {
        const div = rm.defaultParams.divisor || 4;
        return {
          label: rm.name,
          defaults: {
            mania_key_count: modelSource === 'mania_highkey' ? 7 : 4,
            divisor: div,
            note_density: rm.defaultParams.note_density,
            hold_favor: rm.defaultParams.hold_favor,
            divisor_favor: Array(div).fill(0),
            hold_max_ticks: rm.defaultParams.hold_max_ticks,
            hold_min_return: rm.defaultParams.hold_min_return,
            rotate_mode: (rm.defaultParams.rotate_mode as 0 | 1 | 2 | 3 | 4) ?? 4,
            key_fix: (rm.defaultParams.key_fix as 0 | 1 | 2 | 3) ?? (modelSource === 'mania_highkey' ? 3 : 0),
            style_preference: 'auto',
          },
        };
      }
    }
    return null;
  };

  const applyModelDefaultsToGenerating = (
    modelSource: string,
    modelObj: TrainedManiaModel | null = activeModel,
    presetInfo: PresetInfo | null = presets,
  ) => {
    const resolved = resolveModelDefaultGenParams(modelSource, modelObj, presetInfo);
    if (!resolved) return;
    const d = resolved.defaults;
    const div = Math.max(1, Math.min(8, d.divisor || 4));
    const alignedDivisorFavor = Array.from({ length: div }, (_, idx) => d.divisor_favor?.[idx] ?? 0);

    setGenParams((prev) => {
      const targetKey = timedOsuLoadedRef.current
        ? prev.mania_key_count
        : d.mania_key_count ?? prev.mania_key_count;
      const safeKeyFix = timedOsuLoadedRef.current
        ? targetKey <= 5
          ? 0
          : d.key_fix
        : d.key_fix;

      return {
        ...prev,
        mania_key_count: targetKey,
        version:
          !timedOsuLoadedRef.current && /^\d+K$/i.test(prev.version.trim())
            ? `${targetKey}K`
            : prev.version,
        divisor: div,
        note_density: d.note_density,
        hold_favor: d.hold_favor,
        divisor_favor: alignedDivisorFavor,
        hold_max_ticks: d.hold_max_ticks,
        hold_min_return: d.hold_min_return,
        rotate_mode: d.rotate_mode,
        key_fix: safeKeyFix,
        style_preference: d.style_preference,
      };
    });

    setSyncedDefaultsNote(resolved.label);

    if (
      modelSource === 'active' &&
      modelObj?.customPatterns &&
      Object.values(modelObj.customPatterns).some((b) => b.patternCount >= 16)
    ) {
      setPatternSource('trained-model');
    } else if (modelSource !== 'active') {
      setPatternSource('server-v7');
    }
  };

  const handleSelectModelSource = (source: string) => {
    setSelectedModelSource(source);
    applyModelDefaultsToGenerating(source, activeModel, presets);
  };

  useEffect(() => {
    fetch('/api/presets')
      .then((r) => (r.ok ? r.json() : null))
      .then((data: PresetInfo | null) => {
        if (data) {
          setPresets(data);
          if (!activeModelRef.current) {
            applyModelDefaultsToGenerating('mania_lowkey', null, data);
          }
        }
      })
      .catch(() => {});

    fetch('/api/maplist')
      .then((r) => (r.ok ? r.json() : null))
      .then((data: { contents?: string } | null) => {
        if (data?.contents && data.contents.trim() !== '# .osu paths here') {
          setMaplistText(data.contents);
        }
      })
      .catch(() => {});

    return () => {
      if (audioUrlRef.current) {
        URL.revokeObjectURL(audioUrlRef.current);
      }
    };
  }, []);

  useEffect(() => {
    if (activeModel) {
      setSelectedModelSource('active');
      applyModelDefaultsToGenerating('active', activeModel, presets);
    } else {
      setSelectedModelSource((prev) => (prev === 'active' ? 'mania_lowkey' : prev));
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeModel]);

  // Background Task 1: Upload osu!/Songs folder or files (NEVER auto-creates maplist)
  const startUploadFiles = async (files: FileList | File[], mergeWithExisting: boolean) => {
    const runId = ++uploadRunIdRef.current;
    setUploadJob({
      isRunning: true,
      scanned: 0,
      total: files.length,
      maniaFound: 0,
      status: 'Processing uploaded osu!/Songs files in background and filtering Mode 3 (osu!mania)...',
      error: '',
    });

    try {
      const result = await scanBrowserFiles(files, {
        onProgress: (p) => {
          if (uploadRunIdRef.current !== runId) return;
          setUploadJob((prev) => ({
            ...prev,
            scanned: p.scanned,
            total: p.total,
            maniaFound: p.maniaFound,
            status: `Scanning ${p.scanned}/${p.total} .osu files in background (${p.maniaFound} osu!mania found)...`,
          }));
        },
      });

      if (uploadRunIdRef.current !== runId) return;

      if (result.totalOsuScanned === 0) {
        setUploadJob({
          isRunning: false,
          scanned: 0,
          total: 0,
          maniaFound: 0,
          status: '',
          error: 'No .osu files were found inside the uploaded folder.',
        });
        return;
      }

      if (result.maps.length === 0) {
        setUploadJob({
          isRunning: false,
          scanned: result.totalOsuScanned,
          total: result.totalOsuScanned,
          maniaFound: 0,
          status: '',
          error: `Found ${result.totalOsuScanned} .osu files, but none are osu!mania mode (Mode: 3).`,
        });
        return;
      }

      if (mergeWithExisting) {
        setLibraryMaps((prev) => {
          const mapById = new Map(prev.map((m) => [m.id, m]));
          for (const m of result.maps) mapById.set(m.id, m);
          return Array.from(mapById.values());
        });
        setUploadJob({
          isRunning: false,
          scanned: result.totalOsuScanned,
          total: result.totalOsuScanned,
          maniaFound: result.maps.length,
          status: `Uploaded and added ${result.maps.length} osu!mania beatmaps from ${result.totalOsuScanned} .osu files (${result.skippedNonMania} non-mania skipped). Select maps in the table to build your maplist.`,
          error: '',
        });
      } else {
        // Upload folder replaces library ONLY; never auto-creates selectedIds or maplistText
        setLibraryMaps(result.maps);
        setSelectedIds([]);
        setUploadJob({
          isRunning: false,
          scanned: result.totalOsuScanned,
          total: result.totalOsuScanned,
          maniaFound: result.maps.length,
          status: `Uploaded ${result.maps.length} osu!mania beatmaps out of ${result.totalOsuScanned} .osu files (${result.skippedNonMania} non-mania filtered out). Select maps or click Select All to create your maplist.`,
          error: '',
        });
      }
    } catch (err) {
      if (uploadRunIdRef.current !== runId) return;
      setUploadJob({
        isRunning: false,
        scanned: 0,
        total: 0,
        maniaFound: 0,
        status: '',
        error: `Failed to process uploaded folder: ${(err as Error).message}`,
      });
    }
  };

  const startDropUpload = async (dataTransfer: DataTransfer) => {
    const runId = ++uploadRunIdRef.current;
    setUploadJob({
      isRunning: true,
      scanned: 0,
      total: 0,
      maniaFound: 0,
      status: 'Reading dropped osu!/Songs folder entries in background...',
      error: '',
    });

    try {
      const files = await extractFilesFromDataTransfer(dataTransfer);
      if (uploadRunIdRef.current !== runId) return;
      if (files.length === 0) {
        setUploadJob({
          isRunning: false,
          scanned: 0,
          total: 0,
          maniaFound: 0,
          status: '',
          error: 'No .osu or audio files found in the dropped folder.',
        });
        return;
      }
      await startUploadFiles(files, false);
    } catch (err) {
      if (uploadRunIdRef.current !== runId) return;
      setUploadJob({
        isRunning: false,
        scanned: 0,
        total: 0,
        maniaFound: 0,
        status: '',
        error: `Failed to read dropped folder: ${(err as Error).message}`,
      });
    }
  };

  const handleSendToTraining = (mapsToTrain: ManiaMapEntry[]) => {
    setTrainingMaps(mapsToTrain);
    setActiveTab('training');
  };

  const currentDatasetSignature = buildTrainingDatasetSignature(trainingMaps, trainParams.divisor);
  const hasDatasetCache = Boolean(
    cachedDatasetInfo &&
      trainingMaps.length > 0 &&
      cachedDatasetInfo.signature === currentDatasetSignature,
  );

  // Background Task 2: Training Pipeline (reuses prepared dataset cache on retrain + streams realtime metrics)
  const startTraining = async () => {
    const runId = ++trainingRunIdRef.current;
    const expectedEpochs =
      trainingMaps.length >= trainParams.too_many_maps_threshold
        ? trainParams.train_epochs_many_maps
        : trainParams.train_epochs;

    const sig = buildTrainingDatasetSignature(trainingMaps, trainParams.divisor);
    const cacheWillHit = Boolean(
      preparedCacheRef.current &&
        preparedCacheRef.current.signature === sig &&
        preparedCacheRef.current.divisor === trainParams.divisor,
    );

    const startMs = performance.now();
    const timer = window.setInterval(() => {
      if (trainingRunIdRef.current !== runId) return;
      setTrainingJob((prev) =>
        prev.isRunning ? { ...prev, elapsedMs: Math.round(performance.now() - startMs) } : prev,
      );
    }, 250);

    setTrainingJob((prev) => ({
      ...prev,
      isRunning: true,
      stage: 'preparing',
      stageLabel: cacheWillHit
        ? 'Reusing cached dataset (skipping redundant file read)...'
        : 'Stage 1: Reading maps & extracting FFT features...',
      datasetCacheHit: cacheWillHit,
      prepProcessed: cacheWillHit ? trainingMaps.length : 0,
      prepTotal: trainingMaps.length,
      currentEpoch: 0,
      totalEpochs: expectedEpochs,
      batchCurrent: 0,
      batchTotal: 0,
      elapsedMs: 0,
      liveEpochMetrics: [],
      processLogs: [],
      error: '',
    }));

    try {
      const trained = await runManiaTrainingPipeline(
        trainingMaps,
        trainParams,
        {
          onStage: (stage, stageLabel, datasetCacheHit) => {
            if (trainingRunIdRef.current !== runId) return;
            setTrainingJob((prev) => ({
              ...prev,
              stage,
              stageLabel,
              datasetCacheHit,
            }));
          },
          onPrepProgress: (processed, total) => {
            if (trainingRunIdRef.current !== runId) return;
            setTrainingJob((prev) => ({
              ...prev,
              prepProcessed: processed,
              prepTotal: total,
            }));
          },
          onBatch: (batchCurrent, batchTotal) => {
            if (trainingRunIdRef.current !== runId) return;
            setTrainingJob((prev) => ({
              ...prev,
              batchCurrent,
              batchTotal,
            }));
          },
          onStepLog: (msg) => {
            if (trainingRunIdRef.current !== runId) return;
            setTrainingJob((prev) => ({
              ...prev,
              processLogs: [...prev.processLogs, msg],
            }));
          },
          onEpoch: (metric, total) => {
            if (trainingRunIdRef.current !== runId) return;
            setTrainingJob((prev) => ({
              ...prev,
              currentEpoch: metric.epoch,
              totalEpochs: total,
              batchCurrent: prev.batchTotal,
              liveEpochMetrics: [...prev.liveEpochMetrics, metric],
            }));
          },
          onCacheReady: (cache) => {
            preparedCacheRef.current = cache;
            setCachedDatasetInfo({
              signature: cache.signature,
              totalTicks: cache.totalTicks,
              audioProcessedCount: cache.audioProcessedCount,
            });
          },
        },
        {
          cachedDataset: preparedCacheRef.current,
          datasetSignature: sig,
        },
      );

      if (trainingRunIdRef.current !== runId) return;
      setActiveModel(trained);
      setTrainingJob((prev) => ({
        ...prev,
        isRunning: false,
        stage: 'done',
        stageLabel: 'Training complete — Generating defaults synced',
        elapsedMs: Math.round(performance.now() - startMs),
        processLogs: [
          ...prev.processLogs,
          `Done in ${((performance.now() - startMs) / 1000).toFixed(1)}s! Model "${trained.name}" and Generating default parameters are ready.`,
        ],
      }));
    } catch (err) {
      if (trainingRunIdRef.current !== runId) return;
      setTrainingJob((prev) => ({
        ...prev,
        isRunning: false,
        stage: 'error',
        stageLabel: 'Training failed',
        elapsedMs: Math.round(performance.now() - startMs),
        error: (err as Error).message,
      }));
    } finally {
      window.clearInterval(timer);
    }
  };

  const handleImportModelFile = async (file: File) => {
    setTrainingJob((prev) => ({ ...prev, error: '', importStatus: '' }));
    try {
      const res = await importModelFromFile(file);
      if (res.model) {
        setActiveModel(res.model);
        setTrainingJob((prev) => ({
          ...prev,
          importStatus: `Model "${res.model!.name}" imported successfully and synced to Generating defaults.`,
        }));
      } else if (res.importedPatternStats) {
        setTrainingJob((prev) => ({
          ...prev,
          importStatus: `Pattern dataset .npz imported successfully (${Object.entries(
            res.importedPatternStats!,
          )
            .filter(([, count]) => count > 0)
            .map(([k, count]) => `${k}: ${count}`)
            .join(', ')}).`,
        }));
      }
    } catch (err) {
      setTrainingJob((prev) => ({ ...prev, error: (err as Error).message }));
    }
  };

  const handleLoadBuiltinPreset = (presetId: 'mania_lowkey' | 'mania_highkey') => {
    if (!presets) return;
    const info = presets.rhythmModels.find((p) => p.id === presetId);
    if (!info) return;

    const div = info.defaultParams.divisor || 4;
    const presetModel: TrainedManiaModel = {
      id: `preset_${presetId}`,
      name: info.name,
      source: presetId === 'mania_lowkey' ? 'preset-lowkey' : 'preset-highkey',
      createdAt: new Date().toISOString(),
      keyProfile: info.keyRange,
      mapCount: info.mapCount,
      totalTicks: info.mapCount * 1200,
      params: {
        ...DEFAULT_TRAINING_PARAMS,
        divisor: div,
      },
      defaultGenParams: {
        mania_key_count: presetId === 'mania_highkey' ? 7 : 4,
        divisor: div,
        note_density: info.defaultParams.note_density,
        hold_favor: info.defaultParams.hold_favor,
        divisor_favor: Array(div).fill(0),
        hold_max_ticks: info.defaultParams.hold_max_ticks,
        hold_min_return: info.defaultParams.hold_min_return,
        rotate_mode: (info.defaultParams.rotate_mode as 0 | 1 | 2 | 3 | 4) ?? 4,
        key_fix: (info.defaultParams.key_fix as 0 | 1 | 2 | 3) ?? (presetId === 'mania_highkey' ? 3 : 0),
        style_preference: 'auto',
      },
      history: [],
      aucScores: [
        { label: 'is_note_start', key: 'is_note_start', auc: 0.87, note: 'Pretrained v7.0 reference' },
        { label: 'is_circle (Tap)', key: 'is_circle', auc: 0.82, note: 'Pretrained v7.0 reference' },
        { label: 'is_hold (LN)', key: 'is_hold', auc: 0.78, note: 'Pretrained v7.0 reference' },
        { label: 'is_note_end', key: 'is_note_end', auc: 0.81, note: 'Pretrained v7.0 reference' },
      ],
      patternStats: presets.patternDataset.keyCounts,
      audioFeatureEnabled: true,
      recommendations: [
        `Built-in preset ${info.name} uses ${info.mapCount} reference maps and mania_pattern_dataset.npz (${Object.entries(
          presets.patternDataset.keyCounts,
        )
          .filter(([, c]) => c > 0)
          .map(([k, c]) => `${k}:${c}`)
          .join(', ')}).`,
      ],
    };

    setActiveModel(presetModel);
    setTrainingJob((prev) => ({
      ...prev,
      error: '',
      importStatus: `Preset ${info.name} loaded and synced to Generating defaults.`,
    }));
  };

  const handleQuickTrainingOsuUpload = async (files: FileList) => {
    try {
      const res = await scanBrowserFiles(files);
      if (res.maps.length > 0) {
        setTrainingMaps(res.maps);
        setTrainingJob((prev) => ({
          ...prev,
          error: '',
          importStatus: `Loaded ${res.maps.length} osu!mania beatmaps for training.`,
        }));
      } else {
        setTrainingJob((prev) => ({
          ...prev,
          error: 'Uploaded files do not contain any osu!mania (Mode: 3) beatmaps.',
        }));
      }
    } catch (err) {
      setTrainingJob((prev) => ({
        ...prev,
        error: `Failed to read uploaded .osu files: ${(err as Error).message}`,
      }));
    }
  };

  // Background Task 3: Audio Decode + Beatmap Generation
  const startAudioUpload = async (file: File) => {
    setGeneratingJob((prev) => ({
      ...prev,
      isDecodingAudio: true,
      error: '',
      inputStatus: 'Decoding audio and estimating BPM & Offset in background...',
    }));

    try {
      const analysis = await decodeAndAnalyzeAudio(file);
      if (audioUrlRef.current) URL.revokeObjectURL(audioUrlRef.current);
      const nextUrl = URL.createObjectURL(file);
      audioUrlRef.current = nextUrl;

      setAudioFile(file);
      setAudioBuffer(analysis.audioBuffer);
      setAudioUrl(nextUrl);

      const cleanTitle = file.name.replace(/\.[^/.]+$/, '');
      setGenParams((prev) => {
        if (timedOsuLoadedRef.current) {
          return {
            ...prev,
            durationMs: Math.max(prev.durationMs, analysis.durationMs),
            audio_filename: file.name,
          };
        }
        return {
          ...prev,
          bpm: analysis.estimatedBpm,
          offset: analysis.estimatedOffsetMs,
          durationMs: analysis.durationMs,
          timingPoints: undefined,
          rawTimingLines: undefined,
          title: prev.title === 'Generated Mania Track' ? cleanTitle : prev.title,
          audio_filename: file.name,
        };
      });

      setGeneratingJob((prev) => ({
        ...prev,
        isDecodingAudio: false,
        inputStatus: prev.timedOsuFileName
          ? `Audio "${file.name}" linked (${(analysis.durationMs / 1000).toFixed(1)}s) while preserving timing & metadata from "${prev.timedOsuFileName}".`
          : `Audio "${file.name}" loaded (${(analysis.durationMs / 1000).toFixed(1)}s · Estimated BPM: ${analysis.estimatedBpm} · Offset: ${analysis.estimatedOffsetMs}ms).`,
      }));
    } catch (err) {
      setGeneratingJob((prev) => ({
        ...prev,
        isDecodingAudio: false,
        error: `Failed to decode audio file: ${(err as Error).message}`,
        inputStatus: '',
      }));
    }
  };

  const startTimedOsuUpload = async (file: File) => {
    setGeneratingJob((prev) => ({ ...prev, error: '' }));
    try {
      const text = await file.text();
      const parsed = parseOsuText(text, {
        fileName: file.name,
        folderName: 'TimedInput',
        fullPath: file.name,
        sourceType: 'uploaded-file',
      });

      if (!parsed) {
        setGeneratingJob((prev) => ({
          ...prev,
          error: 'The uploaded .osu file is not Mode 3 (osu!mania). Ensure Mode: 3 is set in [General].',
        }));
        return;
      }

      const uninheritedSections = parsed.timingPoints?.filter((t) => t.uninherited) || [];
      const firstUninherited = uninheritedSections[0];
      const offset = firstUninherited ? Math.round(firstUninherited.time) : 0;

      setGenParams((prev) => ({
        ...prev,
        mania_key_count: parsed.key_count,
        key_fix: parsed.key_count <= 5 ? 0 : 3,
        bpm: parsed.bpm,
        offset,
        timingPoints: parsed.timingPoints,
        rawTimingLines: parsed.rawTimingLines,
        durationMs: parsed.total_time > 0 ? parsed.total_time + 1500 : prev.durationMs,
        title: parsed.song_title || prev.title,
        title_unicode: parsed.song_title_unicode || parsed.song_title || prev.title_unicode,
        artist: parsed.artist_name || prev.artist,
        artist_unicode: parsed.artist_name_unicode || parsed.artist_name || prev.artist_unicode,
        creator: parsed.creator_name || prev.creator,
        version: parsed.difficulty || prev.version,
        source: parsed.song_source,
        tags: parsed.song_tags,
        hp_drain: parsed.hp_drain,
        overall_difficulty: parsed.overall_difficulty,
        slider_velocity: parsed.slider_velocity,
        audio_filename: parsed.audio_filename || prev.audio_filename,
      }));

      timedOsuLoadedRef.current = true;
      const multiBpmNote =
        uninheritedSections.length > 1 ? ` · ${uninheritedSections.length} timing sections` : '';
      setGeneratingJob((prev) => ({
        ...prev,
        timedOsuFileName: file.name,
        inputStatus: `Timed .osu "${file.name}" loaded (${parsed.key_count}K · BPM ${parsed.bpm} · Offset ${offset}ms${multiBpmNote}). Timing & metadata locked from .osu.`,
      }));
    } catch (err) {
      setGeneratingJob((prev) => ({
        ...prev,
        error: `Failed to parse .osu file: ${(err as Error).message}`,
      }));
    }
  };

  const handleClearTimedOsu = () => {
    timedOsuLoadedRef.current = false;
    setGenParams((prev) => ({
      ...prev,
      timingPoints: undefined,
      rawTimingLines: undefined,
    }));
    setGeneratingJob((prev) => ({
      ...prev,
      timedOsuFileName: null,
      inputStatus: 'Cleared uploaded .osu timing lock.',
      error: '',
    }));
  };

  const startGenerateBeatmap = async () => {
    const runId = ++generatingRunIdRef.current;
    setGeneratingJob((prev) => ({
      ...prev,
      isGenerating: true,
      error: '',
    }));

    try {
      const effectiveModel =
        selectedModelSource === 'active'
          ? activeModel
          : presets
          ? {
              id: selectedModelSource,
              name:
                presets.rhythmModels.find((m) => m.id === selectedModelSource)?.name ||
                selectedModelSource,
              source:
                selectedModelSource === 'mania_highkey'
                  ? ('preset-highkey' as const)
                  : ('preset-lowkey' as const),
              createdAt: '',
              keyProfile: selectedModelSource === 'mania_highkey' ? '6K–10K' : '4K–5K',
              mapCount: 190,
              totalTicks: 0,
              params: {
                ...DEFAULT_TRAINING_PARAMS,
                divisor: genParams.divisor,
              },
              defaultGenParams:
                resolveModelDefaultGenParams(selectedModelSource, null, presets)?.defaults,
              history: [],
              aucScores: [],
              patternStats: presets.patternDataset.keyCounts,
              audioFeatureEnabled: true,
              recommendations: [],
            }
          : null;

      const res = await generateManiaChart(genParams, {
        audioBuffer,
        activeModel: effectiveModel,
        patternSource,
      });

      if (generatingRunIdRef.current !== runId) return;
      setGenerationReport(res);
    } catch (err) {
      if (generatingRunIdRef.current !== runId) return;
      setGeneratingJob((prev) => ({
        ...prev,
        error: (err as Error).message,
      }));
    } finally {
      if (generatingRunIdRef.current === runId) {
        setGeneratingJob((prev) => ({ ...prev, isGenerating: false }));
      }
    }
  };

  const activeBackgroundTasks: Array<{ label: string; tab: ActiveTab }> = [];
  if (uploadJob.isRunning) {
    const pct = uploadJob.total > 0 ? `${uploadJob.scanned}/${uploadJob.total}` : 'reading...';
    activeBackgroundTasks.push({
      label: `Uploading Songs (${pct})`,
      tab: 'dataset',
    });
  }
  if (trainingJob.isRunning) {
    activeBackgroundTasks.push({
      label: `Training Model (Epoch ${trainingJob.currentEpoch}/${trainingJob.totalEpochs})`,
      tab: 'training',
    });
  }
  if (generatingJob.isDecodingAudio) {
    activeBackgroundTasks.push({
      label: 'Decoding Audio FFT',
      tab: 'generating',
    });
  }
  if (generatingJob.isGenerating) {
    activeBackgroundTasks.push({
      label: 'Generating Beatmap',
      tab: 'generating',
    });
  }

  return (
    <div className="min-h-screen bg-[#0B0F17] text-slate-100 flex flex-col">
      {/* Top Bar: strict 3-zone contract */}
      <header className="border-b border-slate-800/90 bg-[#0B0F17]/95 backdrop-blur sticky top-0 z-20">
        <div className="max-w-[1440px] mx-auto px-6 h-16 flex items-center justify-between gap-8">
          {/* Zone 1: Single-line wordmark */}
          <button
            type="button"
            onClick={() => setActiveTab('dataset')}
            className="text-lg font-display font-bold tracking-tight text-slate-100 whitespace-nowrap shrink-0 hover:text-sky-400 transition-colors"
          >
            osumapper Mania Studio
          </button>

          {/* Zone 2: Navigation links */}
          <nav className="flex items-center gap-6 text-sm font-medium">
            <button
              type="button"
              onClick={() => setActiveTab('dataset')}
              className={`py-1 transition-colors whitespace-nowrap shrink-0 border-b-2 ${
                activeTab === 'dataset'
                  ? 'text-white border-sky-500'
                  : 'text-slate-400 border-transparent hover:text-slate-200'
              }`}
            >
              Creating Dataset
            </button>
            <button
              type="button"
              onClick={() => setActiveTab('training')}
              className={`py-1 transition-colors whitespace-nowrap shrink-0 border-b-2 ${
                activeTab === 'training'
                  ? 'text-white border-sky-500'
                  : 'text-slate-400 border-transparent hover:text-slate-200'
              }`}
            >
              Training Model
            </button>
            <button
              type="button"
              onClick={() => setActiveTab('generating')}
              className={`py-1 transition-colors whitespace-nowrap shrink-0 border-b-2 ${
                activeTab === 'generating'
                  ? 'text-white border-sky-500'
                  : 'text-slate-400 border-transparent hover:text-slate-200'
              }`}
            >
              Generating Beatmap
            </button>
          </nav>

          {/* Zone 3: 1 primary action */}
          <div className="shrink-0">
            <button
              type="button"
              onClick={() => setActiveTab('generating')}
              className="px-4 py-2 text-xs font-semibold rounded-lg bg-sky-600 hover:bg-sky-500 text-white transition-colors whitespace-nowrap shrink-0"
            >
              Open Mania Generator
            </button>
          </div>
        </div>
      </header>

      {/* Active Background Tasks Bar (visible only while jobs run in background) */}
      {activeBackgroundTasks.length > 0 && (
        <div className="bg-sky-950/40 border-b border-sky-800/60">
          <div className="max-w-[1440px] mx-auto px-6 py-2 flex flex-wrap items-center gap-4 text-xs text-sky-200">
            <span className="inline-flex items-center gap-1.5 font-medium text-sky-300">
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
              Running in Background:
            </span>
            {activeBackgroundTasks.map((task, idx) => (
              <button
                key={idx}
                type="button"
                onClick={() => setActiveTab(task.tab)}
                className="font-mono underline-offset-2 hover:underline text-slate-200"
              >
                {task.label}
              </button>
            ))}
          </div>
        </div>
      )}

      {/* Main Content: Keep views mounted so local filters/canvas/audio states survive tab switches */}
      <main className="flex-1 max-w-[1440px] w-full mx-auto px-6 py-6">
        <div className={activeTab === 'dataset' ? '' : 'hidden'}>
          <DatasetView
            libraryMaps={libraryMaps}
            selectedIds={selectedIds}
            setSelectedIds={setSelectedIds}
            maplistText={maplistText}
            setMaplistText={setMaplistText}
            osuRootPrefix={osuRootPrefix}
            setOsuRootPrefix={setOsuRootPrefix}
            uploadJob={uploadJob}
            setUploadJob={setUploadJob}
            presets={presets}
            onUploadFiles={startUploadFiles}
            onDropFolder={startDropUpload}
            onSendToTraining={handleSendToTraining}
          />
        </div>

        <div className={activeTab === 'training' ? '' : 'hidden'}>
          <TrainingView
            trainingMaps={trainingMaps}
            params={trainParams}
            setParams={setTrainParams}
            activeModel={activeModel}
            trainingJob={trainingJob}
            hasDatasetCache={hasDatasetCache}
            cachedDatasetInfo={cachedDatasetInfo}
            presets={presets}
            onStartTraining={startTraining}
            onImportModelFile={handleImportModelFile}
            onActivatePreset={handleLoadBuiltinPreset}
            onQuickOsuUpload={handleQuickTrainingOsuUpload}
            onUseModelForGenerate={() => setActiveTab('generating')}
          />
        </div>

        <div className={activeTab === 'generating' ? '' : 'hidden'}>
          <GeneratingView
            activeModel={activeModel}
            presets={presets}
            params={genParams}
            setParams={setGenParams}
            selectedModelSource={selectedModelSource}
            setSelectedModelSource={handleSelectModelSource}
            patternSource={patternSource}
            setPatternSource={setPatternSource}
            syncedDefaultsNote={syncedDefaultsNote}
            onApplyModelDefaults={() => applyModelDefaultsToGenerating(selectedModelSource, activeModel, presets)}
            audioFile={audioFile}
            audioUrl={audioUrl}
            report={generationReport}
            generatingJob={generatingJob}
            onUploadAudio={startAudioUpload}
            onUploadTimedOsu={startTimedOsuUpload}
            onClearTimedOsu={handleClearTimedOsu}
            onGenerate={startGenerateBeatmap}
          />
        </div>
      </main>
    </div>
  );
};

export default App;
