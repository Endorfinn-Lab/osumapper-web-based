export interface TimingPoint {
  time: number;
  msPerBeat: number;
  meter: number;
  uninherited: boolean;
  sliderMultiplier: number;
}

export interface ManiaHitObject {
  x: number;
  y: number;
  time: number;
  type: number;
  endTime: number;
  key: number;
  isHold: boolean;
}

export interface ManiaMapEntry {
  id: string;
  artist_name: string;
  artist_name_unicode: string;
  song_title: string;
  song_title_unicode: string;
  creator_name: string;
  difficulty: string;
  osu_file_name: string;
  folder_name: string;
  full_path: string;
  mode: number;
  key_count: number;
  n_hitcircles: number;
  n_holds: number;
  n_objects: number;
  bpm: number;
  approach_rate: number;
  circle_size: number;
  hp_drain: number;
  overall_difficulty: number;
  slider_velocity: number;
  drain_time: number;
  total_time: number;
  audio_filename: string;
  song_source: string;
  song_tags: string;
  timingPoints?: TimingPoint[];
  rawTimingLines?: string[];
  hitObjects?: ManiaHitObject[];
  rawOsuText?: string;
  audioFile?: File;
  sourceType: 'local-folder' | 'server-folder' | 'uploaded-file' | 'imported-list';
}

export interface TrainingParams {
  divisor: number;
  train_epochs: number;
  train_batch_size: number | null;
  plot_history: boolean;
  too_many_maps_threshold: number;
  train_epochs_many_maps: number;
  data_split_count: number;
}

export interface EpochMetric {
  epoch: number;
  loss: number;
  valLoss: number;
  mae: number;
  valMae: number;
}

export interface AucMetric {
  label: string;
  key: 'is_note_start' | 'is_circle' | 'is_hold' | 'is_note_end';
  auc: number | null;
  note: string;
}

export interface PatternKeyBucket {
  keyCount: number;
  patternCount: number;
  metronomeLength: number;
  availNoteBegin: number[];
  availNoteEnd: number[];
  availHold: number[];
  patternNoteBegin: number[][][];
  patternNoteEnd: number[][][];
}

export interface ModelDefaultGenParams {
  mania_key_count?: number;
  divisor: number;
  note_density: number;
  hold_favor: number;
  divisor_favor: number[];
  hold_max_ticks: number;
  hold_min_return: number;
  rotate_mode: 0 | 1 | 2 | 3 | 4;
  key_fix: 0 | 1 | 2 | 3;
  style_preference: ImprovisationStyle;
}

export interface PreparedTrainingCache {
  signature: string;
  divisor: number;
  mapCount: number;
  totalTicks: number;
  audioProcessedCount: number;
  features: number[][];
  labels: number[][];
  patternBuckets: Record<number, PatternKeyBucket>;
  derivedGenParams: ModelDefaultGenParams;
}

export interface TrainedManiaModel {
  id: string;
  name: string;
  source: 'trained' | 'imported-json' | 'imported-h5' | 'preset-lowkey' | 'preset-highkey';
  createdAt: string;
  keyProfile: string;
  mapCount: number;
  totalTicks: number;
  params: TrainingParams;
  defaultGenParams?: ModelDefaultGenParams;
  history: EpochMetric[];
  aucScores: AucMetric[];
  patternStats: Record<string, number>;
  customPatterns?: Record<number, PatternKeyBucket>;
  modelTopologyJson?: unknown;
  weightSpecs?: unknown;
  weightDataBase64?: string;
  audioFeatureEnabled: boolean;
  recommendations: string[];
}

export interface PresetInfo {
  rhythmModels: Array<{
    id: 'mania_lowkey' | 'mania_highkey';
    name: string;
    description: string;
    keyRange: string;
    mapCount: number;
    sampleMaps: string[];
    fileSizeBytes: number;
    defaultParams: {
      divisor: number;
      note_density: number;
      hold_favor: number;
      hold_max_ticks: number;
      hold_min_return: number;
      rotate_mode: number;
      key_fix: number;
    };
  }>;
  patternDataset: {
    id: string;
    name: string;
    mapCount: number;
    sampleMaps: string[];
    keyCounts: Record<string, number>;
    fileSizeBytes: number;
  };
}

export type ImprovisationStyle =
  | 'auto'
  | 'balanced'
  | 'stream'
  | 'jumpstream'
  | 'handstream'
  | 'jack'
  | 'chordjack'
  | 'trill'
  | 'technical'
  | 'ln';

export interface GeneratingParams {
  mania_key_count: number;
  divisor: number;
  bpm: number;
  offset: number;
  durationMs: number;
  note_density: number;
  hold_favor: number;
  divisor_favor: number[];
  hold_max_ticks: number;
  hold_min_return: number;
  rotate_mode: 0 | 1 | 2 | 3 | 4;
  key_fix: 0 | 1 | 2 | 3;
  style_preference: ImprovisationStyle;
  dominant_focus?: 'auto' | 'vocal' | 'instrumental';
  silence_gate: number;
  vocal_restraint: number;
  improvisation_level: number;
  dynamic_density: boolean;
  title: string;
  title_unicode?: string;
  artist: string;
  artist_unicode?: string;
  creator: string;
  version: string;
  source?: string;
  tags?: string;
  hp_drain: number;
  overall_difficulty: number;
  slider_velocity: number;
  audio_filename: string;
  timingPoints?: TimingPoint[];
  rawTimingLines?: string[];
}

export interface GeneratedManiaNote {
  begin: number;
  end: number;
  key: number;
  tick: number;
  isHold: boolean;
}

export interface GenerationReport {
  notes: GeneratedManiaNote[];
  keyCount: number;
  osuText: string;
  filename: string;
  processLogs: Array<{ step: string; detail: string; durationMs: number }>;
  stats: {
    totalNotes: number;
    tapCount: number;
    holdCount: number;
    holdRatio: number;
    avgNps: number;
    peakNps: number;
    durationSec: number;
    columnCounts: number[];
    divisorCounts: number[];
    matchedPatternGroups: number;
    fallbackPatternGroups: number;
    moddingAdjusted: number;
    restedQuietTicks: number;
    dominantSongStyle: string;
    sectionStyleCounts: {
      stream: number;
      jack: number;
      ln: number;
      vocal_solo: number;
      balanced: number;
      quiet: number;
    };
  };
  recommendations: string[];
}

export interface UploadJobState {
  isRunning: boolean;
  scanned: number;
  total: number;
  maniaFound: number;
  status: string;
  error: string;
}

export type TrainingStage =
  | 'idle'
  | 'preparing'
  | 'training'
  | 'evaluating'
  | 'patterns'
  | 'done'
  | 'error';

export interface TrainingJobState {
  isRunning: boolean;
  stage: TrainingStage;
  stageLabel: string;
  datasetCacheHit: boolean;
  prepProcessed: number;
  prepTotal: number;
  currentEpoch: number;
  totalEpochs: number;
  batchCurrent: number;
  batchTotal: number;
  elapsedMs: number;
  liveEpochMetrics: EpochMetric[];
  processLogs: string[];
  error: string;
  importStatus: string;
}

export interface GeneratingJobState {
  isGenerating: boolean;
  isDecodingAudio: boolean;
  timedOsuFileName: string | null;
  inputStatus: string;
  error: string;
}

