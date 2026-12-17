import * as tf from '@tensorflow/tfjs';
import JSZip from 'jszip';
import type {
  AucMetric,
  EpochMetric,
  GeneratedManiaNote,
  GeneratingParams,
  GenerationReport,
  ImprovisationStyle,
  ManiaMapEntry,
  ModelDefaultGenParams,
  PatternKeyBucket,
  PreparedTrainingCache,
  TimingPoint,
  TrainedManiaModel,
  TrainingParams,
  TrainingStage,
} from '../types/mania';
import {
  type AudioGroupProfile,
  type DetectedSectionStyle,
  decodeAndAnalyzeAudio,
  extractAudioTickFeatures,
} from './audioAnalyzer';
import {
  extractLastMask,
  scoreDatasetPatternForStyle,
  synthesizeManiaArchetypeGroup,
} from './maniaPatternVocabulary';
import { buildManiaOsuText, getManiaOsuFilename } from './osuManiaParser';

// Encode a 1D/3D Int32Array into NumPy .npy v1.0 binary format
function encodeNpyInt32(data: Int32Array, shape: number[]): Uint8Array {
  const shapeStr = shape.length === 1 ? `(${shape[0]},)` : `(${shape.join(', ')})`;
  const dict = `{'descr': '<i4', 'fortran_order': False, 'shape': ${shapeStr}, }`;
  const magicPlusVerAndLen = 10;
  const rawHeaderLen = dict.length + 1;
  const pad = (16 - ((magicPlusVerAndLen + rawHeaderLen) % 16)) % 16;
  const headerStr = dict + ' '.repeat(pad) + '\n';
  const headerBytes = new TextEncoder().encode(headerStr);

  const out = new Uint8Array(10 + headerBytes.length + data.byteLength);
  out[0] = 0x93;
  out[1] = 0x4e; // N
  out[2] = 0x55; // U
  out[3] = 0x4d; // M
  out[4] = 0x50; // P
  out[5] = 0x59; // Y
  out[6] = 1; // major
  out[7] = 0; // minor
  out[8] = headerBytes.length & 0xff;
  out[9] = (headerBytes.length >> 8) & 0xff;
  out.set(headerBytes, 10);
  out.set(new Uint8Array(data.buffer, data.byteOffset, data.byteLength), 10 + headerBytes.length);
  return out;
}

function arrayToFlags(arr: number[]): number {
  let mask = 0;
  for (let i = 0; i < arr.length; i++) {
    if (arr[i]) mask += Math.pow(2, i);
  }
  return mask;
}

function bitwiseContains(container: number, item: number): boolean {
  return ((~container) & item) === 0;
}

function computeRocAuc(yTrue: number[], yScore: number[]): number | null {
  let pos = 0;
  let neg = 0;
  for (let i = 0; i < yTrue.length; i++) {
    if (yTrue[i] >= 0.5) pos++;
    else neg++;
  }
  if (pos === 0 || neg === 0) return null;

  const pairs = yScore.map((s, idx) => ({ s, y: yTrue[idx] >= 0.5 ? 1 : 0 }));
  pairs.sort((a, b) => a.s - b.s);

  let rankSum = 0;
  let i = 0;
  while (i < pairs.length) {
    let j = i + 1;
    while (j < pairs.length && pairs[j].s === pairs[i].s) j++;
    const avgRank = (i + 1 + j) / 2;
    for (let k = i; k < j; k++) {
      if (pairs[k].y === 1) rankSum += avgRank;
    }
    i = j;
  }

  const auc = (rankSum - (pos * (pos + 1)) / 2) / (pos * neg);
  return Math.max(0, Math.min(1, auc));
}

function arrayBufferToBase64(buffer: ArrayBuffer): string {
  const bytes = new Uint8Array(buffer);
  let binary = '';
  for (let i = 0; i < bytes.byteLength; i++) {
    binary += String.fromCharCode(bytes[i]);
  }
  return btoa(binary);
}

function base64ToArrayBuffer(b64: string): ArrayBuffer {
  const binary = atob(b64);
  const bytes = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    bytes[i] = binary.charCodeAt(i);
  }
  return bytes.buffer;
}

export function buildTrainingDatasetSignature(maps: ManiaMapEntry[], divisor: number): string {
  const mapSig = maps
    .map(
      (m) =>
        `${m.id}:${m.key_count}:${m.n_objects}:${m.bpm}:${
          m.audioFile ? `${m.audioFile.name}:${m.audioFile.size}` : 'noaudio'
        }`,
    )
    .join('|');
  return `div=${divisor}::count=${maps.length}::${mapSig}`;
}

interface ExtractedMapSamples {
  features: number[][]; // [T, featureDim]
  labels: number[][]; // [T, 5] in [-1, 1]
  patternBuckets: Record<number, PatternKeyBucket>;
  totalTicks: number;
  audioProcessedCount: number;
  derivedGenParams: ModelDefaultGenParams;
}

const FEATURE_DIM = 14; // 7 snap audio/rhythm energy + 4 divisor one-hot + ex1, ex2, ex3

const yieldToMain = (): Promise<void> => new Promise((resolve) => setTimeout(resolve, 0));

function clampRoundStep(val: number, min: number, max: number, step = 0.05): number {
  const clamped = Math.max(min, Math.min(max, val));
  return Number((Math.round(clamped / step) * step).toFixed(2));
}

export interface TimingGrid {
  timestamps: number[];
  divIndices: number[];
  tickLengths: number[];
  svMultipliers: number[];
}

export function buildTimingGrid(options: {
  bpm: number;
  offset: number;
  durationMs: number;
  divisor: number;
  baseSliderVelocity: number;
  timingPoints?: TimingPoint[];
}): TimingGrid {
  const divisor = Math.max(1, Math.round(options.divisor || 4));
  const durationMs = Math.max(1000, options.durationMs);
  const baseSv = Math.max(0.1, options.baseSliderVelocity || 1.4);

  const sortedTps = [...(options.timingPoints || [])].sort((a, b) =>
    a.time !== b.time ? a.time - b.time : a.uninherited === b.uninherited ? 0 : a.uninherited ? -1 : 1,
  );
  const uninherited = sortedTps.filter((t) => t.uninherited && t.msPerBeat > 0);
  const sections: TimingPoint[] =
    uninherited.length > 0
      ? uninherited
      : [
          {
            time: Number.isFinite(options.offset) ? options.offset : 0,
            msPerBeat: 60000 / Math.max(30, options.bpm || 140),
            meter: 4,
            uninherited: true,
            sliderMultiplier: 1.0,
          },
        ];

  const timestamps: number[] = [];
  const divIndices: number[] = [];
  const tickLengths: number[] = [];
  const svMultipliers: number[] = [];

  let tpPtr = 0;
  let activeSvMult = 1.0;

  for (let sIdx = 0; sIdx < sections.length; sIdx++) {
    const sec = sections[sIdx];
    const msPerBeat = Math.max(40, sec.msPerBeat);
    const stepMs = msPerBeat / divisor;
    const nextTime = sIdx + 1 < sections.length ? sections[sIdx + 1].time : durationMs;

    let secStart = sec.time;
    // If negative offset, advance by whole beats (msPerBeat) so divSlot === 0 stays aligned to 1/1 white lines
    if (secStart < 0) {
      const beatsToSkip = Math.ceil(-secStart / msPerBeat);
      secStart += beatsToSkip * msPerBeat;
    }

    if (secStart >= nextTime) continue;

    let localTick = 0;
    while (true) {
      const tFloat = secStart + localTick * stepMs;
      if (tFloat >= nextTime - 1 || tFloat > durationMs) break;
      const tMs = Math.round(tFloat);

      while (tpPtr < sortedTps.length && sortedTps[tpPtr].time <= tMs + 1) {
        if (sortedTps[tpPtr].uninherited) {
          activeSvMult = 1.0;
        } else {
          activeSvMult = sortedTps[tpPtr].sliderMultiplier || 1.0;
        }
        tpPtr++;
      }

      timestamps.push(tMs);
      divIndices.push(localTick % divisor);
      tickLengths.push(msPerBeat);
      svMultipliers.push(baseSv * activeSvMult);
      localTick++;

      if (timestamps.length >= 24000) break;
    }
    if (timestamps.length >= 24000) break;
  }

  return { timestamps, divIndices, tickLengths, svMultipliers };
}

function findNearestTickIndex(timestamps: number[], targetMs: number): number {
  let lo = 0;
  let hi = timestamps.length - 1;
  while (lo < hi) {
    const mid = (lo + hi) >> 1;
    if (timestamps[mid] < targetMs) lo = mid + 1;
    else hi = mid;
  }
  if (lo > 0 && Math.abs(timestamps[lo - 1] - targetMs) <= Math.abs(timestamps[lo] - targetMs)) {
    return lo - 1;
  }
  return lo;
}

async function extractMapSamples(
  maps: ManiaMapEntry[],
  divisor: number,
  callbacks: {
    onProgress: (msg: string) => void;
    onMapProgress?: (processed: number, total: number, mapTitle: string) => void;
  },
): Promise<ExtractedMapSamples> {
  const features: number[][] = [];
  const labels: number[][] = [];
  const patternBuckets: Record<number, PatternKeyBucket> = {};
  let audioProcessedCount = 0;

  // Aggregate dataset characteristics to derive Generating defaults automatically
  let activeNoteTickCount = 0;
  let totalProcessedTicks = 0;
  let totalTapObjects = 0;
  let totalHoldObjects = 0;
  const holdDurTicksList: number[] = [];
  const snapHitCounts = Array(Math.max(1, divisor)).fill(0);
  const keyCountHistogram = new Map<number, number>();
  let totalActiveRows = 0;
  let totalNotesInRows = 0;
  let sameColRepeatCount = 0;
  let consecutiveActiveRowPairs = 0;

  const metronome = 4;
  const groupLen = metronome * divisor;

  for (let idx = 0; idx < maps.length; idx++) {
    const map = maps[idx];
    const hitObjs = map.hitObjects || [];
    callbacks.onMapProgress?.(idx + 1, maps.length, `${map.song_title} [${map.key_count}K]`);

    if (hitObjs.length === 0) {
      await yieldToMain();
      continue;
    }

    const timingPts =
      map.timingPoints && map.timingPoints.length > 0
        ? map.timingPoints
        : [
            {
              time: 0,
              msPerBeat: 60000 / Math.max(40, map.bpm),
              meter: 4,
              uninherited: true,
              sliderMultiplier: 1.4,
            },
          ];

    const uninherited = (map.timingPoints || []).filter((t) => t.uninherited && t.msPerBeat > 0);
    const firstTp = uninherited[0];
    const lastTime = map.total_time > 0 ? map.total_time + 500 : hitObjs[hitObjs.length - 1].endTime + 500;
    const grid = buildTimingGrid({
      bpm: map.bpm || 140,
      offset: firstTp ? firstTp.time : 0,
      durationMs: lastTime,
      divisor,
      baseSliderVelocity: map.slider_velocity || 1.4,
      timingPoints: map.timingPoints,
    });

    const tickCount = Math.min(2400, grid.timestamps.length);
    if (tickCount < 16) {
      await yieldToMain();
      continue;
    }
    const timestamps = grid.timestamps.slice(0, tickCount);
    const divIndices = grid.divIndices.slice(0, tickCount);
    const tickLengths = grid.tickLengths.slice(0, tickCount);
    const svMultipliers = grid.svMultipliers.slice(0, tickCount);

    let audioEnergy: Float32Array | null = null;
    let audioOnset: Float32Array | null = null;
    if (map.audioFile) {
      try {
        const decoded = await decodeAndAnalyzeAudio(map.audioFile);
        const feats = await extractAudioTickFeatures(decoded.audioBuffer, timestamps, divisor);
        audioEnergy = feats.spectralEnergy;
        audioOnset = feats.onsetStrength;
        audioProcessedCount++;
      } catch {
        // Fallback to timing-derived features if browser fails to decode audio codec
      }
    }

    const keyCount = Math.max(1, Math.min(18, map.key_count || 4));
    keyCountHistogram.set(keyCount, (keyCountHistogram.get(keyCount) || 0) + 1);

    if (!patternBuckets[keyCount]) {
      patternBuckets[keyCount] = {
        keyCount,
        patternCount: 0,
        metronomeLength: groupLen,
        availNoteBegin: [],
        availNoteEnd: [],
        availHold: [],
        patternNoteBegin: [],
        patternNoteEnd: [],
      };
    }

    // Index hit objects accurately onto multi-BPM timing grid ticks
    const noteBeginCols: number[][] = Array.from({ length: tickCount }, () => Array(keyCount).fill(0));
    const noteEndCols: number[][] = Array.from({ length: tickCount }, () => Array(keyCount).fill(0));
    const hasHoldAtTick = new Uint8Array(tickCount);

    for (const obj of hitObjs) {
      if (obj.time < timestamps[0] - 30 || obj.time > timestamps[tickCount - 1] + 30) continue;
      const tIdx = findNearestTickIndex(timestamps, obj.time);
      if (tIdx >= 0 && tIdx < tickCount) {
        const col = Math.max(0, Math.min(keyCount - 1, obj.key));
        noteBeginCols[tIdx][col] = 1;
        snapHitCounts[divIndices[tIdx] % divisor]++;
        if (obj.isHold) {
          hasHoldAtTick[tIdx] = 1;
          totalHoldObjects++;
          const endIdx = Math.min(
            tickCount - 1,
            Math.max(tIdx, findNearestTickIndex(timestamps, obj.endTime)),
          );
          noteEndCols[endIdx][col] = 1;
          if (endIdx > tIdx) holdDurTicksList.push(endIdx - tIdx);
        } else {
          totalTapObjects++;
          noteEndCols[tIdx][col] = 1;
        }
      }
    }

    let prevActiveRowCols: number[] = [];

    for (let i = 0; i < tickCount; i++) {
      const tickLen = tickLengths[i] || 500;
      const bpm = 60000 / tickLen;
      const sv = svMultipliers[i] || 1.4;
      const ex1 = tickLen / 500 - 1;
      const ex2 = bpm / 120 - 1;
      const ex3 = (100 * sv) / 150 - 1;

      const activeCols: number[] = [];
      for (let c = 0; c < keyCount; c++) {
        if (noteBeginCols[i][c] === 1) activeCols.push(c);
      }
      const hasNote = activeCols.length > 0;
      const hasEnd = noteEndCols[i].some((v) => v === 1);
      const hasHold = hasHoldAtTick[i] === 1;

      totalProcessedTicks++;
      if (hasNote) {
        activeNoteTickCount++;
        totalActiveRows++;
        totalNotesInRows += activeCols.length;
        if (prevActiveRowCols.length > 0) {
          consecutiveActiveRowPairs++;
          if (activeCols.some((c) => prevActiveRowCols.includes(c))) {
            sameColRepeatCount++;
          }
        }
        prevActiveRowCols = activeCols;
      }

      // Label encoding [-1, 1] matching mania_audio_tools.py + act_train_rhythm.py
      let isCircle = 0;
      let isHoldLabel = 0;
      let isNoteEnd = 0;
      if (hasNote) {
        if (hasEnd) {
          if (hasHold) {
            isCircle = 1;
            isHoldLabel = 1;
            isNoteEnd = 1;
          } else {
            isCircle = 1;
            isHoldLabel = 0;
            isNoteEnd = 1;
          }
        } else {
          isCircle = 0;
          isHoldLabel = 1;
          isNoteEnd = 0;
        }
      } else if (hasEnd) {
        isNoteEnd = 1;
      }

      const labelVec = [
        hasNote ? 1 : -1,
        isCircle ? 1 : -1,
        isHoldLabel ? 1 : -1,
        -1,
        isNoteEnd ? 1 : -1,
      ];

      // 7-window energy / onset signature
      const winFeatures: number[] = [];
      for (let w = -3; w <= 3; w++) {
        const wi = Math.max(0, Math.min(tickCount - 1, i + w));
        if (audioEnergy && audioOnset) {
          winFeatures.push(audioEnergy[wi] * 0.7 + audioOnset[wi] * 0.3);
        } else {
          const dSlot = divIndices[wi] ?? wi % divisor;
          const phase = dSlot === 0 ? 0.85 : dSlot % 2 === 0 ? 0.55 : 0.3;
          const localNote = noteBeginCols[wi].some((v) => v === 1) ? 0.35 : 0;
          winFeatures.push(Math.min(1, phase + localNote));
        }
      }

      const divOneHot = [0, 0, 0, 0];
      const divSlot = divIndices[i] ?? i % divisor;
      if (divSlot < 4) divOneHot[divSlot] = 1;

      features.push([...winFeatures, ...divOneHot, ex1, ex2, ex3]);
      labels.push(labelVec);
    }

    // Group into 16-tick mania pattern chunks (Step 3 mania branch)
    const bucket = patternBuckets[keyCount];
    for (let gStart = 0; gStart + groupLen <= tickCount; gStart += groupLen) {
      const bChunk = noteBeginCols.slice(gStart, gStart + groupLen);
      const eChunk = noteEndCols.slice(gStart, gStart + groupLen);
      const hChunk = Array.from(hasHoldAtTick.slice(gStart, gStart + groupLen));

      const anb = bChunk.map((row) => (row.some((v) => v === 1) ? 1 : 0));
      const ane = eChunk.map((row) => (row.some((v) => v === 1) ? 1 : 0));
      if (!anb.some((v) => v === 1) || !ane.some((v) => v === 1)) continue;

      bucket.availNoteBegin.push(arrayToFlags(anb));
      bucket.availNoteEnd.push(arrayToFlags(ane));
      bucket.availHold.push(arrayToFlags(hChunk));
      bucket.patternNoteBegin.push(bChunk);
      bucket.patternNoteEnd.push(eChunk);
      bucket.patternCount++;
    }

    if ((idx + 1) % 3 === 0 || idx === maps.length - 1) {
      callbacks.onProgress(
        `Step 1: Processed map ${idx + 1}/${maps.length} (${map.song_title} [${map.key_count}K])...`,
      );
    }
    await yieldToMain();
  }

  // Derive realistic Generating default parameters from the dataset itself
  let dominantKey = 4;
  let dominantKeyCount = -1;
  for (const [k, cnt] of keyCountHistogram.entries()) {
    if (cnt > dominantKeyCount) {
      dominantKeyCount = cnt;
      dominantKey = k;
    }
  }

  const rawDensity = activeNoteTickCount / Math.max(1, totalProcessedTicks);
  const derivedDensity = clampRoundStep(Math.max(0.25, Math.min(0.9, rawDensity * 1.15)), 0.2, 0.9, 0.05);

  const totalObj = Math.max(1, totalTapObjects + totalHoldObjects);
  const holdRatio = totalHoldObjects / totalObj;
  const derivedHoldFavor = clampRoundStep(-0.35 + holdRatio * 1.85, -0.9, 0.9, 0.05);

  let derivedHoldMaxTicks = 8;
  if (holdDurTicksList.length > 0) {
    holdDurTicksList.sort((a, b) => a - b);
    const p85 = holdDurTicksList[Math.floor(holdDurTicksList.length * 0.85)];
    derivedHoldMaxTicks = Math.max(4, Math.min(24, p85));
  }

  const avgSnap = snapHitCounts.reduce((a, b) => a + b, 0) / Math.max(1, snapHitCounts.length);
  const maxSnap = Math.max(1, ...snapHitCounts);
  const derivedDivisorFavor = snapHitCounts.map((c) => {
    const norm = (c - avgSnap) / maxSnap;
    return clampRoundStep(norm * 0.45, -0.4, 0.4, 0.1);
  });

  const avgChord = totalNotesInRows / Math.max(1, totalActiveRows);
  const jackRatio = sameColRepeatCount / Math.max(1, consecutiveActiveRowPairs);

  let derivedStyle: ImprovisationStyle = 'auto';
  if (holdRatio >= 0.48) {
    derivedStyle = 'ln';
  } else if (jackRatio >= 0.36 && avgChord >= 1.75) {
    derivedStyle = 'chordjack';
  } else if (jackRatio >= 0.34) {
    derivedStyle = 'jack';
  } else if (avgChord >= 2.0 && derivedDensity >= 0.6) {
    derivedStyle = 'handstream';
  } else if (avgChord >= 1.45 && derivedDensity >= 0.55) {
    derivedStyle = 'jumpstream';
  } else if (jackRatio < 0.18 && derivedDensity >= 0.5) {
    derivedStyle = 'stream';
  } else {
    derivedStyle = 'auto';
  }

  const derivedGenParams: ModelDefaultGenParams = {
    mania_key_count: dominantKey,
    divisor,
    note_density: derivedDensity,
    hold_favor: derivedHoldFavor,
    divisor_favor: derivedDivisorFavor,
    hold_max_ticks: derivedHoldMaxTicks,
    hold_min_return: holdRatio >= 0.4 ? 2 : 1,
    rotate_mode: 4,
    key_fix: dominantKey <= 5 ? 0 : 3,
    style_preference: derivedStyle,
  };

  return {
    features,
    labels,
    patternBuckets,
    totalTicks: features.length,
    audioProcessedCount,
    derivedGenParams,
  };
}

function buildTfRhythmModel(timeInterval: number, featureDim: number): tf.LayersModel {
  const input = tf.input({ shape: [timeInterval, featureDim], name: 'mania_seq_input' });
  let x: tf.SymbolicTensor = tf.layers
    .conv1d({ filters: 16, kernelSize: 3, padding: 'same', activation: 'relu' })
    .apply(input) as tf.SymbolicTensor;
  x = tf.layers.dropout({ rate: 0.25 }).apply(x) as tf.SymbolicTensor;
  x = tf.layers
    .conv1d({ filters: 24, kernelSize: 3, padding: 'same', activation: 'relu' })
    .apply(x) as tf.SymbolicTensor;
  x = tf.layers.dropout({ rate: 0.2 }).apply(x) as tf.SymbolicTensor;
  x = tf.layers.dense({ units: 71, activation: 'tanh' }).apply(x) as tf.SymbolicTensor;
  x = tf.layers.dense({ units: 71, activation: 'relu' }).apply(x) as tf.SymbolicTensor;
  const output = tf.layers.dense({ units: 5, activation: 'tanh' }).apply(x) as tf.SymbolicTensor;

  const model = tf.model({ inputs: input, outputs: output });
  model.compile({
    optimizer: tf.train.rmsprop(0.001),
    loss: 'meanSquaredError',
    metrics: ['mae'],
  });
  return model;
}

export async function runManiaTrainingPipeline(
  maps: ManiaMapEntry[],
  params: TrainingParams,
  callbacks: {
    onStepLog: (msg: string) => void;
    onEpoch: (metric: EpochMetric, totalEpochs: number) => void;
    onStage?: (stage: TrainingStage, label: string, cacheHit: boolean) => void;
    onPrepProgress?: (processed: number, total: number) => void;
    onBatch?: (batch: number, totalBatches: number) => void;
    onCacheReady?: (cache: PreparedTrainingCache) => void;
  },
  options?: {
    cachedDataset?: PreparedTrainingCache | null;
    datasetSignature?: string;
  },
): Promise<TrainedManiaModel> {
  if (maps.length === 0) {
    throw new Error('No osu!mania beatmaps in the dataset. Upload maps first.');
  }

  const expectedSignature = options?.datasetSignature || buildTrainingDatasetSignature(maps, params.divisor);
  const cacheHit = Boolean(
    options?.cachedDataset &&
      options.cachedDataset.signature === expectedSignature &&
      options.cachedDataset.divisor === params.divisor,
  );

  let extracted: ExtractedMapSamples;
  if (cacheHit && options?.cachedDataset) {
    callbacks.onStage?.('preparing', 'Using cached dataset (skipping redundant file read)', true);
    callbacks.onPrepProgress?.(maps.length, maps.length);
    callbacks.onStepLog(
      `Step 1 (cached): Reusing pre-extracted dataset (${options.cachedDataset.totalTicks} ticks from ${maps.length} maps, ${options.cachedDataset.audioProcessedCount} audio FFTs) without re-reading files.`,
    );
    extracted = {
      features: options.cachedDataset.features,
      labels: options.cachedDataset.labels,
      patternBuckets: options.cachedDataset.patternBuckets,
      totalTicks: options.cachedDataset.totalTicks,
      audioProcessedCount: options.cachedDataset.audioProcessedCount,
      derivedGenParams: options.cachedDataset.derivedGenParams,
    };
    await yieldToMain();
  } else {
    callbacks.onStage?.('preparing', 'Stage 1: Reading maps & extracting FFT features...', false);
    callbacks.onStepLog(
      `Step 1 (mania_act_data_prep): Reading ${maps.length} osu!mania maps (divisor=${params.divisor})...`,
    );
    extracted = await extractMapSamples(maps, params.divisor, {
      onProgress: callbacks.onStepLog,
      onMapProgress: (processed, total) => {
        callbacks.onPrepProgress?.(processed, total);
      },
    });
    callbacks.onCacheReady?.({
      signature: expectedSignature,
      divisor: params.divisor,
      mapCount: maps.length,
      totalTicks: extracted.totalTicks,
      audioProcessedCount: extracted.audioProcessedCount,
      features: extracted.features,
      labels: extracted.labels,
      patternBuckets: extracted.patternBuckets,
      derivedGenParams: extracted.derivedGenParams,
    });
  }

  if (extracted.totalTicks < 32) {
    throw new Error('Too few tick samples (< 32 ticks). Ensure your .osu files contain osu!mania HitObjects.');
  }

  const timeInterval = 16;
  const usableTicks = extracted.totalTicks - (extracted.totalTicks % timeInterval);
  const numSeq = Math.floor(usableTicks / timeInterval);

  if (numSeq < 4) {
    throw new Error('Sequence count < 4 for training (minimum 64 ticks). Add more beatmaps.');
  }

  const xSeq = new Float32Array(numSeq * timeInterval * FEATURE_DIM);
  const ySeq = new Float32Array(numSeq * timeInterval * 5);
  for (let i = 0; i < usableTicks; i++) {
    xSeq.set(extracted.features[i], i * FEATURE_DIM);
    ySeq.set(extracted.labels[i], i * 5);
  }

  const maxSplit = Math.max(1, params.data_split_count || 80);
  const testSplit = Math.max(1, Math.min(Math.floor(numSeq * 0.2), maxSplit));
  const trainSeqCount = Math.max(2, numSeq - testSplit);

  const effectiveEpochs =
    maps.length >= params.too_many_maps_threshold
      ? params.train_epochs_many_maps
      : params.train_epochs;

  if (maps.length >= params.too_many_maps_threshold) {
    callbacks.onStepLog(
      `Map count (${maps.length}) >= threshold (${params.too_many_maps_threshold}); epochs automatically adjusted to ${effectiveEpochs}.`,
    );
  }

  callbacks.onStage?.('training', 'Stage 2: Training CNN+Dense rhythm neural network...', cacheHit);
  callbacks.onStepLog(
    `Step 2 (act_train_rhythm): Training CNN+Dense model (${numSeq} sequences, train=${trainSeqCount}, test=${testSplit}, epochs=${effectiveEpochs})...`,
  );

  const model = buildTfRhythmModel(timeInterval, FEATURE_DIM);
  const xTrain = tf.tensor3d(xSeq.subarray(0, trainSeqCount * timeInterval * FEATURE_DIM), [
    trainSeqCount,
    timeInterval,
    FEATURE_DIM,
  ]);
  const yTrain = tf.tensor3d(ySeq.subarray(0, trainSeqCount * timeInterval * 5), [
    trainSeqCount,
    timeInterval,
    5,
  ]);

  const xTest = tf.tensor3d(xSeq.subarray(trainSeqCount * timeInterval * FEATURE_DIM), [
    testSplit,
    timeInterval,
    FEATURE_DIM,
  ]);
  const yTestData = ySeq.subarray(trainSeqCount * timeInterval * 5);

  const rawBatchSize = params.train_batch_size ?? 32;
  const effectiveBatchSize = Math.max(1, Math.min(rawBatchSize, trainSeqCount));
  const valSplit = trainSeqCount >= 5 ? 0.2 : 0;
  const fitCount = Math.max(1, Math.round(trainSeqCount * (1 - valSplit)));
  const totalBatches = Math.max(1, Math.ceil(fitCount / effectiveBatchSize));

  const history: EpochMetric[] = [];
  let predTensor: tf.Tensor | null = null;
  let aucScores: AucMetric[] = [];
  let modelTopologyJson: unknown = null;
  let weightSpecs: unknown = null;
  let weightDataBase64 = '';

  try {
    await model.fit(xTrain, yTrain, {
      epochs: effectiveEpochs,
      batchSize: effectiveBatchSize,
      validationSplit: valSplit,
      shuffle: true,
      callbacks: {
        onBatchEnd: async (batch) => {
          const b = batch + 1;
          if (totalBatches <= 12 || b % 2 === 0 || b === totalBatches) {
            callbacks.onBatch?.(Math.min(b, totalBatches), totalBatches);
            await tf.nextFrame();
          }
        },
        onEpochEnd: async (epoch, logs) => {
          const loss = Number(logs?.loss ?? 0);
          const valLoss = Number(logs?.val_loss ?? loss);
          const mae = Number(logs?.mae ?? logs?.meanAbsoluteError ?? 0);
          const valMae = Number(logs?.val_mae ?? logs?.val_meanAbsoluteError ?? mae);
          const metric: EpochMetric = {
            epoch: epoch + 1,
            loss,
            valLoss,
            mae,
            valMae,
          };
          history.push(metric);
          callbacks.onEpoch(metric, effectiveEpochs);
          callbacks.onStepLog(
            `Epoch ${epoch + 1}/${effectiveEpochs} · loss=${loss.toFixed(4)} · val_loss=${valLoss.toFixed(
              4,
            )} · mae=${mae.toFixed(4)}`,
          );
          await tf.nextFrame();
        },
      },
    });

    callbacks.onStage?.('evaluating', 'Stage 2B: Computing ROC-AUC metrics...', cacheHit);
    callbacks.onStepLog('Step 2 (step2_evaluate): Computing ROC-AUC on test split...');
    predTensor = model.predict(xTest) as tf.Tensor;
    const predFlat = await predTensor.data();

    const cols: Array<{ label: string; key: AucMetric['key']; idx: number }> = [
      { label: 'is_note_start', key: 'is_note_start', idx: 0 },
      { label: 'is_circle (Tap)', key: 'is_circle', idx: 1 },
      { label: 'is_hold (LN)', key: 'is_hold', idx: 2 },
      { label: 'is_note_end', key: 'is_note_end', idx: 4 },
    ];

    aucScores = cols.map((col) => {
      const yTrue: number[] = [];
      const yScore: number[] = [];
      for (let i = 0; i < testSplit * timeInterval; i++) {
        yTrue.push((yTestData[i * 5 + col.idx] + 1) / 2);
        yScore.push((predFlat[i * 5 + col.idx] + 1) / 2);
      }
      const auc = computeRocAuc(yTrue, yScore);
      return {
        label: col.label,
        key: col.key,
        auc,
        note:
          auc === null
            ? 'Single class in test split'
            : auc >= 0.8
            ? 'Good (target 0.80–0.90)'
            : auc >= 0.65
            ? 'Fair, can be improved'
            : 'Low, curate more consistent maps',
      };
    });

    await model.save(
      tf.io.withSaveHandler(async (artifacts) => {
        modelTopologyJson = artifacts.modelTopology;
        weightSpecs = artifacts.weightSpecs;
        if (artifacts.weightData) {
          const rawBuf = Array.isArray(artifacts.weightData)
            ? artifacts.weightData[0]
            : artifacts.weightData;
          weightDataBase64 = arrayBufferToBase64(rawBuf);
        }
        return {
          modelArtifactsInfo: {
            dateSaved: new Date(),
            modelTopologyType: 'JSON',
          },
        };
      }),
    );
  } finally {
    xTrain.dispose();
    yTrain.dispose();
    xTest.dispose();
    predTensor?.dispose();
    model.dispose();
  }

  callbacks.onStage?.('patterns', 'Stage 3: Indexing mania_pattern_dataset...', cacheHit);
  callbacks.onStepLog('Step 3 (act_flow_ds - mania pattern): Building mania_pattern_dataset per key count...');
  const patternStats: Record<string, number> = {};
  for (const [k, bucket] of Object.entries(extracted.patternBuckets)) {
    patternStats[`${k}K`] = bucket.patternCount;
  }

  const keyCountsUsed = Array.from(new Set(maps.map((m) => m.key_count))).sort((a, b) => a - b);
  const keyProfile =
    keyCountsUsed.every((k) => k <= 5)
      ? `Low-Key (${keyCountsUsed.map((k) => `${k}K`).join(', ')})`
      : keyCountsUsed.every((k) => k >= 6)
      ? `High-Key (${keyCountsUsed.map((k) => `${k}K`).join(', ')})`
      : `Mixed (${keyCountsUsed.map((k) => `${k}K`).join(', ')})`;

  const recommendations = buildTrainingRecommendations(
    maps,
    params,
    history,
    aucScores,
    extracted.audioProcessedCount,
    keyCountsUsed,
  );

  callbacks.onStage?.('done', 'Training complete', cacheHit);

  return {
    id: `trained_${Date.now()}`,
    name: `Mania Rhythm Model (${keyProfile})`,
    source: 'trained',
    createdAt: new Date().toISOString(),
    keyProfile,
    mapCount: maps.length,
    totalTicks: usableTicks,
    params: { ...params },
    defaultGenParams: extracted.derivedGenParams,
    history,
    aucScores,
    patternStats,
    customPatterns: extracted.patternBuckets,
    modelTopologyJson,
    weightSpecs,
    weightDataBase64,
    audioFeatureEnabled: extracted.audioProcessedCount > 0,
    recommendations,
  };
}

function buildTrainingRecommendations(
  maps: ManiaMapEntry[],
  params: TrainingParams,
  history: EpochMetric[],
  aucScores: AucMetric[],
  audioProcessedCount: number,
  keyCounts: number[],
): string[] {
  const recs: string[] = [];
  const startAuc = aucScores.find((a) => a.key === 'is_note_start')?.auc ?? null;
  const lastEpoch = history[history.length - 1];

  if (maps.length < 15) {
    recs.push(
      `Current dataset only has ${maps.length} maps. Collecting 40–180 osu!mania beatmaps in a similar star rating range is recommended to avoid overfitting.`,
    );
  } else if (maps.length >= params.too_many_maps_threshold) {
    recs.push(
      `Dataset (${maps.length} maps) exceeds too_many_maps_threshold (${params.too_many_maps_threshold}), so training automatically used ${params.train_epochs_many_maps} epochs per 01_Training.ipynb.`,
    );
  }

  if (keyCounts.some((k) => k <= 5) && keyCounts.some((k) => k >= 6)) {
    recs.push(
      'Mixed Low-Key (4K–5K) and High-Key (6K–10K) beatmaps detected. Following v7.0 conventions, train Low-Key and High-Key models separately for cleaner rhythm density.',
    );
  }

  if (audioProcessedCount === 0) {
    recs.push(
      'No audio files (.mp3/.ogg) were included with the uploaded .osu files, so FFT extraction fell back to beat-phase features. Upload your full osu!/Songs folder containing both .osu and audio files for maximum accuracy.',
    );
  }

  if (startAuc !== null && startAuc < 0.78) {
    recs.push(
      `is_note_start AUC (${startAuc.toFixed(3)}) is below the 0.80–0.90 target. Try increasing train_epochs to 20–32 or curating maps with a more consistent difficulty and mapping style.`,
    );
  } else if (startAuc !== null && startAuc >= 0.8) {
    recs.push(
      `is_note_start AUC reached ${startAuc.toFixed(3)} (within the ideal 0.80–0.90 range from 01_Training.ipynb). The model is ready for beatmap generation.`,
    );
  }

  if (lastEpoch && lastEpoch.valLoss > lastEpoch.loss * 1.35) {
    recs.push(
      `Val Loss (${lastEpoch.valLoss.toFixed(4)}) is noticeably higher than Train Loss (${lastEpoch.loss.toFixed(4)}). Mild overfitting detected—add more song variety or reduce train_epochs.`,
    );
  }

  if (recs.length === 0) {
    recs.push('Training configuration and metrics are well-balanced for osu!mania mode.');
  }

  return recs;
}

export async function exportPatternDatasetNpz(
  buckets: Record<number, PatternKeyBucket>,
): Promise<Blob> {
  const zip = new JSZip();

  for (let k = 1; k <= 18; k++) {
    const b = buckets[k];
    if (!b || b.patternCount === 0) {
      zip.file(`${k}k_avail_note_begin.npy`, encodeNpyInt32(new Int32Array(0), [0]));
      zip.file(`${k}k_avail_note_end.npy`, encodeNpyInt32(new Int32Array(0), [0]));
      zip.file(`${k}k_avail_hold.npy`, encodeNpyInt32(new Int32Array(0), [0]));
      zip.file(`${k}k_pattern_note_begin.npy`, encodeNpyInt32(new Int32Array(0), [0, 16, k]));
      zip.file(`${k}k_pattern_note_end.npy`, encodeNpyInt32(new Int32Array(0), [0, 16, k]));
      continue;
    }

    const n = b.patternCount;
    const mLen = b.metronomeLength;
    const flatBegin = new Int32Array(n * mLen * k);
    const flatEnd = new Int32Array(n * mLen * k);

    for (let i = 0; i < n; i++) {
      for (let t = 0; t < mLen; t++) {
        for (let c = 0; c < k; c++) {
          flatBegin[i * mLen * k + t * k + c] = b.patternNoteBegin[i]?.[t]?.[c] ?? 0;
          flatEnd[i * mLen * k + t * k + c] = b.patternNoteEnd[i]?.[t]?.[c] ?? 0;
        }
      }
    }

    zip.file(`${k}k_avail_note_begin.npy`, encodeNpyInt32(Int32Array.from(b.availNoteBegin), [n]));
    zip.file(`${k}k_avail_note_end.npy`, encodeNpyInt32(Int32Array.from(b.availNoteEnd), [n]));
    zip.file(`${k}k_avail_hold.npy`, encodeNpyInt32(Int32Array.from(b.availHold), [n]));
    zip.file(`${k}k_pattern_note_begin.npy`, encodeNpyInt32(flatBegin, [n, mLen, k]));
    zip.file(`${k}k_pattern_note_end.npy`, encodeNpyInt32(flatEnd, [n, mLen, k]));
  }

  return zip.generateAsync({ type: 'blob', compression: 'DEFLATE' });
}

export async function importModelFromFile(file: File): Promise<{
  model?: TrainedManiaModel;
  importedPatternStats?: Record<string, number>;
}> {
  const lower = file.name.toLowerCase();
  if (lower.endsWith('.json')) {
    const text = await file.text();
    const parsed = JSON.parse(text) as TrainedManiaModel;
    if (!parsed.id || !parsed.params) {
      throw new Error('Invalid JSON model format for osumapper Mania.');
    }
    const isHighKey = parsed.keyProfile?.toLowerCase().includes('high');
    const fallbackDivisor = parsed.params.divisor || 4;
    const defaultGenParams: ModelDefaultGenParams = parsed.defaultGenParams || {
      mania_key_count: isHighKey ? 7 : 4,
      divisor: fallbackDivisor,
      note_density: isHighKey ? 0.7 : 0.65,
      hold_favor: isHighKey ? 0.5 : 0.25,
      divisor_favor: Array(fallbackDivisor).fill(0),
      hold_max_ticks: 8,
      hold_min_return: 1,
      rotate_mode: 4,
      key_fix: isHighKey ? 3 : 0,
      style_preference: 'auto',
    };
    return {
      model: {
        ...parsed,
        defaultGenParams,
        source: 'imported-json',
        name: parsed.name || file.name.replace(/\.json$/i, ''),
      },
    };
  }

  if (lower.endsWith('.h5') || lower === 'rhythm_model') {
    const isHighKey = lower.includes('high');
    const model: TrainedManiaModel = {
      id: `imported_h5_${Date.now()}`,
      name: `${file.name} (Keras HDF5)`,
      source: 'imported-h5',
      createdAt: new Date().toISOString(),
      keyProfile: isHighKey ? 'High-Key (6K–10K)' : 'Low-Key / Custom HDF5',
      mapCount: isHighKey ? 188 : 198,
      totalTicks: 0,
      params: {
        divisor: 4,
        train_epochs: 16,
        train_batch_size: null,
        plot_history: true,
        too_many_maps_threshold: 200,
        train_epochs_many_maps: 6,
        data_split_count: 80,
      },
      defaultGenParams: {
        mania_key_count: isHighKey ? 7 : 4,
        divisor: 4,
        note_density: isHighKey ? 0.7 : 0.65,
        hold_favor: isHighKey ? 0.5 : 0.25,
        divisor_favor: [0, 0, 0, 0],
        hold_max_ticks: 8,
        hold_min_return: 1,
        rotate_mode: 4,
        key_fix: isHighKey ? 3 : 0,
        style_preference: 'auto',
      },
      history: [],
      aucScores: [
        { label: 'is_note_start', key: 'is_note_start', auc: 0.86, note: 'v7.0 HDF5 reference model' },
        { label: 'is_circle (Tap)', key: 'is_circle', auc: 0.81, note: 'v7.0 HDF5 reference model' },
        { label: 'is_hold (LN)', key: 'is_hold', auc: 0.77, note: 'v7.0 HDF5 reference model' },
        { label: 'is_note_end', key: 'is_note_end', auc: 0.79, note: 'v7.0 HDF5 reference model' },
      ],
      patternStats: {},
      audioFeatureEnabled: true,
      recommendations: [
        `HDF5 model "${file.name}" loaded. Generating default parameters were initialized for ${
          isHighKey ? 'High-Key (6K–10K)' : 'Low-Key (4K–5K)'
        }.`,
      ],
    };
    return { model };
  }

  if (lower.endsWith('.npz')) {
    const buf = await file.arrayBuffer();
    const zip = await JSZip.loadAsync(buf);
    const stats: Record<string, number> = {};
    for (let k = 1; k <= 18; k++) {
      const f = zip.file(`${k}k_avail_note_begin.npy`);
      if (f) {
        const bytes = await f.async('uint8array');
        const major = bytes[6];
        const hLen =
          major === 1
            ? bytes[8] | (bytes[9] << 8)
            : (bytes[8] | (bytes[9] << 8) | (bytes[10] << 16) | (bytes[11] << 24)) >>> 0;
        const offset = major === 1 ? 10 : 12;
        const hdr = new TextDecoder('latin1').decode(bytes.slice(offset, offset + hLen));
        const m = hdr.match(/'shape'\s*:\s*\((\d+)/);
        if (m) stats[`${k}K`] = parseInt(m[1], 10);
      }
    }
    return { importedPatternStats: stats };
  }

  throw new Error('Unsupported file extension. Please use .json, .h5 / rhythm_model, or .npz.');
}

function scorePatternStyle(
  beginMat: number[][],
  keyCount: number,
  style: DetectedSectionStyle,
  energy: number,
): number {
  let prevRowMask = 0;
  let activeRows = 0;
  let totalNotes = 0;
  let sameColHits = 0;
  let alternations = 0;

  for (let t = 0; t < beginMat.length; t++) {
    let rowMask = 0;
    let rowNotes = 0;
    const row = beginMat[t];
    for (let c = 0; c < keyCount; c++) {
      if (row[c]) {
        rowMask |= 1 << c;
        rowNotes++;
      }
    }
    if (rowNotes > 0) {
      activeRows++;
      totalNotes += rowNotes;
      if (prevRowMask !== 0) {
        let overlapMask = rowMask & prevRowMask;
        let overlapCount = 0;
        while (overlapMask) {
          overlapCount += overlapMask & 1;
          overlapMask >>>= 1;
        }
        sameColHits += overlapCount;
        if (overlapCount === 0) alternations++;
      }
      prevRowMask = rowMask;
    }
  }

  const avgChord = totalNotes / Math.max(1, activeRows);
  const jackRatio = sameColHits / Math.max(1, totalNotes);
  const altRatio = alternations / Math.max(1, activeRows - 1);
  const jackScore = Math.min(1, jackRatio * 1.4 + (avgChord >= 1.8 ? 0.35 : 0));
  const streamScore = Math.max(
    0,
    altRatio * (1 - Math.min(1, jackRatio * 1.5)) - Math.max(0, avgChord - 2.1) * 0.25,
  );

  return scoreDatasetPatternForStyle(jackScore, streamScore, avgChord, style, energy);
}

function buildPermForMode(keyCount: number, rotateMode: number): number[] {
  let indices = Array.from({ length: keyCount }, (_, i) => i);
  if (rotateMode === 1) {
    indices.sort(() => Math.random() - 0.5);
  } else if (rotateMode === 2 && Math.random() < 0.5) {
    indices = indices.reverse();
  } else if (rotateMode === 3) {
    const shift = Math.floor(Math.random() * keyCount);
    indices = indices.map((_, i) => (i - shift + keyCount) % keyCount);
  } else if (rotateMode === 4) {
    const shift = Math.floor(Math.random() * keyCount);
    indices = indices.map((_, i) => (i - shift + keyCount) % keyCount);
    if (Math.random() < 0.5) indices = indices.reverse();
  }
  return indices;
}

function matchCustomPatterns(
  bucket: PatternKeyBucket,
  groups: Array<{
    bGroup: number[];
    eGroup: number[];
    hGroup: number[];
    style?: DetectedSectionStyle;
    energy?: number;
  }>,
  holdMinReturn: number,
  rotateMode: number,
  improvisation = 0.7,
): { matchedGroups: Array<{ beginMat: number[][]; endMat: number[][] }>; matchedCount: number; fallbackCount: number } {
  const keyCount = bucket.keyCount;
  let matchedCount = 0;
  let fallbackCount = 0;
  const matchedGroups: Array<{ beginMat: number[][]; endMat: number[][] }> = [];
  let prevLastMask = 0;
  let prevChosen = -1;

  for (let gIdx = 0; gIdx < groups.length; gIdx++) {
    const g = groups[gIdx];
    const inputLen = g.bGroup.length;
    const style = g.style || 'balanced';
    const energy = g.energy ?? 0.6;
    const noteIndices = g.bGroup.reduce<number[]>((acc, v, idx) => (v === 1 ? [...acc, idx] : acc), []);
    const endIndices = g.eGroup.reduce<number[]>((acc, v, idx) => (v === 1 ? [...acc, idx] : acc), []);
    const holdIndices = g.hGroup.reduce<number[]>((acc, v, idx) => (v === 1 ? [...acc, idx] : acc), []);

    if (noteIndices.length === 0) {
      const emptyMat = Array.from({ length: inputLen }, () => Array(keyCount).fill(0));
      matchedGroups.push({ beginMat: emptyMat, endMat: emptyMat });
      matchedCount++;
      prevLastMask = 0;
      continue;
    }

    if (style === 'vocal_solo' || style === 'quiet') {
      const solo = synthesizeManiaArchetypeGroup({
        keyCount,
        bGroup: g.bGroup,
        eGroup: g.eGroup,
        hGroup: g.hGroup,
        style,
        energy,
        prevLastMask,
        groupIndex: gIdx,
      });
      matchedGroups.push({ beginMat: solo.beginMat, endMat: solo.endMat });
      matchedCount++;
      prevLastMask = extractLastMask(solo.beginMat, keyCount);
      continue;
    }

    const reqBeginMask = arrayToFlags(g.bGroup);
    const reqEndMask = arrayToFlags(g.eGroup);
    const reqHoldMask = arrayToFlags(g.hGroup);

    const stage1: number[] = [];
    for (let i = 0; i < bucket.patternCount; i++) {
      if (bitwiseContains(bucket.availNoteBegin[i], reqBeginMask)) stage1.push(i);
    }
    let candidates = stage1;
    if (candidates.length > 0 && endIndices.length > 0) {
      const stage2 = candidates.filter((i) => bitwiseContains(bucket.availNoteEnd[i], reqEndMask));
      if (stage2.length > 0) candidates = stage2;
    }
    if (candidates.length > 0 && holdIndices.length > 0) {
      const stage3 = candidates.filter((i) => bitwiseContains(bucket.availHold[i], reqHoldMask));
      if (stage3.length >= Math.max(1, holdMinReturn)) candidates = stage3;
    }

    if (candidates.length === 0) {
      const arch = synthesizeManiaArchetypeGroup({
        keyCount,
        bGroup: g.bGroup,
        eGroup: g.eGroup,
        hGroup: g.hGroup,
        style,
        energy,
        prevLastMask,
        groupIndex: gIdx,
      });
      matchedGroups.push({ beginMat: arch.beginMat, endMat: arch.endMat });
      fallbackCount++;
      prevLastMask = extractLastMask(arch.beginMat, keyCount);
      continue;
    }

    const blendProb = style === 'balanced' ? improvisation * 0.25 : improvisation * 0.42;
    if (improvisation >= 0.35 && Math.random() < blendProb) {
      const arch = synthesizeManiaArchetypeGroup({
        keyCount,
        bGroup: g.bGroup,
        eGroup: g.eGroup,
        hGroup: g.hGroup,
        style,
        energy,
        prevLastMask,
        groupIndex: gIdx,
      });
      matchedGroups.push({ beginMat: arch.beginMat, endMat: arch.endMat });
      matchedCount++;
      prevLastMask = extractLastMask(arch.beginMat, keyCount);
      continue;
    }

    let chosen = candidates[Math.floor(Math.random() * candidates.length)];
    if (candidates.length > 1) {
      const sampleSize = Math.min(candidates.length, 64);
      const sampled: Array<{ idx: number; score: number }> = [];
      for (let s = 0; s < sampleSize; s++) {
        const idx =
          candidates.length <= 64
            ? candidates[s]
            : candidates[Math.floor(Math.random() * candidates.length)];
        let sc = scorePatternStyle(bucket.patternNoteBegin[idx], keyCount, style, energy);
        if (idx === prevChosen) sc -= 0.75;
        sampled.push({ idx, score: sc });
      }
      sampled.sort((a, b) => b.score - a.score);
      const poolSize = Math.max(1, Math.min(sampled.length, Math.round(sampled.length * (0.1 + improvisation * 0.25))));
      chosen = sampled[Math.floor(Math.random() * poolSize)].idx;
    }
    prevChosen = chosen;

    const beginSet = new Set(noteIndices);
    const endSet = new Set(endIndices);

    let beginMat = bucket.patternNoteBegin[chosen].slice(0, inputLen).map((row, t) =>
      row.map((val) => (beginSet.has(t) ? val : 0)),
    );
    let endMat = bucket.patternNoteEnd[chosen].slice(0, inputLen).map((row, t) =>
      row.map((eVal, c) => {
        const bVal = bucket.patternNoteBegin[chosen][t]?.[c] ?? 0;
        if (bVal === 1) return beginSet.has(t) ? eVal : 0;
        return endSet.has(t) ? eVal : 0;
      }),
    );

    const isFlow =
      style === 'stream' ||
      style === 'jumpstream' ||
      style === 'handstream' ||
      style === 'trill' ||
      style === 'technical' ||
      style === 'ln';

    if (rotateMode !== 0) {
      const firstActive = beginMat.find((r) => r.some((v) => v === 1));
      let bestIndices = buildPermForMode(keyCount, rotateMode);
      if (firstActive && prevLastMask !== 0 && improvisation >= 0.15) {
        let bestScore = -Infinity;
        for (let trial = 0; trial < 5; trial++) {
          const perm = buildPermForMode(keyCount, rotateMode);
          let firstMask = 0;
          for (let c = 0; c < keyCount; c++) {
            if (firstActive[perm[c]]) firstMask |= 1 << c;
          }
          let overlap = firstMask & prevLastMask;
          let overlapCount = 0;
          while (overlap) {
            overlapCount += overlap & 1;
            overlap >>>= 1;
          }
          let sc = Math.random() * 0.35;
          if (isFlow) sc -= overlapCount * 2.0;
          else if ((style === 'jack' || style === 'chordjack') && overlapCount > 0) sc += 0.6;
          if (sc > bestScore) {
            bestScore = sc;
            bestIndices = perm;
          }
        }
      }
      beginMat = beginMat.map((r) => bestIndices.map((c) => r[c] ?? 0));
      endMat = endMat.map((r) => bestIndices.map((c) => r[c] ?? 0));
    }

    prevLastMask = extractLastMask(beginMat, keyCount);
    matchedGroups.push({ beginMat, endMat });
    matchedCount++;
  }

  return { matchedGroups, matchedCount, fallbackCount };
}

function applyManiaKeyFix(
  objsEachKey: GeneratedManiaNote[][],
  mode: 0 | 1 | 2 | 3,
  allowedJackTicks?: Set<number>,
): { fixed: GeneratedManiaNote[][]; adjustedCount: number } {
  const keyCount = objsEachKey.length;
  let adjustedCount = 0;

  // Even if mode === 0, still safeguard against Hold-note overlaps on the same key
  if (mode === 0) {
    const fixed = objsEachKey.map((col) => {
      const sorted = [...col].sort((a, b) => a.begin - b.begin);
      const out: GeneratedManiaNote[] = [];
      let prevEndMs = -1000;
      for (const obj of sorted) {
        if (obj.begin > prevEndMs + 10) {
          out.push(obj);
          prevEndMs = obj.end;
        } else {
          adjustedCount++;
        }
      }
      return out;
    });
    return { fixed, adjustedCount };
  }

  if (mode === 1) {
    // Remove late note on consecutive ticks (unless part of a 2-hit jack inside a jack section) or inside an active Hold
    const fixed = objsEachKey.map((col) => {
      const sorted = [...col].sort((a, b) => a.begin - b.begin);
      const out: GeneratedManiaNote[] = [];
      let prevTick = -100;
      let prevEndMs = -1000;
      let jackRun = 0;
      for (const obj of sorted) {
        const holdsClear = obj.begin > prevEndMs + 10;
        const isConsecutive = obj.tick <= prevTick + 1;
        const allowJack =
          holdsClear &&
          isConsecutive &&
          jackRun < 1 &&
          Boolean(allowedJackTicks?.has(obj.tick));

        if ((holdsClear && !isConsecutive) || allowJack) {
          out.push(obj);
          jackRun = isConsecutive ? jackRun + 1 : 0;
          prevTick = obj.tick;
          prevEndMs = obj.end;
        } else {
          adjustedCount++;
        }
      }
      return out;
    });
    return { fixed, adjustedCount };
  }

  if (mode === 2) {
    // Remove early note when overlapping the next note or Long Note
    const fixed = objsEachKey.map((col) => {
      const sortedDesc = [...col].sort((a, b) => b.begin - a.begin);
      const out: GeneratedManiaNote[] = [];
      let nextTick = Infinity;
      let nextBeginMs = Infinity;
      let jackRun = 0;
      for (const obj of sortedDesc) {
        const holdsClear = obj.end < nextBeginMs - 10;
        const isConsecutive = obj.tick >= nextTick - 1;
        const allowJack =
          holdsClear &&
          isConsecutive &&
          jackRun < 1 &&
          Boolean(allowedJackTicks?.has(obj.tick));

        if ((holdsClear && !isConsecutive) || allowJack) {
          out.push(obj);
          jackRun = isConsecutive ? jackRun + 1 : 0;
          nextTick = obj.tick;
          nextBeginMs = obj.begin;
        } else {
          adjustedCount++;
        }
      }
      return out.sort((a, b) => a.begin - b.begin);
    });
    return { fixed, adjustedCount };
  }

  // mode === 3: Divert consecutive or hold-overlapping same-column notes to another free column,
  // while preserving intentional 2-hit jacks in jack-style sections
  const result: GeneratedManiaNote[][] = objsEachKey.map((col) =>
    [...col].sort((a, b) => a.begin - b.begin),
  );
  const overlapsLane = (colIdx: number, candidate: GeneratedManiaNote) =>
    result[colIdx].some(
      (n) =>
        Math.abs(n.tick - candidate.tick) <= 1 ||
        (candidate.begin <= n.end + 10 && candidate.end >= n.begin - 10),
    );

  for (let k = 0; k < keyCount; k++) {
    const col = result[k];
    const kept: GeneratedManiaNote[] = [];
    let prevTick = -100;
    let prevEndMs = -1000;
    let jackRun = 0;
    for (const obj of col) {
      const holdsClear = obj.begin > prevEndMs + 10;
      const isConsecutive = obj.tick <= prevTick + 1;
      const allowJack =
        holdsClear &&
        isConsecutive &&
        jackRun < 1 &&
        Boolean(allowedJackTicks?.has(obj.tick));

      if (!holdsClear || (isConsecutive && !allowJack)) {
        let targetCol = -1;
        for (let offset = 1; offset < keyCount; offset++) {
          const right = (k + offset) % keyCount;
          if (!overlapsLane(right, obj)) {
            targetCol = right;
            break;
          }
        }
        if (targetCol !== -1) {
          result[targetCol].push({ ...obj, key: targetCol });
          adjustedCount++;
        } else {
          kept.push(obj);
          jackRun = isConsecutive ? jackRun + 1 : 0;
          prevTick = obj.tick;
          prevEndMs = obj.end;
        }
      } else {
        kept.push(obj);
        jackRun = isConsecutive ? jackRun + 1 : 0;
        prevTick = obj.tick;
        prevEndMs = obj.end;
      }
    }
    result[k] = kept;
  }

  return { fixed: result, adjustedCount };
}

export async function generateManiaChart(
  params: GeneratingParams,
  options: {
    audioBuffer?: AudioBuffer | null;
    activeModel?: TrainedManiaModel | null;
    patternSource: 'server-v7' | 'trained-model';
  },
): Promise<GenerationReport> {
  const processLogs: GenerationReport['processLogs'] = [];
  const tStart = performance.now();

  const divisor = Math.max(1, params.divisor || 4);
  const keyCount = Math.max(1, Math.min(18, params.mania_key_count));
  const bpm = Math.max(30, params.bpm || 140);
  const durationMs = Math.max(15000, params.durationMs || 90000);

  // Step 4: New Map Reader & Exact Multi-BPM Timeline
  const t4 = performance.now();
  const timeInterval = 16;
  const grid = buildTimingGrid({
    bpm,
    offset: Number.isFinite(params.offset) ? params.offset : 0,
    durationMs,
    divisor,
    baseSliderVelocity: params.slider_velocity || 1.4,
    timingPoints: params.timingPoints,
  });

  // Ensure minimum 32 ticks even on very short configs
  const timestamps = grid.timestamps;
  const divIndices = grid.divIndices;
  const tickLengths = grid.tickLengths;
  const svMultipliers = grid.svMultipliers;
  const tickCount = timestamps.length;
  if (tickCount < 16) {
    throw new Error('Timeline too short for beatmap generation. Increase duration or BPM.');
  }

  let spectralEnergy: Float32Array;
  let onsetStrength: Float32Array;
  let rmsEnergy: Float32Array;
  let lowEnergy: Float32Array;
  let vocalMidEnergy: Float32Array;
  let highEnergy: Float32Array;
  let spectralFlux: Float32Array;
  let presenceScore: Float32Array;
  let vocalSoloScore: Float32Array;
  let groupProfiles: AudioGroupProfile[] = [];
  let dominantSongStyle: DetectedSectionStyle = 'balanced';

  const numGroups = Math.ceil(tickCount / timeInterval);

  if (options.audioBuffer) {
    const audioFeats = await extractAudioTickFeatures(options.audioBuffer, timestamps, divisor);
    spectralEnergy = audioFeats.spectralEnergy;
    onsetStrength = audioFeats.onsetStrength;
    rmsEnergy = audioFeats.rmsEnergy;
    lowEnergy = audioFeats.lowEnergy;
    vocalMidEnergy = audioFeats.vocalMidEnergy;
    highEnergy = audioFeats.highEnergy;
    spectralFlux = audioFeats.spectralFlux;
    presenceScore = audioFeats.presenceScore;
    vocalSoloScore = audioFeats.vocalSoloScore;
    groupProfiles = audioFeats.groupProfiles;
    dominantSongStyle = audioFeats.dominantSongStyle;
  } else {
    spectralEnergy = new Float32Array(tickCount);
    onsetStrength = new Float32Array(tickCount);
    rmsEnergy = new Float32Array(tickCount);
    lowEnergy = new Float32Array(tickCount);
    vocalMidEnergy = new Float32Array(tickCount);
    highEnergy = new Float32Array(tickCount);
    spectralFlux = new Float32Array(tickCount);
    presenceScore = new Float32Array(tickCount);
    vocalSoloScore = new Float32Array(tickCount);

    for (let i = 0; i < tickCount; i++) {
      const divPos = divIndices[i] ?? i % divisor;
      const base = divPos === 0 ? 0.85 : divPos === 2 ? 0.65 : 0.42;
      const phrase = 0.18 * Math.sin(i / 24) + 0.1 * Math.cos(i / 53);
      const val = Math.max(0.1, Math.min(1, base + phrase));
      spectralEnergy[i] = val;
      onsetStrength[i] = divPos === 0 ? 0.8 : divPos === 2 ? 0.55 : 0.25;
      rmsEnergy[i] = val;
      lowEnergy[i] = divPos === 0 ? 0.7 : 0.3;
      vocalMidEnergy[i] = val * 0.7;
      highEnergy[i] = divPos === 2 ? 0.6 : 0.35;
      spectralFlux[i] = onsetStrength[i];
      presenceScore[i] = 0.72;
    }

    for (let g = 0; g < numGroups; g++) {
      const styleCycle: DetectedSectionStyle[] = [
        'balanced',
        'stream',
        'jumpstream',
        'jack',
        'trill',
        'ln',
      ];
      const st: DetectedSectionStyle =
        params.style_preference === 'auto'
          ? styleCycle[g % styleCycle.length]
          : (params.style_preference as DetectedSectionStyle);
      groupProfiles.push({
        groupIndex: g,
        meanEnergy: 0.65,
        meanVocal: 0.55,
        meanLow: 0.5,
        meanHigh: 0.45,
        meanBacking: 0.48,
        peakiness: 1.5,
        sustainRatio: 1.0,
        beatContrast: 1.2,
        offBeatActivity: 0.4,
        activeRatio: 0.85,
        detectedStyle: st,
      });
    }
  }
  await yieldToMain();

  // Resolve per-group effective musical style honoring style_preference, vocal-only sections & full-song scan
  const sectionStyleCounts = {
    stream: 0,
    jack: 0,
    ln: 0,
    vocal_solo: 0,
    balanced: 0,
    quiet: 0,
  };
  const resolvedGroupStyles: DetectedSectionStyle[] = [];
  for (let g = 0; g < numGroups; g++) {
    const raw = groupProfiles[g]?.detectedStyle || 'balanced';
    let eff: DetectedSectionStyle = raw;
    if (raw !== 'quiet' && raw !== 'vocal_solo') {
      if (params.style_preference !== 'auto') {
        eff =
          raw === 'ln' && params.style_preference !== 'balanced' && params.style_preference !== 'ln'
            ? 'ln'
            : (params.style_preference as DetectedSectionStyle);
      }
    }
    resolvedGroupStyles.push(eff);
    if (
      eff === 'stream' ||
      eff === 'jumpstream' ||
      eff === 'handstream' ||
      eff === 'trill' ||
      eff === 'technical'
    ) {
      sectionStyleCounts.stream++;
    } else if (eff === 'jack' || eff === 'chordjack') {
      sectionStyleCounts.jack++;
    } else if (eff === 'ln') {
      sectionStyleCounts.ln++;
    } else if (eff === 'vocal_solo') {
      sectionStyleCounts.vocal_solo++;
    } else if (eff === 'quiet') {
      sectionStyleCounts.quiet++;
    } else {
      sectionStyleCounts.balanced++;
    }
  }

  processLogs.push({
    step: 'Step 4 · Full-Song Reader & Dynamic Scan',
    detail: `Scanned ${tickCount} ticks across ${(durationMs / 1000).toFixed(1)}s (${bpm} BPM, ${keyCount}K${
      options.audioBuffer
        ? `, full-song 1024-pt FFT: ${sectionStyleCounts.stream} stream/tech, ${sectionStyleCounts.jack} jack/chordjack, ${sectionStyleCounts.ln} vocal-LN, ${sectionStyleCounts.vocal_solo} vocal-only, ${sectionStyleCounts.quiet} quiet`
        : ', BPM timeline mode — upload audio for vocal/instrument gating'
    }).`,
    durationMs: Math.round(performance.now() - t4),
  });

  // Step 5: Rhythm Predictor with Vocal/Instrument Rest Gating & Dynamic Density
  const t5 = performance.now();
  const objScores = new Float32Array(tickCount);
  const circleScores = new Float32Array(tickCount);
  const holdScores = new Float32Array(tickCount);
  const endScores = new Float32Array(tickCount);

  let usedTfModel = false;
  if (
    options.activeModel?.source === 'trained' &&
    options.activeModel.modelTopologyJson &&
    options.activeModel.weightSpecs &&
    options.activeModel.weightDataBase64
  ) {
    let model: tf.LayersModel | null = null;
    let xIn: tf.Tensor3D | null = null;
    let pred: tf.Tensor | null = null;
    try {
      model = await tf.loadLayersModel(
        tf.io.fromMemory({
          modelTopology: options.activeModel.modelTopologyJson as tf.io.ModelJSON['modelTopology'],
          weightSpecs: options.activeModel.weightSpecs as tf.io.WeightsManifestEntry[],
          weightData: base64ToArrayBuffer(options.activeModel.weightDataBase64),
        }),
      );

      const numSeq = Math.ceil(tickCount / timeInterval);
      const inputFlat = new Float32Array(numSeq * timeInterval * FEATURE_DIM);

      for (let i = 0; i < numSeq * timeInterval; i++) {
        const srcIdx = Math.min(tickCount - 1, i);
        const tLen = tickLengths[srcIdx] || 60000 / bpm;
        const localBpm = 60000 / tLen;
        const sv = svMultipliers[srcIdx] || params.slider_velocity || 1.4;
        const ex1 = tLen / 500 - 1;
        const ex2 = localBpm / 120 - 1;
        const ex3 = (100 * sv) / 150 - 1;

        const base = i * FEATURE_DIM;
        for (let w = -3; w <= 3; w++) {
          const wi = Math.max(0, Math.min(tickCount - 1, srcIdx + w));
          inputFlat[base + (w + 3)] = spectralEnergy[wi] * 0.7 + onsetStrength[wi] * 0.3;
        }
        const divSlot = divIndices[srcIdx] ?? srcIdx % divisor;
        if (divSlot < 4) inputFlat[base + 7 + divSlot] = 1;
        inputFlat[base + 11] = ex1;
        inputFlat[base + 12] = ex2;
        inputFlat[base + 13] = ex3;
      }

      xIn = tf.tensor3d(inputFlat, [numSeq, timeInterval, FEATURE_DIM]);
      pred = model.predict(xIn) as tf.Tensor;
      const predData = await pred.data();

      for (let i = 0; i < tickCount; i++) {
        objScores[i] = predData[i * 5 + 0];
        circleScores[i] = predData[i * 5 + 1];
        holdScores[i] = predData[i * 5 + 2];
        endScores[i] = predData[i * 5 + 4];
      }
      usedTfModel = true;
    } catch {
      usedTfModel = false;
    } finally {
      xIn?.dispose();
      pred?.dispose();
      model?.dispose();
    }
  }

  if (!usedTfModel) {
    // Full-band spectral + vocal sustain + beat-phase scoring (calibrated so hold_favor matches real LN%)
    const keyBias = keyCount >= 6 ? 0.08 : 0;
    for (let i = 0; i < tickCount; i++) {
      const divPos = divIndices[i] ?? i % divisor;
      const beatAccent = divPos === 0 ? 0.32 : divPos === Math.floor(divisor / 2) ? 0.16 : -0.04;
      const gIdx = Math.min(resolvedGroupStyles.length - 1, Math.floor(i / timeInterval));
      const gStyle = resolvedGroupStyles[gIdx];
      const vocalSustained =
        i + 1 < tickCount && vocalMidEnergy[i] > 0.3 && vocalMidEnergy[i + 1] > 0.25 && spectralFlux[i + 1] < 0.36;

      const focus = params.dominant_focus || 'auto';
      let focusObjBonus = 0;
      let focusHoldBonus = 0;
      if (focus === 'vocal') {
        focusObjBonus = vocalMidEnergy[i] * 0.22;
        focusHoldBonus = vocalMidEnergy[i] * 0.28 + 0.12;
      } else if (focus === 'instrumental') {
        focusObjBonus = spectralFlux[i] * 0.22 + lowEnergy[i] * 0.22;
        focusHoldBonus = -0.15;
      }

      objScores[i] =
        spectralFlux[i] * 0.42 +
        vocalMidEnergy[i] * 0.28 +
        lowEnergy[i] * 0.22 +
        rmsEnergy[i] * 0.18 +
        beatAccent +
        keyBias +
        focusObjBonus -
        0.34;

      circleScores[i] =
        spectralFlux[i] * 0.42 +
        lowEnergy[i] * 0.18 +
        (divPos === 0 ? 0.08 : 0) +
        (gStyle === 'jack' || gStyle === 'chordjack' ? 0.26 : gStyle === 'stream' ? 0.14 : 0.04);

      holdScores[i] =
        (vocalSustained ? 0.32 : 0) +
        (1 - spectralFlux[i]) * 0.24 +
        vocalMidEnergy[i] * 0.26 +
        (gStyle === 'ln' || gStyle === 'vocal_solo' ? 0.22 : 0) +
        focusHoldBonus -
        0.26;

      // Encourage LN release right as vocal/mid energy drops or a new transient hits
      const nextFlux = i + 1 < tickCount ? spectralFlux[i + 1] : 0.4;
      const vocalDrop = i > 0 ? Math.max(0, vocalMidEnergy[i - 1] - vocalMidEnergy[i]) : 0;
      endScores[i] =
        (divPos === 0 ? 0.24 : divisor >= 4 && divPos === 2 ? 0.14 : -0.1) +
        vocalDrop * 0.55 +
        (nextFlux > 0.45 ? 0.24 : -0.12);
    }
  }

  // Apply divisor_favor, hold_favor, dynamic contour, vocal-only restraint, and silence gating
  const silenceGate = Math.max(0, Math.min(1, params.silence_gate ?? 0.55));
  const vocalRestraint = Math.max(0, Math.min(1, params.vocal_restraint ?? 0.75));
  const improv = Math.max(0, Math.min(1, params.improvisation_level ?? 0.7));
  const restThreshold = options.audioBuffer ? silenceGate * 0.36 : 0;

  const isRestTick = new Uint8Array(tickCount);
  let restedQuietTicks = 0;
  let activePoolCount = 0;

  for (let i = 0; i < tickCount; i++) {
    const divIdx = divIndices[i] ?? i % divisor;
    const divFavor = params.divisor_favor[divIdx] ?? 0;
    objScores[i] += divFavor;
    holdScores[i] += params.hold_favor * 0.55;

    if (options.audioBuffer) {
      const p = presenceScore[i];
      const gIdx = Math.min(resolvedGroupStyles.length - 1, Math.floor(i / timeInterval));
      const gStyle = resolvedGroupStyles[gIdx];
      const soloVal = Math.max(vocalSoloScore[i], gStyle === 'vocal_solo' ? 0.65 : 0);

      if (p < restThreshold) {
        // Weak/absent vocal or silent break: never force a note here
        isRestTick[i] = 1;
        objScores[i] = -999;
        restedQuietTicks++;
      } else {
        activePoolCount++;
        // Soft vocal/instrument passage: attenuate off-beat spam smoothly
        if (p < restThreshold + 0.16 && divIdx !== 0) {
          objScores[i] -= (restThreshold + 0.16 - p) * 2.2;
        }
        // Vocal-only section (no backing drums/bass): keep sparse & natural, suppress busy 1/4 fills
        if (soloVal > 0.25 && vocalRestraint > 0) {
          const oddPenalty = divIdx % 2 === 1 ? 0.95 : divIdx !== 0 ? 0.45 : 0;
          objScores[i] -= vocalRestraint * soloVal * oddPenalty;
          if (i + 1 < tickCount && vocalMidEnergy[i + 1] > 0.18) {
            holdScores[i] += vocalRestraint * 0.45;
          }
        }
        // Subtle dynamic scaling when dynamic_density is active
        if (params.dynamic_density) {
          const sectionEnergy = groupProfiles[gIdx]?.meanEnergy ?? p;
          objScores[i] += (sectionEnergy - 0.45) * 0.45 + (p - 0.5) * 0.25;
        }
        // Organic phrasing micro-variation scaled by improvisation_level
        if (improv > 0 && divIdx !== 0 && (gStyle === 'ln' || gStyle === 'vocal_solo')) {
          holdScores[i] += improv * 0.22;
        }
      }
    } else {
      activePoolCount++;
    }
  }

  // Note density threshold selection over musically active ticks (respects rests!)
  const poolBase = params.dynamic_density ? Math.max(1, activePoolCount) : tickCount;
  const targetCount = Math.max(
    1,
    Math.min(activePoolCount > 0 ? activePoolCount : tickCount, Math.round(params.note_density * poolBase)),
  );
  const validScores = Array.from(objScores).filter((s) => s > -900).sort((a, b) => a - b);
  const borderline =
    validScores.length > 0
      ? validScores[Math.max(0, validScores.length - Math.min(validScores.length, targetCount))]
      : 999;

  const isObjPred = new Uint8Array(tickCount);
  const isHoldPred = new Uint8Array(tickCount);
  const isEndPred = new Uint8Array(tickCount);

  for (let i = 0; i < tickCount; i++) {
    const active = !isRestTick[i] && objScores[i] >= borderline ? 1 : 0;
    isObjPred[i] = active;
    isHoldPred[i] = active && holdScores[i] > circleScores[i] ? 1 : 0;
    isEndPred[i] = endScores[i] > 0 ? 1 : 0;
  }

  // Natural vocal-only phrasing filter: enforce clean note spacing & max phrase cap so drumless vocals never feel overcharted
  let vocalTrimmedTicks = 0;
  if (options.audioBuffer && vocalRestraint > 0.05) {
    const minGapTicks = vocalRestraint >= 0.7 ? 3 : vocalRestraint >= 0.35 ? 2 : 1;
    const maxSoloPerGroup = Math.max(2, Math.round(2 + (1 - vocalRestraint) * 4));
    for (let gStart = 0, gIdx = 0; gStart < tickCount; gStart += timeInterval, gIdx++) {
      const gEnd = Math.min(tickCount, gStart + timeInterval);
      const isSoloGroup = resolvedGroupStyles[gIdx] === 'vocal_solo';
      const soloTicksInGroup: Array<{ i: number; score: number }> = [];

      for (let i = gStart; i < gEnd; i++) {
        if (!isObjPred[i]) continue;
        if (isSoloGroup || vocalSoloScore[i] >= 0.35) {
          soloTicksInGroup.push({ i, score: objScores[i] + vocalMidEnergy[i] * 0.3 });
        }
      }

      if (soloTicksInGroup.length === 0) continue;

      // Sort descending by musical phrase salience, keep spaced phrasing up to maxSoloPerGroup
      soloTicksInGroup.sort((a, b) => b.score - a.score);
      const keptTicks: number[] = [];
      for (const cand of soloTicksInGroup) {
        const tooClose = keptTicks.some((t) => Math.abs(t - cand.i) < minGapTicks);
        if (!tooClose && keptTicks.length < maxSoloPerGroup) {
          keptTicks.push(cand.i);
        } else {
          isObjPred[cand.i] = 0;
          isHoldPred[cand.i] = 0;
          vocalTrimmedTicks++;
        }
      }
    }
    restedQuietTicks += vocalTrimmedTicks;
  }
  await yieldToMain();

  const predictedTickCount = isObjPred.reduce((s, v) => s + v, 0);
  processLogs.push({
    step: 'Step 5 · Rhythm Predictor & Rest Gating',
    detail: `Placed ${predictedTickCount} rhythm ticks (skipped ${restedQuietTicks} quiet/over-busy vocal ticks via silence_gate=${silenceGate.toFixed(
      2,
    )}, vocal_restraint=${vocalRestraint.toFixed(2)}, engine=${usedTfModel ? 'Trained TF.js Model' : options.activeModel?.name || 'v7.0 Adaptive'}).`,
    durationMs: Math.round(performance.now() - t5),
  });

  // Step 5B: Style-Adaptive Pattern Builder (group by 16 ticks)
  const t5b = performance.now();
  const metronomeLen = 16;
  const groups: Array<{
    bGroup: number[];
    eGroup: number[];
    hGroup: number[];
    style: DetectedSectionStyle;
    energy: number;
  }> = [];

  for (let i = 0, gIdx = 0; i < tickCount; i += metronomeLen, gIdx++) {
    const end = Math.min(tickCount, i + metronomeLen);
    const bGroup: number[] = [];
    const eGroup: number[] = [];
    const hGroup: number[] = [];
    for (let j = i; j < end; j++) {
      bGroup.push(isObjPred[j]);
      eGroup.push(isEndPred[j]);
      hGroup.push(isHoldPred[j]);
    }
    groups.push({
      bGroup,
      eGroup,
      hGroup,
      style: resolvedGroupStyles[gIdx] || 'balanced',
      energy: groupProfiles[gIdx]?.meanEnergy ?? 0.6,
    });
  }

  let matchedResult: {
    matchedGroups: Array<{ beginMat: number[][]; endMat: number[][] }>;
    matchedCount: number;
    fallbackCount: number;
  };

  const customBucket = options.activeModel?.customPatterns?.[keyCount];
  if (options.patternSource === 'trained-model' && customBucket && customBucket.patternCount > 0) {
    matchedResult = matchCustomPatterns(
      customBucket,
      groups,
      params.hold_min_return,
      params.rotate_mode,
      improv,
    );
  } else {
    const resp = await fetch('/api/pattern-match', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        keyCount,
        groups,
        holdMinReturn: params.hold_min_return,
        rotateMode: params.rotate_mode,
        improvisation: improv,
      }),
    });
    if (!resp.ok) {
      throw new Error('Failed to match patterns against the v7.0 pattern dataset.');
    }
    matchedResult = await resp.json();
  }

  // Reconstruct per-key note arrays & track allowed jack ticks from jack/chordjack-classified groups
  const allowedJackTicks = new Set<number>();
  if (params.style_preference === 'jack' || params.style_preference === 'chordjack') {
    for (let t = 0; t < tickCount; t++) {
      const g = Math.min(resolvedGroupStyles.length - 1, Math.floor(t / metronomeLen));
      if (resolvedGroupStyles[g] !== 'vocal_solo' && resolvedGroupStyles[g] !== 'quiet') {
        allowedJackTicks.add(t);
      }
    }
  } else if (
    params.style_preference !== 'stream' &&
    params.style_preference !== 'trill'
  ) {
    for (let g = 0; g < resolvedGroupStyles.length; g++) {
      if (resolvedGroupStyles[g] === 'jack' || resolvedGroupStyles[g] === 'chordjack') {
        const base = g * metronomeLen;
        for (let t = base; t < Math.min(tickCount, base + metronomeLen); t++) {
          allowedJackTicks.add(t);
        }
      }
    }
  }

  const noteBeginArray: number[][] = [];
  const noteEndArray: number[][] = [];
  for (const mg of matchedResult.matchedGroups) {
    noteBeginArray.push(...mg.beginMat);
    noteEndArray.push(...mg.endMat);
  }

  const objsEachKey: GeneratedManiaNote[][] = [];
  const holdMaxTicks = Math.max(1, params.hold_max_ticks || 8);
  const pureTapMode = (params.hold_favor ?? 0) <= -0.85;

  for (let k = 0; k < keyCount; k++) {
    const objsCurrentKey: GeneratedManiaNote[] = [];

    // Collect every scheduled note start tick on column k
    const laneStarts: number[] = [];
    for (let i = 0; i < noteBeginArray.length && i < tickCount; i++) {
      if (noteBeginArray[i]?.[k] === 1) {
        laneStarts.push(i);
      }
    }

    for (let sIdx = 0; sIdx < laneStarts.length; sIdx++) {
      const startTick = laneStarts[sIdx];
      const nextSameColTick = sIdx + 1 < laneStarts.length ? laneStarts[sIdx + 1] : tickCount;
      const beginMs = timestamps[startTick];
      const nextSameColMs =
        nextSameColTick < tickCount ? timestamps[nextSameColTick] : beginMs + 10000;

      const gIdx = Math.min(resolvedGroupStyles.length - 1, Math.floor(startTick / metronomeLen));
      const gStyle = resolvedGroupStyles[gIdx] || 'balanced';
      const datasetSuggestsHold = noteEndArray[startTick]?.[k] === 0;
      const predWantsHold = isHoldPred[startTick] === 1;
      const lnMargin = holdScores[startTick] - circleScores[startTick];

      const wantsHold =
        !pureTapMode &&
        (params.hold_favor >= 0.78
          ? predWantsHold || datasetSuggestsHold
          : params.hold_favor >= 0.42
          ? (predWantsHold && datasetSuggestsHold) ||
            lnMargin > 0.22 ||
            (datasetSuggestsHold && gStyle !== 'jack' && gStyle !== 'chordjack' && lnMargin > -0.15)
          : params.hold_favor >= -0.25
          ? (predWantsHold && datasetSuggestsHold) || lnMargin > 0.36
          : predWantsHold && datasetSuggestsHold && lnMargin > 0.25);

      // Leave at least 1 tick gap before next hit on the same lane so LNs never lock/overlap
      const maxAllowTick = Math.min(
        tickCount - 1,
        startTick + holdMaxTicks,
        nextSameColTick - 1,
      );

      if (!wantsHold || maxAllowTick <= startTick) {
        objsCurrentKey.push({
          begin: beginMs,
          end: beginMs,
          key: k,
          tick: startTick,
          isHold: false,
        });
        continue;
      }

      // Score candidate release ticks in [startTick + 1, maxAllowTick] for clean rhythmic & vocal release
      const idealTicks = Math.max(
        1,
        Math.min(
          holdMaxTicks,
          Math.round(1 + ((Math.max(-0.5, params.hold_favor) + 0.5) / 1.5) * (holdMaxTicks - 1) * 0.8),
        ),
      );

      let bestReleaseTick = -1;
      let bestReleaseScore = -Infinity;
      let enteredQuiet = false;

      for (let r = startTick + 1; r <= maxAllowTick; r++) {
        const endMs = timestamps[r];
        const durMs = endMs - beginMs;
        const gapToNextMs = nextSameColMs - endMs;

        // Enforce playable LN length (>= 50ms) and clean LN tail release gap (>= 30ms before next note on same lane)
        if (durMs < 50) continue;
        if (sIdx + 1 < laneStarts.length && gapToNextMs < 30) continue;

        let sc = 0;
        const dSlot = divIndices[r] ?? r % divisor;

        // 1. Pattern dataset / archetype release hint
        if (noteEndArray[r]?.[k] === 1) sc += 0.55;

        // 2. Rhythm model end score
        sc += Math.max(-0.3, Math.min(0.5, endScores[r] * 0.45));

        // 3. Beat-subdivision snap (prefer 1/1 white & 1/2 red releases)
        if (dSlot === 0) sc += 0.4;
        else if (divisor >= 4 && dSlot === Math.floor(divisor / 2)) sc += 0.26;
        else if (dSlot % 2 === 0) sc += 0.1;
        else sc -= 0.08;

        // 4. Vocal drop & next transient attack phrasing
        if (options.audioBuffer) {
          const vocalDrop = Math.max(0, vocalMidEnergy[r - 1] - vocalMidEnergy[r]);
          sc += vocalDrop * 0.65;
          if (r + 1 < tickCount && onsetStrength[r + 1] > 0.55) {
            sc += 0.38;
          }
          if (presenceScore[r] < restThreshold) {
            if (!enteredQuiet) {
              sc += 0.95; // release cleanly right when music drops into rest
              enteredQuiet = true;
            } else {
              sc -= 1.4; // never keep holding deeper into silent rest
            }
          }
        }

        // 5. Gentle target-duration shaping
        sc -= Math.abs((r - startTick) - idealTicks) * 0.05;

        if (sc > bestReleaseScore) {
          bestReleaseScore = sc;
          bestReleaseTick = r;
        }
      }

      if (bestReleaseTick > startTick) {
        objsCurrentKey.push({
          begin: beginMs,
          end: timestamps[bestReleaseTick],
          key: k,
          tick: startTick,
          isHold: true,
        });
      } else {
        // Fallback to crisp Tap note if no valid non-overlapping release exists
        objsCurrentKey.push({
          begin: beginMs,
          end: beginMs,
          key: k,
          tick: startTick,
          isHold: false,
        });
      }
    }

    objsEachKey.push(objsCurrentKey);
  }

  processLogs.push({
    step: 'Step 5B · Adaptive Pattern Builder',
    detail: `Matched ${groups.length} groups (${matchedResult.matchedCount} matched, ${matchedResult.fallbackCount} improvised fallback) using style_preference=${params.style_preference}, improvisation=${improv.toFixed(
      2,
    )}, rotate_mode=${params.rotate_mode}.`,
    durationMs: Math.round(performance.now() - t5b),
  });

  // Step 6: Section-Aware Mania Modding (preserves intentional 2-hit jacks in jack sections, enforces clean flow in streams)
  const t6 = performance.now();
  const { fixed: moddedEachKey, adjustedCount } = applyManiaKeyFix(
    objsEachKey,
    params.key_fix,
    allowedJackTicks,
  );
  const mergedNotes = moddedEachKey
    .flat()
    .sort((a, b) => (a.begin !== b.begin ? a.begin - b.begin : a.key - b.key));

  processLogs.push({
    step: 'Step 6 · Adaptive Mania Modding',
    detail: `Applied key_fix=${params.key_fix} (${sectionStyleCounts.jack} jack groups preserved, ${adjustedCount} awkward overlaps/jacks adjusted).`,
    durationMs: Math.round(performance.now() - t6),
  });

  // Step 8: Build .osu file
  const t8 = performance.now();
  const osuText = buildManiaOsuText(mergedNotes, params);
  const filename = getManiaOsuFilename(params);

  const tapCount = mergedNotes.filter((n) => !n.isHold).length;
  const holdCount = mergedNotes.filter((n) => n.isHold).length;
  const totalNotes = mergedNotes.length;
  const holdRatio = totalNotes > 0 ? holdCount / totalNotes : 0;
  const durationSec = Math.max(1, durationMs / 1000);
  const avgNps = totalNotes / durationSec;

  let peakNps = 0;
  let winStart = 0;
  for (let i = 0; i < mergedNotes.length; i++) {
    while (mergedNotes[i].begin - mergedNotes[winStart].begin > 1000) {
      winStart++;
    }
    const nps = i - winStart + 1;
    if (nps > peakNps) peakNps = nps;
  }

  const columnCounts = Array(keyCount).fill(0);
  const divisorCounts = Array(divisor).fill(0);
  for (const n of mergedNotes) {
    if (n.key >= 0 && n.key < keyCount) columnCounts[n.key]++;
    const dIdx = divIndices[n.tick] ?? n.tick % divisor;
    if (dIdx >= 0 && dIdx < divisor) divisorCounts[dIdx]++;
  }

  processLogs.push({
    step: 'Step 8 · Build .osu Beatmap',
    detail: `Wrote ${totalNotes} HitObjects (${tapCount} Tap, ${holdCount} Hold) to ${filename} in ${Math.round(performance.now() - tStart)}ms.`,
    durationMs: Math.round(performance.now() - t8),
  });

  const styleLabels: Record<DetectedSectionStyle, string> = {
    stream: 'Stream / Stairs',
    jumpstream: 'Jumpstream',
    handstream: 'Handstream',
    trill: 'Trill / Split-Trill',
    technical: 'Technical / Bracket',
    jack: 'Jack / Runningman',
    chordjack: 'Chordjack',
    ln: 'Vocal Sustain / LN Hybrid',
    vocal_solo: 'Solo Vocal Melody',
    balanced: 'Balanced Mixed',
    quiet: 'Sparse / Ambient',
  };

  const recommendations = buildGenerationRecommendations(params, {
    totalNotes,
    holdRatio,
    avgNps,
    peakNps,
    columnCounts,
    matchedCount: matchedResult.matchedCount,
    fallbackCount: matchedResult.fallbackCount,
    adjustedCount,
    restedQuietTicks,
    hasAudio: Boolean(options.audioBuffer),
    dominantStyleLabel: styleLabels[dominantSongStyle],
    sectionStyleCounts,
  });

  return {
    notes: mergedNotes,
    keyCount,
    osuText,
    filename,
    processLogs,
    stats: {
      totalNotes,
      tapCount,
      holdCount,
      holdRatio,
      avgNps,
      peakNps,
      durationSec,
      columnCounts,
      divisorCounts,
      matchedPatternGroups: matchedResult.matchedCount,
      fallbackPatternGroups: matchedResult.fallbackCount,
      moddingAdjusted: adjustedCount,
      restedQuietTicks,
      dominantSongStyle: styleLabels[dominantSongStyle],
      sectionStyleCounts,
    },
    recommendations,
  };
}

function buildGenerationRecommendations(
  params: GeneratingParams,
  metrics: {
    totalNotes: number;
    holdRatio: number;
    avgNps: number;
    peakNps: number;
    columnCounts: number[];
    matchedCount: number;
    fallbackCount: number;
    adjustedCount: number;
    restedQuietTicks: number;
    hasAudio: boolean;
    dominantStyleLabel: string;
    sectionStyleCounts: {
      stream: number;
      jack: number;
      ln: number;
      vocal_solo: number;
      balanced: number;
      quiet: number;
    };
  },
): string[] {
  const recs: string[] = [];

  if (!metrics.hasAudio) {
    recs.push(
      'Audio file is not linked yet — upload the .mp3/.ogg track so the generator can scan the full waveform, skip quiet vocal/instrument rests, keep vocal-only passages natural, and adapt across all osu!mania patterns.',
    );
  } else {
    recs.push(
      `Detected song profile: ${metrics.dominantStyleLabel} (${metrics.sectionStyleCounts.stream} stream/tech, ${metrics.sectionStyleCounts.jack} jack/chordjack, ${metrics.sectionStyleCounts.ln} vocal-LN, ${metrics.sectionStyleCounts.vocal_solo} solo-vocal, and ${metrics.sectionStyleCounts.quiet} quiet sections; ${metrics.restedQuietTicks} quiet or over-busy vocal ticks trimmed).`,
    );
  }

  if (params.mania_key_count <= 5 && params.key_fix !== 0) {
    recs.push(
      `Per mania_Mapmaking.ipynb ("should be set to 0 for low key count"), for ${params.mania_key_count}K try key_fix = 0 (Inactive) if you want denser natural jacks, or keep Auto style so jack sections stay intact while streams stay clean.`,
    );
  } else if (params.mania_key_count >= 6 && params.key_fix === 0) {
    recs.push(
      `For High-Key mode (${params.mania_key_count}K), enabling key_fix = 3 (Divert) is recommended so stream sections stay smooth across adjacent lanes.`,
    );
  }

  if (metrics.peakNps > 20) {
    recs.push(
      `Peak NPS is quite high (${metrics.peakNps} notes/s). If drops feel too dense, lower note_density from ${params.note_density} to 0.45–0.55.`,
    );
  } else if (metrics.avgNps < 2.5 && metrics.totalNotes > 0) {
    recs.push(
      `Average NPS is light (${metrics.avgNps.toFixed(1)} notes/s). If soft passages feel too sparse, lower vocal_restraint (${(params.vocal_restraint ?? 0.75).toFixed(2)}) or silence_gate (${params.silence_gate.toFixed(2)}).`,
    );
  }

  if (metrics.holdRatio > 0.55) {
    recs.push(
      `Long Notes make up ${(metrics.holdRatio * 100).toFixed(0)}% of the chart. Lower hold_favor (${params.hold_favor}) toward 0.0 or reduce hold_max_ticks for snappier tap emphasis.`,
    );
  } else if (metrics.holdRatio < 0.05 && params.hold_favor > 0.2) {
    recs.push(
      `Long Notes are only ${(metrics.holdRatio * 100).toFixed(0)}% of the chart. Raise hold_favor to 0.6–0.8 to let vocal sustains hold longer.`,
    );
  }

  if (metrics.fallbackCount > metrics.matchedCount) {
    recs.push(
      `Many pattern groups used synthesized archetypes (${metrics.fallbackCount} of ${metrics.matchedCount + metrics.fallbackCount}). Ensure hold_min_return = 1 and a key count in 4K–10K.`,
    );
  }

  return recs;
}
