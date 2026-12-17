import express, { type Request, type Response } from 'express';
import fs from 'fs';
import path from 'path';
import { fileURLToPath } from 'url';
import JSZip from 'jszip';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const V7_DIR = path.join(__dirname, 'v7.0');
const MODELS_DIR = path.join(V7_DIR, 'models');
const PATTERN_NPZ_PATH = path.join(MODELS_DIR, 'mania_pattern', 'mania_pattern_dataset.npz');

import {
  type ManiaSectionStyle,
  extractLastMask,
  scoreDatasetPatternForStyle,
  synthesizeManiaArchetypeGroup,
} from './src/utils/maniaPatternVocabulary.ts';

interface NpyArray {
  descr: string;
  shape: number[];
  data: Int32Array | Float64Array | Float32Array;
}

type SectionStyle = ManiaSectionStyle;

interface KeyPatternDataset {
  keyCount: number;
  count: number;
  metronomeLength: number;
  availNoteBegin: Int32Array;
  availNoteEnd: Int32Array;
  availHold: Int32Array;
  patternNoteBegin: Int32Array;
  patternNoteEnd: Int32Array;
  jackScores: Float32Array;
  streamScores: Float32Array;
  avgChordSizes: Float32Array;
}

interface ParsedManiaMap {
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
}

function parseNpyBuffer(buf: Uint8Array): NpyArray {
  const magic = String.fromCharCode(...buf.slice(0, 6));
  if (magic !== '\x93NUMPY') {
    throw new Error('Invalid NPY header');
  }
  const major = buf[6];
  let headerLen = 0;
  let offset = 0;
  if (major === 1) {
    headerLen = buf[8] | (buf[9] << 8);
    offset = 10;
  } else {
    headerLen = (buf[8] | (buf[9] << 8) | (buf[10] << 16) | (buf[11] << 24)) >>> 0;
    offset = 12;
  }

  const headerText = new TextDecoder('latin1').decode(buf.slice(offset, offset + headerLen));
  const descrMatch = headerText.match(/'descr'\s*:\s*'([^']+)'/);
  const shapeMatch = headerText.match(/'shape'\s*:\s*\(([^)]*)\)/);

  const descr = descrMatch ? descrMatch[1] : '<i4';
  const shapeRaw = shapeMatch ? shapeMatch[1] : '0';
  const shape = shapeRaw
    .split(',')
    .map((s) => s.trim())
    .filter((s) => s.length > 0)
    .map((s) => parseInt(s, 10));

  const dataStart = offset + headerLen;
  const rawSlice = buf.buffer.slice(buf.byteOffset + dataStart, buf.byteOffset + buf.byteLength);

  if (descr === '<i4' || descr === '|i4') {
    return { descr, shape, data: new Int32Array(rawSlice) };
  }
  if (descr === '<f4') {
    return { descr, shape, data: new Float32Array(rawSlice) };
  }
  return { descr, shape, data: new Float64Array(rawSlice) };
}

let cachedPatternDataset: Map<number, KeyPatternDataset> | null = null;
let cachedPatternStats: Record<string, number> | null = null;

async function loadPatternDatasetCache(): Promise<{
  byKey: Map<number, KeyPatternDataset>;
  stats: Record<string, number>;
}> {
  if (cachedPatternDataset && cachedPatternStats) {
    return { byKey: cachedPatternDataset, stats: cachedPatternStats };
  }

  const byKey = new Map<number, KeyPatternDataset>();
  const stats: Record<string, number> = {};

  if (!fs.existsSync(PATTERN_NPZ_PATH)) {
    cachedPatternDataset = byKey;
    cachedPatternStats = stats;
    return { byKey, stats };
  }

  const npzBytes = fs.readFileSync(PATTERN_NPZ_PATH);
  const zip = await JSZip.loadAsync(npzBytes);

  for (let k = 1; k <= 18; k++) {
    const fBegin = zip.file(`${k}k_avail_note_begin.npy`);
    const fEnd = zip.file(`${k}k_avail_note_end.npy`);
    const fHold = zip.file(`${k}k_avail_hold.npy`);
    const fPatBegin = zip.file(`${k}k_pattern_note_begin.npy`);
    const fPatEnd = zip.file(`${k}k_pattern_note_end.npy`);

    if (!fBegin || !fEnd || !fHold || !fPatBegin || !fPatEnd) continue;

    const arrBegin = parseNpyBuffer(await fBegin.async('uint8array'));
    const count = arrBegin.shape[0] || 0;
    stats[`${k}K`] = count;

    if (count === 0) continue;

    const arrEnd = parseNpyBuffer(await fEnd.async('uint8array'));
    const arrHold = parseNpyBuffer(await fHold.async('uint8array'));
    const arrPatBegin = parseNpyBuffer(await fPatBegin.async('uint8array'));
    const arrPatEnd = parseNpyBuffer(await fPatEnd.async('uint8array'));

    const metronomeLength = arrPatBegin.shape[1] || 16;
    const patBegin = Int32Array.from(arrPatBegin.data);
    const patEnd = Int32Array.from(arrPatEnd.data);

    const jackScores = new Float32Array(count);
    const streamScores = new Float32Array(count);
    const avgChordSizes = new Float32Array(count);

    for (let idx = 0; idx < count; idx++) {
      const base = idx * metronomeLength * k;
      let prevRowMask = 0;
      let activeRows = 0;
      let totalNotes = 0;
      let sameColHits = 0;
      let alternations = 0;

      for (let t = 0; t < metronomeLength; t++) {
        let rowMask = 0;
        let rowNotes = 0;
        const rowBase = base + t * k;
        for (let c = 0; c < k; c++) {
          if (patBegin[rowBase + c]) {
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

      jackScores[idx] = Math.min(1, jackRatio * 1.4 + (avgChord >= 1.8 ? 0.35 : 0));
      streamScores[idx] = Math.max(
        0,
        altRatio * (1 - Math.min(1, jackRatio * 1.5)) - Math.max(0, avgChord - 2.1) * 0.25,
      );
      avgChordSizes[idx] = avgChord;
    }

    byKey.set(k, {
      keyCount: k,
      count,
      metronomeLength,
      availNoteBegin: Int32Array.from(arrBegin.data),
      availNoteEnd: Int32Array.from(arrEnd.data),
      availHold: Int32Array.from(arrHold.data),
      patternNoteBegin: patBegin,
      patternNoteEnd: patEnd,
      jackScores,
      streamScores,
      avgChordSizes,
    });
  }

  cachedPatternDataset = byKey;
  cachedPatternStats = stats;
  return { byKey, stats };
}

function arrayToFlags(arr: number[]): number {
  let mask = 0;
  for (let i = 0; i < arr.length; i++) {
    if (arr[i]) {
      mask += Math.pow(2, i);
    }
  }
  return mask;
}

function bitwiseContains(container: number, item: number): boolean {
  return ((~container) & item) === 0;
}

function buildPermutation(keyCount: number, mode: number): number[] {
  let indices = Array.from({ length: keyCount }, (_, i) => i);
  if (mode === 1) {
    for (let i = indices.length - 1; i > 0; i--) {
      const j = Math.floor(Math.random() * (i + 1));
      [indices[i], indices[j]] = [indices[j], indices[i]];
    }
  } else if (mode === 2) {
    if (Math.random() < 0.5) indices = indices.reverse();
  } else if (mode === 3) {
    const shift = Math.floor(Math.random() * keyCount);
    indices = indices.map((_, idx) => (idx - shift + keyCount) % keyCount);
  } else if (mode === 4) {
    const shift = Math.floor(Math.random() * keyCount);
    indices = indices.map((_, idx) => (idx - shift + keyCount) % keyCount);
    if (Math.random() < 0.5) indices = indices.reverse();
  }
  return indices;
}

function rotateColumns(
  beginMat: number[][],
  endMat: number[][],
  keyCount: number,
  mode: number,
  style: SectionStyle = 'balanced',
  prevLastMask = 0,
  improvisation = 0.7,
): { beginMat: number[][]; endMat: number[][] } {
  if (mode === 0) return { beginMat, endMat };

  const firstActiveRow = beginMat.find((r) => r.some((v) => v === 1));
  if (!firstActiveRow || prevLastMask === 0 || improvisation < 0.15) {
    const indices = buildPermutation(keyCount, mode);
    return {
      beginMat: beginMat.map((row) => indices.map((col) => row[col] ?? 0)),
      endMat: endMat.map((row) => indices.map((col) => row[col] ?? 0)),
    };
  }

  let bestIndices = buildPermutation(keyCount, mode);
  let bestScore = -Infinity;
  const trials = mode === 2 ? 3 : 6;

  const isFlowStyle =
    style === 'stream' ||
    style === 'jumpstream' ||
    style === 'handstream' ||
    style === 'trill' ||
    style === 'technical' ||
    style === 'ln' ||
    style === 'vocal_solo';

  for (let t = 0; t < trials; t++) {
    const perm = buildPermutation(keyCount, mode);
    let firstMask = 0;
    for (let c = 0; c < keyCount; c++) {
      if (firstActiveRow[perm[c]]) firstMask |= 1 << c;
    }
    const overlap = firstMask & prevLastMask;
    let overlapCount = 0;
    let tmp = overlap;
    while (tmp) {
      overlapCount += tmp & 1;
      tmp >>>= 1;
    }

    let score = Math.random() * 0.35;
    if (isFlowStyle) {
      // Smooth transitions across 16-tick bar boundaries without accidental jacks
      score -= overlapCount * 2.0;
    } else if (style === 'jack' || style === 'chordjack') {
      // Subtle anchor continuity allowed for jack / chordjack sections
      score += overlapCount > 0 ? 0.6 : 0;
    }
    if (score > bestScore) {
      bestScore = score;
      bestIndices = perm;
    }
  }

  return {
    beginMat: beginMat.map((row) => bestIndices.map((col) => row[col] ?? 0)),
    endMat: endMat.map((row) => bestIndices.map((col) => row[col] ?? 0)),
  };
}

function parseOsuFileServer(filePath: string, songsRoot: string): ParsedManiaMap | null {
  const content = fs.readFileSync(filePath, 'utf8');
  const lines = content.split(/\r?\n/);

  let section = '';
  let mode = 0;
  let artist = '';
  let artistUnicode = '';
  let title = '';
  let titleUnicode = '';
  let creator = '';
  let version = '';
  let source = '';
  let tags = '';
  let audioFilename = '';
  let hpDrain = 5;
  let circleSize = 4;
  let overallDifficulty = 5;
  let approachRate = 5;
  let sliderVelocity = 1.4;
  let firstBpm = 120;
  let hasUninheritedBpm = false;

  let nCircles = 0;
  let nHolds = 0;
  let firstObjTime = Infinity;
  let lastObjTime = 0;

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (!line || line.startsWith('//')) continue;
    if (line.startsWith('[')) {
      section = line.toLowerCase();
      continue;
    }

    if (section === '[general]') {
      const idx = line.indexOf(':');
      if (idx > -1) {
        const key = line.slice(0, idx).trim().toLowerCase();
        const val = line.slice(idx + 1).trim();
        if (key === 'mode') mode = parseInt(val, 10) || 0;
        else if (key === 'audiofilename') audioFilename = val;
      }
    } else if (section === '[metadata]') {
      const idx = line.indexOf(':');
      if (idx > -1) {
        const key = line.slice(0, idx).trim().toLowerCase();
        const val = line.slice(idx + 1).trim();
        if (key === 'artist') artist = val;
        else if (key === 'artistunicode') artistUnicode = val;
        else if (key === 'title') title = val;
        else if (key === 'titleunicode') titleUnicode = val;
        else if (key === 'creator') creator = val;
        else if (key === 'version') version = val;
        else if (key === 'source') source = val;
        else if (key === 'tags') tags = val;
      }
    } else if (section === '[difficulty]') {
      const idx = line.indexOf(':');
      if (idx > -1) {
        const key = line.slice(0, idx).trim().toLowerCase();
        const val = parseFloat(line.slice(idx + 1).trim());
        if (key === 'hpdrainrate') hpDrain = val;
        else if (key === 'circlesize') circleSize = val;
        else if (key === 'overalldifficulty') overallDifficulty = val;
        else if (key === 'approachrate') approachRate = val;
        else if (key === 'slidermultiplier') sliderVelocity = val;
      }
    } else if (section === '[timingpoints]') {
      const parts = line.split(',');
      if (parts.length >= 2) {
        const msPerBeat = parseFloat(parts[1]);
        const uninherited = parts.length >= 7 ? parseInt(parts[6], 10) === 1 : msPerBeat > 0;
        if (!hasUninheritedBpm && msPerBeat > 0 && uninherited) {
          firstBpm = Math.round((60000 / msPerBeat) * 100) / 100;
          hasUninheritedBpm = true;
        }
      }
    } else if (section === '[hitobjects]') {
      const parts = line.split(',');
      if (parts.length >= 4) {
        const time = parseInt(parts[2], 10) || 0;
        const type = parseInt(parts[3], 10) || 0;
        if (time < firstObjTime) firstObjTime = time;
        let endTime = time;
        if ((type & 128) > 0) {
          nHolds++;
          const holdParts = (parts[5] || '').split(':');
          endTime = Math.max(time, parseInt(holdParts[0], 10) || time);
        } else {
          nCircles++;
        }
        if (endTime > lastObjTime) lastObjTime = endTime;
      }
    }
  }

  // Strictly focus on osu!mania (Mode === 3)
  if (mode !== 3) return null;

  const keyCount = Math.max(1, Math.min(18, Math.round(circleSize)));
  const nObjects = nCircles + nHolds;
  const drainTime =
    nObjects > 0 && Number.isFinite(firstObjTime)
      ? Math.max(1, Math.round((lastObjTime - firstObjTime) / 1000))
      : 0;

  return {
    id: filePath,
    artist_name: artist || 'Unknown Artist',
    artist_name_unicode: artistUnicode || artist || 'Unknown Artist',
    song_title: title || path.basename(filePath, '.osu'),
    song_title_unicode: titleUnicode || title || path.basename(filePath, '.osu'),
    creator_name: creator || 'Unknown',
    difficulty: version || 'Normal',
    osu_file_name: path.basename(filePath),
    folder_name: path.relative(songsRoot, path.dirname(filePath)) || path.basename(path.dirname(filePath)),
    full_path: filePath,
    mode,
    key_count: keyCount,
    n_hitcircles: nCircles,
    n_holds: nHolds,
    n_objects: nObjects,
    bpm: firstBpm,
    approach_rate: approachRate,
    circle_size: circleSize,
    hp_drain: hpDrain,
    overall_difficulty: overallDifficulty,
    slider_velocity: sliderVelocity,
    drain_time: drainTime,
    total_time: lastObjTime,
    audio_filename: audioFilename,
    song_source: source,
    song_tags: tags,
  };
}

function readMapListLines(filePath: string): string[] {
  if (!fs.existsSync(filePath)) return [];
  return fs
    .readFileSync(filePath, 'utf8')
    .split(/\r?\n/)
    .map((l) => l.trim())
    .filter((l) => l.length > 0 && !l.startsWith('#'));
}

async function createServer() {
  const app = express();
  app.use(express.json({ limit: '50mb' }));

  app.get('/api/health', (_req: Request, res: Response) => {
    res.json({ ok: true, mode: 'osu!mania' });
  });

  app.get('/api/presets', async (_req: Request, res: Response) => {
    try {
      const { stats } = await loadPatternDatasetCache();
      const lowkeyMaps = readMapListLines(path.join(MODELS_DIR, 'mania_lowkey', 'maps.txt'));
      const highkeyMaps = readMapListLines(path.join(MODELS_DIR, 'mania_highkey', 'maps.txt'));
      const patternMaps = readMapListLines(path.join(MODELS_DIR, 'mania_pattern', 'maps.txt'));

      const lowkeyModelPath = path.join(MODELS_DIR, 'mania_lowkey', 'rhythm_model');
      const highkeyModelPath = path.join(MODELS_DIR, 'mania_highkey', 'rhythm_model');

      res.json({
        rhythmModels: [
          {
            id: 'mania_lowkey',
            name: 'osu!mania Low-Key (4K–5K)',
            description: 'Built-in v7.0 rhythm model trained on 198 4K and 5K beatmaps.',
            keyRange: '4K – 5K',
            mapCount: lowkeyMaps.length,
            sampleMaps: lowkeyMaps.slice(0, 12),
            fileSizeBytes: fs.existsSync(lowkeyModelPath) ? fs.statSync(lowkeyModelPath).size : 0,
            defaultParams: {
              divisor: 4,
              note_density: 0.65,
              hold_favor: 0.25,
              hold_max_ticks: 8,
              hold_min_return: 1,
              rotate_mode: 4,
              key_fix: 0,
            },
          },
          {
            id: 'mania_highkey',
            name: 'osu!mania High-Key (6K–10K)',
            description: 'Built-in v7.0 rhythm model trained on 188 6K to 10K beatmaps.',
            keyRange: '6K – 10K',
            mapCount: highkeyMaps.length,
            sampleMaps: highkeyMaps.slice(0, 12),
            fileSizeBytes: fs.existsSync(highkeyModelPath) ? fs.statSync(highkeyModelPath).size : 0,
            defaultParams: {
              divisor: 4,
              note_density: 0.7,
              hold_favor: 0.5,
              hold_max_ticks: 8,
              hold_min_return: 1,
              rotate_mode: 4,
              key_fix: 3,
            },
          },
        ],
        patternDataset: {
          id: 'mania_pattern',
          name: 'v7.0 Mania Pattern Dataset',
          mapCount: patternMaps.length,
          sampleMaps: patternMaps.slice(0, 15),
          keyCounts: stats,
          fileSizeBytes: fs.existsSync(PATTERN_NPZ_PATH) ? fs.statSync(PATTERN_NPZ_PATH).size : 0,
        },
      });
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  app.post('/api/pattern-match', async (req: Request, res: Response) => {
    try {
      const rawBody = (req.body || {}) as {
        keyCount?: number;
        groups?: Array<{
          bGroup?: number[];
          eGroup?: number[];
          hGroup?: number[];
          style?: SectionStyle;
          energy?: number;
        }>;
        holdMinReturn?: number;
        rotateMode?: number;
        improvisation?: number;
      };
      const keyCount = Math.max(1, Math.min(18, Math.round(Number(rawBody.keyCount) || 4)));
      const groups = Array.isArray(rawBody.groups) ? rawBody.groups : [];
      const holdMinReturn = Math.max(1, Number(rawBody.holdMinReturn) || 1);
      const rotateMode = Math.max(0, Math.min(4, Math.round(Number(rawBody.rotateMode) ?? 4)));
      const improvisation = Math.max(0, Math.min(1, Number(rawBody.improvisation ?? 0.7)));

      const { byKey } = await loadPatternDatasetCache();
      const keyData = byKey.get(keyCount);

      let matchedCount = 0;
      let fallbackCount = 0;
      const matchedGroups: Array<{ beginMat: number[][]; endMat: number[][] }> = [];
      let prevLastMask = 0;
      let prevChosenIdx = -1;

      for (let gIdx = 0; gIdx < groups.length; gIdx++) {
        const g = groups[gIdx];
        const bGroup = Array.isArray(g?.bGroup) ? g.bGroup : [];
        const eGroup = Array.isArray(g?.eGroup) ? g.eGroup : [];
        const hGroup = Array.isArray(g?.hGroup) ? g.hGroup : [];
        const groupStyle: SectionStyle = g?.style || 'balanced';
        const groupEnergy = Math.max(0, Math.min(1, Number(g?.energy ?? 0.6)));
        const inputLen = bGroup.length;
        const noteIndices = bGroup.reduce<number[]>((acc, v, idx) => (v === 1 ? [...acc, idx] : acc), []);
        const endIndices = eGroup.reduce<number[]>((acc, v, idx) => (v === 1 ? [...acc, idx] : acc), []);
        const holdIndices = hGroup.reduce<number[]>((acc, v, idx) => (v === 1 ? [...acc, idx] : acc), []);

        if (noteIndices.length === 0) {
          const emptyMat = Array.from({ length: inputLen }, () => Array(keyCount).fill(0));
          matchedGroups.push({ beginMat: emptyMat, endMat: emptyMat });
          matchedCount++;
          prevLastMask = 0;
          continue;
        }

        // Vocal-only / quiet sections always use clean 1-key vocal melody (never dense dataset chords)
        if (groupStyle === 'vocal_solo' || groupStyle === 'quiet') {
          const soloGroup = synthesizeManiaArchetypeGroup({
            keyCount,
            bGroup,
            eGroup,
            hGroup,
            style: groupStyle,
            energy: groupEnergy,
            prevLastMask,
            groupIndex: gIdx,
          });
          matchedGroups.push({ beginMat: soloGroup.beginMat, endMat: soloGroup.endMat });
          matchedCount++;
          prevLastMask = extractLastMask(soloGroup.beginMat, keyCount);
          continue;
        }

        if (!keyData || keyData.count === 0) {
          const arch = synthesizeManiaArchetypeGroup({
            keyCount,
            bGroup,
            eGroup,
            hGroup,
            style: groupStyle,
            energy: groupEnergy,
            prevLastMask,
            groupIndex: gIdx,
          });
          matchedGroups.push({ beginMat: arch.beginMat, endMat: arch.endMat });
          fallbackCount++;
          prevLastMask = extractLastMask(arch.beginMat, keyCount);
          continue;
        }

        const reqBeginMask = arrayToFlags(bGroup);
        const reqEndMask = arrayToFlags(eGroup);
        const reqHoldMask = arrayToFlags(hGroup);

        const stage1: number[] = [];
        for (let idx = 0; idx < keyData.count; idx++) {
          if (bitwiseContains(keyData.availNoteBegin[idx], reqBeginMask)) {
            stage1.push(idx);
          }
        }

        let candidates = stage1;
        if (candidates.length > 0 && endIndices.length > 0) {
          const stage2 = candidates.filter((idx) =>
            bitwiseContains(keyData.availNoteEnd[idx], reqEndMask),
          );
          if (stage2.length > 0) {
            candidates = stage2;
          }
        }

        if (candidates.length > 0 && holdIndices.length > 0) {
          const stage3 = candidates.filter((idx) =>
            bitwiseContains(keyData.availHold[idx], reqHoldMask),
          );
          if (stage3.length >= Math.max(1, holdMinReturn)) {
            candidates = stage3;
          }
        }

        if (candidates.length === 0) {
          const arch = synthesizeManiaArchetypeGroup({
            keyCount,
            bGroup,
            eGroup,
            hGroup,
            style: groupStyle,
            energy: groupEnergy,
            prevLastMask,
            groupIndex: gIdx,
          });
          matchedGroups.push({ beginMat: arch.beginMat, endMat: arch.endMat });
          fallbackCount++;
          prevLastMask = extractLastMask(arch.beginMat, keyCount);
          continue;
        }

        // Blend v7.0 real patterns with full osu!mania archetypes (stairs, trill, split_trill, jumpstream, handstream, runningman, chordjack, bracket)
        const archetypeBlendProb =
          groupStyle === 'balanced' ? improvisation * 0.25 : improvisation * 0.42;
        if (improvisation >= 0.35 && Math.random() < archetypeBlendProb) {
          const arch = synthesizeManiaArchetypeGroup({
            keyCount,
            bGroup,
            eGroup,
            hGroup,
            style: groupStyle,
            energy: groupEnergy,
            prevLastMask,
            groupIndex: gIdx,
          });
          matchedGroups.push({ beginMat: arch.beginMat, endMat: arch.endMat });
          matchedCount++;
          prevLastMask = extractLastMask(arch.beginMat, keyCount);
          continue;
        }

        // Style-aware selection with organic improvisation pool
        let chosenIdx = candidates[Math.floor(Math.random() * candidates.length)];
        if (candidates.length > 1) {
          const sampleSize = Math.min(candidates.length, 96);
          const sampled: Array<{ idx: number; score: number }> = [];
          for (let s = 0; s < sampleSize; s++) {
            const idx =
              candidates.length <= 96
                ? candidates[s]
                : candidates[Math.floor(Math.random() * candidates.length)];
            let score = scoreDatasetPatternForStyle(
              keyData.jackScores[idx],
              keyData.streamScores[idx],
              keyData.avgChordSizes[idx],
              groupStyle,
              groupEnergy,
            );
            if (idx === prevChosenIdx) score -= 0.75;
            sampled.push({ idx, score });
          }
          sampled.sort((a, b) => b.score - a.score);
          const topFrac = 0.1 + improvisation * 0.25;
          const poolSize = Math.max(1, Math.min(sampled.length, Math.round(sampled.length * topFrac)));
          chosenIdx = sampled[Math.floor(Math.random() * poolSize)].idx;
        }
        prevChosenIdx = chosenIdx;

        const mLen = keyData.metronomeLength;
        const baseOffset = chosenIdx * mLen * keyCount;

        const beginSet = new Set(noteIndices);
        const endSet = new Set(endIndices);

        const beginMat: number[][] = [];
        const endMat: number[][] = [];

        for (let t = 0; t < inputLen; t++) {
          const bRow: number[] = [];
          const eRow: number[] = [];
          for (let c = 0; c < keyCount; c++) {
            if (t < mLen) {
              const bVal = keyData.patternNoteBegin[baseOffset + t * keyCount + c] ?? 0;
              const eVal = keyData.patternNoteEnd[baseOffset + t * keyCount + c] ?? 0;
              const outB = beginSet.has(t) ? bVal : 0;
              const outE =
                bVal === 1 ? (beginSet.has(t) ? eVal : 0) : endSet.has(t) ? eVal : 0;
              bRow.push(outB);
              eRow.push(outE);
            } else {
              bRow.push(0);
              eRow.push(0);
            }
          }
          beginMat.push(bRow);
          endMat.push(eRow);
        }

        const rotated = rotateColumns(
          beginMat,
          endMat,
          keyCount,
          rotateMode,
          groupStyle,
          prevLastMask,
          improvisation,
        );
        matchedGroups.push(rotated);
        matchedCount++;
        prevLastMask = extractLastMask(rotated.beginMat, keyCount);
      }

      res.json({
        matchedGroups,
        matchedCount,
        fallbackCount,
        totalGroups: groups.length,
        datasetSizeForKey: keyData ? keyData.count : 0,
      });
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  app.post('/api/scan-folder', (req: Request, res: Response) => {
    try {
      const requestedPath =
        (req.body && typeof req.body.folderPath === 'string' && req.body.folderPath.trim()) ||
        process.env.OSU_SONGS_PATH ||
        path.join(V7_DIR, 'Songs');

      if (!fs.existsSync(requestedPath)) {
        res.status(404).json({
          error: `Folder not found on server: ${requestedPath}`,
          path: requestedPath,
          maps: [],
        });
        return;
      }

      const maps: ParsedManiaMap[] = [];
      let scannedTotal = 0;

      const walk = (dir: string, depth: number) => {
        if (depth > 3) return;
        const entries = fs.readdirSync(dir, { withFileTypes: true });
        for (const entry of entries) {
          const full = path.join(dir, entry.name);
          if (entry.isDirectory()) {
            walk(full, depth + 1);
          } else if (entry.isFile() && entry.name.toLowerCase().endsWith('.osu')) {
            scannedTotal++;
            try {
              const parsed = parseOsuFileServer(full, requestedPath);
              if (parsed) maps.push(parsed);
            } catch {
              // skip malformed osu file
            }
          }
        }
      };

      walk(requestedPath, 0);

      res.json({
        path: requestedPath,
        scannedTotal,
        maniaCount: maps.length,
        maps,
      });
    } catch (err) {
      res.status(500).json({ error: (err as Error).message });
    }
  });

  app.get('/api/maplist', (_req: Request, res: Response) => {
    const maplistPath = path.join(V7_DIR, 'maplist.txt');
    const contents = fs.existsSync(maplistPath) ? fs.readFileSync(maplistPath, 'utf8') : '';
    res.json({ path: maplistPath, contents });
  });

  app.post('/api/maplist/save', (req: Request, res: Response) => {
    try {
      const contents = typeof req.body?.contents === 'string' ? req.body.contents : '';
      const maplistPath = path.join(V7_DIR, 'maplist.txt');
      fs.writeFileSync(maplistPath, contents, 'utf8');
      res.json({ ok: true, path: maplistPath, lines: contents.split(/\r?\n/).filter(Boolean).length });
    } catch (err) {
      res.status(500).json({ ok: false, error: (err as Error).message });
    }
  });

  app.get('/api/models/download/:preset', (req: Request, res: Response) => {
    const preset = req.params.preset;
    let filePath = '';
    let downloadName = '';

    if (preset === 'mania_lowkey') {
      filePath = path.join(MODELS_DIR, 'mania_lowkey', 'rhythm_model');
      downloadName = 'mania_lowkey_rhythm_model.h5';
    } else if (preset === 'mania_highkey') {
      filePath = path.join(MODELS_DIR, 'mania_highkey', 'rhythm_model');
      downloadName = 'mania_highkey_rhythm_model.h5';
    } else if (preset === 'mania_pattern') {
      filePath = PATTERN_NPZ_PATH;
      downloadName = 'mania_pattern_dataset.npz';
    } else {
      res.status(404).json({ error: 'Model preset not found.' });
      return;
    }

    if (!fs.existsSync(filePath)) {
      res.status(404).json({ error: 'Model file does not exist on disk.' });
      return;
    }

    res.download(filePath, downloadName);
  });

  if (process.env.NODE_ENV !== 'production') {
    const { createServer: createViteServer } = await import('vite');
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.join(__dirname, 'dist');
    app.use(express.static(distDir));
    app.use((_req: Request, res: Response) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  const port = Number(process.env.PORT) || 3000;
  app.listen(port, '0.0.0.0', () => {
    console.log(`osumapper Mania Studio listening on http://0.0.0.0:${port}`);
  });
}

createServer().catch((err) => {
  console.error('Failed to start server:', err);
  process.exit(1);
});
