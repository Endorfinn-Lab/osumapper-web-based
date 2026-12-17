export type ManiaSectionStyle =
  | 'quiet'
  | 'vocal_solo'
  | 'jack'
  | 'chordjack'
  | 'stream'
  | 'jumpstream'
  | 'handstream'
  | 'trill'
  | 'technical'
  | 'ln'
  | 'balanced';

export type ManiaArchetypeName =
  | 'vocal_melody'
  | 'stairs'
  | 'trill'
  | 'split_trill'
  | 'stream'
  | 'jumpstream'
  | 'handstream'
  | 'runningman'
  | 'chordjack'
  | 'technical_bracket'
  | 'ln_hybrid';

export function scoreDatasetPatternForStyle(
  jack: number,
  stream: number,
  avgChord: number,
  style: ManiaSectionStyle,
  energy: number,
): number {
  switch (style) {
    case 'vocal_solo':
    case 'quiet':
      return -avgChord * 1.4 - jack * 0.9 + (avgChord <= 1.1 ? 0.6 : -0.6);
    case 'stream':
      return stream * 2.2 - jack * 1.7 + (avgChord <= 1.55 ? 0.45 : -0.4);
    case 'trill':
      return stream * 1.8 - jack * 1.5 + (avgChord <= 1.35 ? 0.5 : -0.4);
    case 'jumpstream':
      return stream * 1.5 - jack * 1.1 + (avgChord >= 1.25 && avgChord <= 2.1 ? 0.65 : -0.3);
    case 'handstream':
      return stream * 1.3 - jack * 0.8 + (avgChord >= 1.6 && avgChord <= 2.7 ? 0.7 : -0.25);
    case 'jack':
      return jack * 2.2 + (avgChord >= 1.25 && avgChord <= 2.2 ? 0.45 : -0.1) - stream * 0.4;
    case 'chordjack':
      return jack * 2.0 + (avgChord >= 1.85 ? 0.85 : -0.3) - stream * 0.5;
    case 'technical':
      return stream * 1.2 + (avgChord >= 1.2 && avgChord <= 2.1 ? 0.35 : 0) - Math.abs(jack - 0.25) * 0.8;
    case 'ln':
      return (avgChord <= 1.75 ? 0.45 : -0.3) + stream * 0.6 - jack * 0.7;
    case 'balanced':
    default: {
      const targetChord = 1.0 + energy * 0.85;
      return -Math.abs(avgChord - targetChord) * 0.55 + stream * 0.35;
    }
  }
}

function maskToCols(mask: number, keyCount: number): number[] {
  const cols: number[] = [];
  for (let c = 0; c < keyCount; c++) {
    if (mask & (1 << c)) cols.push(c);
  }
  return cols;
}

function colsToMask(cols: number[]): number {
  let m = 0;
  for (const c of cols) m |= 1 << c;
  return m;
}

function pickColsExcluding(
  keyCount: number,
  count: number,
  excluded: Set<number>,
  preferSpread = true,
): number[] {
  const pool = Array.from({ length: keyCount }, (_, i) => i).filter((c) => !excluded.has(c));
  const fallbackPool = Array.from({ length: keyCount }, (_, i) => i);
  const src = pool.length >= count ? pool : fallbackPool;

  const picked: number[] = [];
  const remaining = [...src];

  while (picked.length < count && remaining.length > 0) {
    if (preferSpread && picked.length === 1 && remaining.length > 1) {
      // Encourage two-hand spacing when picking 2+ keys
      const first = picked[0];
      const farIdx = remaining.reduce(
        (best, c, idx) => (Math.abs(c - first) > Math.abs(remaining[best] - first) ? idx : best),
        0,
      );
      if (Math.random() < 0.7) {
        picked.push(remaining.splice(farIdx, 1)[0]);
        continue;
      }
    }
    const idx = Math.floor(Math.random() * remaining.length);
    picked.push(remaining.splice(idx, 1)[0]);
  }
  return picked.sort((a, b) => a - b);
}

/**
 * Full osu!mania pattern vocabulary synthesizer covering:
 * - Solo Vocal Melody / Gentle LN (1-key non-overcharted)
 * - Stairs / Rolls
 * - Trills & Split Trills
 * - Single Streams
 * - Jumpstreams
 * - Handstreams
 * - Runningman / Minijacks
 * - Chordjacks
 * - Technical Brackets & Broken Stairs
 * - LN Hybrid
 */
export function synthesizeManiaArchetypeGroup(params: {
  keyCount: number;
  bGroup: number[];
  eGroup: number[];
  hGroup: number[];
  style: ManiaSectionStyle;
  energy: number;
  prevLastMask: number;
  groupIndex: number;
}): { beginMat: number[][]; endMat: number[][]; archetype: ManiaArchetypeName } {
  const { keyCount, bGroup, eGroup, hGroup, style, energy, prevLastMask, groupIndex } = params;
  const len = bGroup.length;
  const beginMat: number[][] = Array.from({ length: len }, () => Array(keyCount).fill(0));
  const endMat: number[][] = Array.from({ length: len }, () => Array(keyCount).fill(0));

  const pickArchetype = (): ManiaArchetypeName => {
    switch (style) {
      case 'vocal_solo':
      case 'quiet':
        return 'vocal_melody';
      case 'trill':
        return keyCount >= 4 && Math.random() < 0.5 ? 'split_trill' : 'trill';
      case 'stream': {
        const pool: ManiaArchetypeName[] = ['stream', 'stairs', 'trill', 'split_trill'];
        return pool[(groupIndex + Math.floor(Math.random() * pool.length)) % pool.length];
      }
      case 'jumpstream':
        return Math.random() < 0.72 ? 'jumpstream' : 'stairs';
      case 'handstream':
        return keyCount >= 4 && Math.random() < 0.75 ? 'handstream' : 'jumpstream';
      case 'jack':
        return Math.random() < 0.55 ? 'runningman' : 'chordjack';
      case 'chordjack':
        return 'chordjack';
      case 'technical':
        return Math.random() < 0.65 ? 'technical_bracket' : 'runningman';
      case 'ln':
        return 'ln_hybrid';
      case 'balanced':
      default: {
        if (energy >= 0.72) {
          const highPool: ManiaArchetypeName[] = ['jumpstream', 'chordjack', 'technical_bracket', 'handstream'];
          return highPool[groupIndex % highPool.length];
        }
        const midPool: ManiaArchetypeName[] = ['stream', 'stairs', 'trill', 'runningman', 'ln_hybrid'];
        return midPool[groupIndex % midPool.length];
      }
    }
  };

  const archetype = pickArchetype();
  const prevCols = maskToCols(prevLastMask, keyCount);
  let lastCols: number[] = prevCols;

  // State for stateful patterns
  let stairCol = prevCols.length > 0 ? (prevCols[0] + 1) % keyCount : Math.floor(Math.random() * keyCount);
  let stairDir = groupIndex % 2 === 0 ? 1 : -1;

  const leftCol = Math.floor(Math.random() * Math.max(1, Math.floor(keyCount / 2)));
  const rightCol = Math.min(keyCount - 1, leftCol + Math.max(1, Math.floor(keyCount / 2)));
  const adjPairB = Math.min(keyCount - 1, leftCol + 1);
  const trillPair = archetype === 'split_trill' ? [leftCol, rightCol] : [leftCol, adjPairB];
  let trillFlip = prevCols.includes(trillPair[0]) ? 1 : 0;

  const anchorCol =
    prevCols.length > 0 && style === 'jack'
      ? prevCols[0]
      : Math.floor(Math.random() * keyCount);
  let anchorRun = 0;

  const activeHoldCols = new Set<number>();

  for (let t = 0; t < len; t++) {
    if (bGroup[t] !== 1) {
      if (eGroup[t] === 1 && activeHoldCols.size > 0) {
        for (const hc of activeHoldCols) {
          endMat[t][hc] = 1;
        }
        activeHoldCols.clear();
      }
      continue;
    }

    let chosenCols: number[] = [];

    if (archetype === 'vocal_melody') {
      // Strictly 1-column smooth vocal melody / sparse LN; avoid wide jumps
      const cur = lastCols.length > 0 ? lastCols[0] : Math.floor(keyCount / 2);
      const stepOptions = [cur - 1, cur, cur + 1].filter((c) => c >= 0 && c < keyCount);
      const nonRepeat = stepOptions.filter((c) => c !== cur);
      const picked =
        nonRepeat.length > 0 && Math.random() < 0.78
          ? nonRepeat[Math.floor(Math.random() * nonRepeat.length)]
          : stepOptions[Math.floor(Math.random() * stepOptions.length)];
      chosenCols = [picked];
    } else if (archetype === 'stairs') {
      if (lastCols.includes(stairCol)) {
        stairCol = (stairCol + stairDir + keyCount) % keyCount;
      }
      chosenCols = [stairCol];
      const next = stairCol + stairDir;
      if (next >= keyCount || next < 0) {
        stairDir *= -1;
      }
      stairCol = Math.max(0, Math.min(keyCount - 1, stairCol + stairDir));
    } else if (archetype === 'trill' || archetype === 'split_trill') {
      chosenCols = [trillPair[trillFlip % 2]];
      trillFlip++;
      // Periodically shift trill pair at half-bar to keep it non-repetitive
      if (t === 8 && Math.random() < 0.6 && keyCount >= 4) {
        trillPair[0] = (trillPair[0] + 1) % keyCount;
        trillPair[1] = (trillPair[1] + 1) % keyCount;
      }
    } else if (archetype === 'stream') {
      chosenCols = pickColsExcluding(keyCount, 1, new Set(lastCols), false);
    } else if (archetype === 'jumpstream') {
      const isStrongBeat = t % 4 === 0 || (energy > 0.7 && t % 4 === 2);
      const chordSize = isStrongBeat ? Math.min(2, keyCount) : 1;
      chosenCols = pickColsExcluding(keyCount, chordSize, new Set(lastCols), true);
    } else if (archetype === 'handstream') {
      const isPrimaryBeat = t % 8 === 0;
      const isSecondaryBeat = t % 4 === 0;
      const chordSize = isPrimaryBeat
        ? Math.min(3, Math.max(2, keyCount - 1))
        : isSecondaryBeat
        ? Math.min(2, keyCount)
        : 1;
      chosenCols = pickColsExcluding(keyCount, chordSize, new Set(lastCols), true);
    } else if (archetype === 'runningman') {
      // Anchor lane pulses every beat/2-tick while opposite columns roll
      if (t % 2 === 0 && anchorRun < 2) {
        const alt = pickColsExcluding(keyCount, 1, new Set([anchorCol, ...lastCols]), false);
        chosenCols = alt.length > 0 && t % 4 === 0 ? [anchorCol, alt[0]] : [anchorCol];
        anchorRun++;
      } else {
        anchorRun = 0;
        chosenCols = pickColsExcluding(keyCount, 1, new Set([anchorCol, ...lastCols]), false);
      }
    } else if (archetype === 'chordjack') {
      const chordSize =
        t % 4 === 0
          ? Math.min(keyCount >= 6 ? 4 : 3, Math.max(2, Math.round(1.5 + energy * 1.8)))
          : Math.min(keyCount, Math.max(2, Math.round(1 + energy * 1.4)));
      // Allow intentional jack overlap in chordjacks without locking 100% identical columns
      const avoid = anchorRun >= 2 ? new Set(lastCols) : new Set<number>();
      chosenCols = pickColsExcluding(keyCount, chordSize, avoid, true);
      const overlapsPrev = chosenCols.some((c) => lastCols.includes(c));
      anchorRun = overlapsPrev ? anchorRun + 1 : 0;
    } else if (archetype === 'technical_bracket') {
      // Syncopated brackets (2-note adjacent or split) mixed with broken stairs
      const isAccent = t % 4 === 0 || t % 4 === 3;
      const chordSize = isAccent && Math.random() < 0.65 ? Math.min(2, keyCount) : 1;
      chosenCols = pickColsExcluding(keyCount, chordSize, new Set(lastCols), false);
    } else {
      // ln_hybrid
      const chordSize = hGroup[t] === 1 ? 1 : t % 4 === 0 && energy > 0.55 ? Math.min(2, keyCount) : 1;
      chosenCols = pickColsExcluding(keyCount, chordSize, new Set(lastCols), true);
    }

    const isHoldHere = hGroup[t] === 1;
    for (const c of chosenCols) {
      if (activeHoldCols.has(c)) {
        endMat[t][c] = 1;
        activeHoldCols.delete(c);
      }
      beginMat[t][c] = 1;
      if (isHoldHere) {
        activeHoldCols.add(c);
      } else {
        endMat[t][c] = 1;
      }
    }
    lastCols = chosenCols;
  }

  return { beginMat, endMat, archetype };
}

export function extractLastMask(beginMat: number[][], keyCount: number): number {
  for (let t = beginMat.length - 1; t >= 0; t--) {
    let m = 0;
    for (let c = 0; c < keyCount; c++) {
      if (beginMat[t][c]) m |= 1 << c;
    }
    if (m !== 0) return m;
  }
  return 0;
}

export { colsToMask };
