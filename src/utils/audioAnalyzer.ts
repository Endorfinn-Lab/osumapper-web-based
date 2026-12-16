export type DetectedSectionStyle =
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

export interface AudioGroupProfile {
  groupIndex: number;
  meanEnergy: number;
  meanVocal: number;
  meanLow: number;
  meanHigh: number;
  meanBacking: number;
  peakiness: number;
  sustainRatio: number;
  beatContrast: number;
  offBeatActivity: number;
  activeRatio: number;
  detectedStyle: DetectedSectionStyle;
}

export interface AudioTickFeatures {
  spectralEnergy: Float32Array;
  onsetStrength: Float32Array;
  fftWindows: Float32Array;
  rmsEnergy: Float32Array;
  lowEnergy: Float32Array;
  vocalMidEnergy: Float32Array;
  highEnergy: Float32Array;
  spectralFlux: Float32Array;
  presenceScore: Float32Array;
  vocalSoloScore: Float32Array;
  groupProfiles: AudioGroupProfile[];
  dominantSongStyle: DetectedSectionStyle;
}

export interface AudioAnalysisResult {
  durationMs: number;
  sampleRate: number;
  estimatedBpm: number;
  estimatedOffsetMs: number;
  audioBuffer: AudioBuffer;
}

const yieldToMain = (): Promise<void> => new Promise((resolve) => setTimeout(resolve, 0));

function buildMonoMix(audioBuffer: AudioBuffer): Float32Array {
  const ch0 = audioBuffer.getChannelData(0);
  if (audioBuffer.numberOfChannels <= 1) {
    return ch0;
  }
  const ch1 = audioBuffer.getChannelData(1);
  const mono = new Float32Array(ch0.length);
  for (let i = 0; i < ch0.length; i++) {
    mono[i] = 0.5 * (ch0[i] + ch1[i]);
  }
  return mono;
}

/**
 * In-place Radix-2 FFT on real signal (length must be power of 2).
 */
function fftReal(realInput: Float32Array, binsOut: number): { mag: Float32Array; phase: Float32Array } {
  const n = realInput.length;
  const re = new Float32Array(n);
  const im = new Float32Array(n);
  re.set(realInput);

  let j = 0;
  for (let i = 0; i < n; i++) {
    if (i < j) {
      const tr = re[i];
      re[i] = re[j];
      re[j] = tr;
    }
    let m = n >> 1;
    while (m >= 1 && j >= m) {
      j -= m;
      m >>= 1;
    }
    j += m;
  }

  for (let len = 2; len <= n; len <<= 1) {
    const half = len >> 1;
    const angleStep = (-2 * Math.PI) / len;
    for (let i = 0; i < n; i += len) {
      for (let k = 0; k < half; k++) {
        const angle = angleStep * k;
        const wRe = Math.cos(angle);
        const wIm = Math.sin(angle);
        const uRe = re[i + k];
        const uIm = im[i + k];
        const vRe = re[i + k + half] * wRe - im[i + k + half] * wIm;
        const vIm = re[i + k + half] * wIm + im[i + k + half] * wRe;
        re[i + k] = uRe + vRe;
        im[i + k] = uIm + vIm;
        re[i + k + half] = uRe - vRe;
        im[i + k + half] = uIm - vIm;
      }
    }
  }

  const mag = new Float32Array(binsOut);
  const phase = new Float32Array(binsOut);
  for (let i = 0; i < binsOut; i++) {
    mag[i] = Math.hypot(re[i], im[i]);
    phase[i] = Math.atan2(im[i], re[i]);
  }
  return { mag, phase };
}

function percentileNormalize(arr: Float32Array, percentile = 0.96): number {
  if (arr.length === 0) return 1e-6;
  const copy = Float32Array.from(arr).sort();
  const idx = Math.min(copy.length - 1, Math.max(0, Math.floor(copy.length * percentile)));
  const ref = Math.max(1e-6, copy[idx]);
  for (let i = 0; i < arr.length; i++) {
    arr[i] = Math.min(1.5, arr[i] / ref);
  }
  return ref;
}

export async function decodeAndAnalyzeAudio(file: File): Promise<AudioAnalysisResult> {
  const arrayBuf = await file.arrayBuffer();
  const AudioCtx =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
  const ctx = new AudioCtx();
  try {
    const audioBuffer = await ctx.decodeAudioData(arrayBuf);
    const mono = buildMonoMix(audioBuffer);
    const sr = audioBuffer.sampleRate;
    const durationMs = Math.round(audioBuffer.duration * 1000);

    // Estimate BPM & Offset across the ENTIRE song using energy flux envelope (512-sample frames)
    const hop = 512;
    const frameCount = Math.floor(mono.length / hop);
    const flux = new Float32Array(frameCount);
    let prevEnergy = 0;
    for (let f = 0; f < frameCount; f++) {
      let energy = 0;
      const base = f * hop;
      for (let i = 0; i < hop; i++) {
        const s = mono[base + i];
        energy += s * s;
      }
      flux[f] = Math.max(0, energy - prevEnergy);
      prevEnergy = energy;
      if (f > 0 && f % 6000 === 0) {
        await yieldToMain();
      }
    }

    const framesPerSec = sr / hop;
    let bestBpm = 140;
    let bestScore = -1;

    // Sample evenly across the entire song duration (intro, verses, chorus, outro)
    const maxLagFrames = Math.ceil((60 / 70) * framesPerSec * 2);
    const searchableLen = Math.max(0, flux.length - maxLagFrames);
    const stride = Math.max(1, Math.floor(searchableLen / 5000));

    for (let bpm = 75; bpm <= 210; bpm += 1) {
      const lagFrames = (60 / bpm) * framesPerSec;
      let score = 0;
      for (let i = 0; i < searchableLen; i += stride) {
        const lag1 = Math.round(i + lagFrames);
        const lag2 = Math.round(i + lagFrames * 2);
        score += flux[i] * (flux[lag1] || 0) + 0.5 * flux[i] * (flux[lag2] || 0);
      }
      if (score > bestScore) {
        bestScore = score;
        bestBpm = bpm;
      }
      if (bpm % 25 === 0) {
        await yieldToMain();
      }
    }

    // Estimate beat phase across the full song to align offset accurately
    const beatFrames = Math.max(1, Math.round((60 / bestBpm) * framesPerSec));
    let bestPhase = 0;
    let bestPhaseEnergy = -1;
    const phaseStep = Math.max(beatFrames, Math.floor(flux.length / 48) * beatFrames);
    for (let phase = 0; phase < beatFrames; phase++) {
      let sum = 0;
      for (let f = phase; f < flux.length; f += Math.max(beatFrames, Math.floor(phaseStep / 48))) {
        sum += flux[f];
      }
      if (sum > bestPhaseEnergy) {
        bestPhaseEnergy = sum;
        bestPhase = phase;
      }
    }
    const estimatedOffsetMs = Math.round((bestPhase * hop * 1000) / sr);

    return {
      durationMs,
      sampleRate: sr,
      estimatedBpm: bestBpm,
      estimatedOffsetMs,
      audioBuffer,
    };
  } finally {
    await ctx.close();
  }
}

/**
 * Full-song multi-band spectral & dynamic feature extractor.
 * Computes:
 * 1) 7 snap windows x 32 FFT bins x 2 (mag, phase) compatible with TF.js rhythm model
 * 2) 1024-sample Hann FFT sub-band breakdown (Bass/Kick, Vocal/Mid, High/Percussion) + Spectral Flux + RMS
 * 3) Per-tick vocal/instrument presence & per-16-tick section style profiles (quiet, jack, stream, ln, balanced)
 */
export async function extractAudioTickFeatures(
  audioBuffer: AudioBuffer,
  timestampsMs: number[],
  divisor = 4,
): Promise<AudioTickFeatures> {
  const mono = buildMonoMix(audioBuffer);
  const sr = audioBuffer.sampleRate;
  let maxAmp = 1e-6;
  for (let i = 0; i < mono.length; i += 8) {
    const a = Math.abs(mono[i]);
    if (a > maxAmp) maxAmp = a;
  }

  const snapint = [-0.3, -0.2, -0.1, 0, 0.1, 0.2, 0.3];
  const fftSize128 = 128;
  const bins128 = 32;
  const fftSize1024 = 1024;
  const bins1024 = fftSize1024 >> 1;
  const n = timestampsMs.length;

  const spectralEnergy = new Float32Array(n);
  const onsetStrength = new Float32Array(n);
  const fftWindows = new Float32Array(n * 7 * bins128 * 2);

  const rmsEnergy = new Float32Array(n);
  const lowEnergy = new Float32Array(n);
  const vocalMidEnergy = new Float32Array(n);
  const highEnergy = new Float32Array(n);
  const spectralFlux = new Float32Array(n);

  const slice128 = new Float32Array(fftSize128);
  const slice1024 = new Float32Array(fftSize1024);
  const hann1024 = new Float32Array(fftSize1024);
  for (let j = 0; j < fftSize1024; j++) {
    hann1024[j] = 0.5 * (1 - Math.cos((2 * Math.PI * j) / (fftSize1024 - 1)));
  }

  // Frequency bin boundaries for 1024-pt FFT
  const binHz = sr / fftSize1024;
  const lowEndBin = Math.max(2, Math.min(bins1024 - 1, Math.round(220 / binHz)));
  const midStartBin = Math.max(lowEndBin, Math.round(240 / binHz));
  const midEndBin = Math.max(midStartBin + 2, Math.min(bins1024 - 1, Math.round(3400 / binHz)));
  const highStartBin = Math.max(midEndBin, Math.round(3500 / binHz));
  const highEndBin = Math.max(highStartBin + 2, Math.min(bins1024 - 1, Math.round(12000 / binHz)));

  let prevEnergy128 = 0;
  let prevMag1024 = new Float32Array(bins1024);

  for (let i = 0; i < n; i++) {
    const t = timestampsMs[i];
    const nextT = i < n - 1 ? timestampsMs[i + 1] : t + (i > 0 ? t - timestampsMs[i - 1] : 125);
    const interval = Math.max(20, nextT - t);

    let centerEnergy = 0;
    let preMinEnergy = Infinity;

    // 7-window 128-pt FFT for TF.js compatibility + sub-tick transient attack
    for (let sIdx = 0; sIdx < snapint.length; sIdx++) {
      const targetMs = Math.max(0, t + interval * snapint[sIdx]);
      const centerSample = Math.floor((targetMs / 1000) * sr);
      const startSample = Math.max(0, Math.min(mono.length - fftSize128, centerSample - fftSize128 / 2));

      for (let j = 0; j < fftSize128; j++) {
        slice128[j] = (mono[startSample + j] || 0) / maxAmp;
      }

      const { mag, phase } = fftReal(slice128, bins128);
      const baseOut = (i * 7 + sIdx) * bins128 * 2;
      let winE = 0;
      for (let b = 0; b < bins128; b++) {
        fftWindows[baseOut + b * 2] = mag[b];
        fftWindows[baseOut + b * 2 + 1] = phase[b] / Math.PI;
        winE += mag[b];
      }
      const avgWinE = winE / bins128;
      if (sIdx < 3 && avgWinE < preMinEnergy) {
        preMinEnergy = avgWinE;
      }
      if (sIdx === 3) {
        centerEnergy = avgWinE;
      }
    }

    spectralEnergy[i] = centerEnergy;
    const interTickOnset = Math.max(0, centerEnergy - prevEnergy128);
    const subTickAttack = Number.isFinite(preMinEnergy) ? Math.max(0, centerEnergy - preMinEnergy) : 0;
    onsetStrength[i] = Math.max(interTickOnset, subTickAttack * 0.85);
    prevEnergy128 = centerEnergy;

    // Full-band 1024-pt Hann FFT centered on tick timestamp for vocal/instrument & bass/percussion resolution
    const centerSample1024 = Math.floor((Math.max(0, t) / 1000) * sr);
    const start1024 = Math.max(0, Math.min(mono.length - fftSize1024, centerSample1024 - fftSize1024 / 2));
    let sumSq = 0;
    for (let j = 0; j < fftSize1024; j++) {
      const s = (mono[start1024 + j] || 0) / maxAmp;
      sumSq += s * s;
      slice1024[j] = s * hann1024[j];
    }
    rmsEnergy[i] = Math.sqrt(sumSq / fftSize1024);

    const { mag: mag1024 } = fftReal(slice1024, bins1024);
    let lowSum = 0;
    let midSum = 0;
    let highSum = 0;
    let fluxSum = 0;

    for (let b = 1; b < highEndBin; b++) {
      const m = mag1024[b];
      const diff = m - prevMag1024[b];
      if (diff > 0) fluxSum += diff;
      if (b <= lowEndBin) lowSum += m;
      else if (b >= midStartBin && b <= midEndBin) midSum += m;
      else if (b >= highStartBin) highSum += m;
    }
    prevMag1024.set(mag1024);

    lowEnergy[i] = lowSum / Math.max(1, lowEndBin);
    vocalMidEnergy[i] = midSum / Math.max(1, midEndBin - midStartBin + 1);
    highEnergy[i] = highSum / Math.max(1, highEndBin - highStartBin + 1);
    spectralFlux[i] = fluxSum;

    if (i > 0 && i % 250 === 0) {
      await yieldToMain();
    }
  }

  // Normalize spectralEnergy & onsetStrength to 0..1 (TF.js input expectation)
  let maxE = 1e-6;
  let maxO = 1e-6;
  for (let i = 0; i < n; i++) {
    if (spectralEnergy[i] > maxE) maxE = spectralEnergy[i];
    if (onsetStrength[i] > maxO) maxO = onsetStrength[i];
  }
  for (let i = 0; i < n; i++) {
    spectralEnergy[i] /= maxE;
    onsetStrength[i] /= maxO;
  }

  // Normalize sub-bands by 96th percentile so loud outliers don't crush normal vocal/instrument passages
  percentileNormalize(rmsEnergy, 0.96);
  percentileNormalize(lowEnergy, 0.96);
  percentileNormalize(vocalMidEnergy, 0.96);
  percentileNormalize(highEnergy, 0.96);
  percentileNormalize(spectralFlux, 0.96);

  // Compute continuous vocal/instrument presenceScore and vocalSoloScore (vocals without drums/bass/instruments)
  const presenceScore = new Float32Array(n);
  const vocalSoloScore = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const inst = Math.min(
      1,
      rmsEnergy[i] * 0.4 +
        vocalMidEnergy[i] * 0.28 +
        lowEnergy[i] * 0.14 +
        highEnergy[i] * 0.08 +
        spectralFlux[i] * 0.22,
    );
    let localPeak = inst;
    for (let k = Math.max(0, i - 2); k <= Math.min(n - 1, i + 2); k++) {
      const kInst = Math.min(1, rmsEnergy[k] * 0.45 + vocalMidEnergy[k] * 0.35 + spectralFlux[k] * 0.25);
      if (kInst > localPeak) localPeak = kInst;
    }
    presenceScore[i] = Math.min(1, inst * 0.65 + localPeak * 0.35);

    // Measure local +/-4 tick backing accompaniment (bass/kick + snare/hi-hat/percussion)
    let backSum = 0;
    let percSum = 0;
    let wCount = 0;
    for (let k = Math.max(0, i - 4); k <= Math.min(n - 1, i + 4); k++) {
      backSum += lowEnergy[k] * 0.55 + highEnergy[k] * 0.45;
      percSum += spectralFlux[k] * 0.55 + onsetStrength[k] * 0.45;
      wCount++;
    }
    const localBacking = backSum / Math.max(1, wCount);
    const localPerc = percSum / Math.max(1, wCount);

    if (vocalMidEnergy[i] >= 0.12 && localBacking < 0.2 && localPerc < 0.24) {
      const scarcity = Math.max(0, 1 - localBacking / 0.2) * 0.65 + Math.max(0, 1 - localPerc / 0.24) * 0.35;
      vocalSoloScore[i] = Math.min(1, scarcity);
    }
  }

  // Classify every 16-tick metronome section across the whole song
  const groupLen = 16;
  const numGroups = Math.ceil(n / groupLen);
  const groupProfiles: AudioGroupProfile[] = [];
  const styleTally: Record<DetectedSectionStyle, number> = {
    quiet: 0,
    vocal_solo: 0,
    jack: 0,
    chordjack: 0,
    stream: 0,
    jumpstream: 0,
    handstream: 0,
    trill: 0,
    technical: 0,
    ln: 0,
    balanced: 0,
  };

  for (let g = 0; g < numGroups; g++) {
    const start = g * groupLen;
    const end = Math.min(n, start + groupLen);
    const len = Math.max(1, end - start);

    let sumE = 0;
    let sumVocal = 0;
    let sumLow = 0;
    let sumHigh = 0;
    let sumFlux = 0;
    let sumOnset = 0;
    let maxFlux = 0;
    let activeCount = 0;
    let beatEnergy = 0;
    let beatCount = 0;
    let offBeatFlux = 0;
    let offBeatCount = 0;

    for (let i = start; i < end; i++) {
      const p = presenceScore[i];
      sumE += rmsEnergy[i];
      sumVocal += vocalMidEnergy[i];
      sumLow += lowEnergy[i];
      sumHigh += highEnergy[i];
      sumFlux += spectralFlux[i];
      sumOnset += onsetStrength[i];
      if (spectralFlux[i] > maxFlux) maxFlux = spectralFlux[i];
      if (p >= 0.24) activeCount++;

      const divPos = i % Math.max(1, divisor);
      if (divPos === 0 || (divisor >= 4 && divPos === 2)) {
        beatEnergy += lowEnergy[i] * 0.5 + spectralFlux[i] * 0.5;
        beatCount++;
      } else {
        offBeatFlux += spectralFlux[i] * 0.6 + vocalMidEnergy[i] * 0.25 + highEnergy[i] * 0.15;
        offBeatCount++;
      }
    }

    const meanEnergy = sumE / len;
    const meanVocal = sumVocal / len;
    const meanLow = sumLow / len;
    const meanHigh = sumHigh / len;
    const meanBacking = meanLow * 0.55 + meanHigh * 0.45;
    const meanFlux = sumFlux / len;
    const meanOnset = sumOnset / len;
    const meanPercussion = meanFlux * 0.55 + meanOnset * 0.45;
    const peakiness = maxFlux / (meanFlux + 0.08);
    const sustainRatio = meanVocal / (meanFlux + 0.08);
    const avgBeat = beatEnergy / Math.max(1, beatCount);
    const avgOff = offBeatFlux / Math.max(1, offBeatCount);
    const beatContrast = avgBeat / (avgOff + 0.08);
    const offBeatActivity = avgOff;
    const activeRatio = activeCount / len;

    let detectedStyle: DetectedSectionStyle = 'balanced';
    if (activeRatio < 0.22 || (meanEnergy < 0.14 && meanVocal < 0.18 && maxFlux < 0.22)) {
      detectedStyle = 'quiet';
    } else if (meanVocal >= 0.16 && meanBacking < 0.18 && meanPercussion < 0.22) {
      // Vocals without drums/bass backing instruments -> keep sparse and natural
      detectedStyle = 'vocal_solo';
    } else if (
      (meanLow > meanVocal * 1.15 && beatContrast > 1.28) ||
      (peakiness > 2.25 && offBeatActivity < 0.36 && meanLow > 0.3)
    ) {
      detectedStyle = meanEnergy >= 0.58 && meanLow >= 0.45 ? 'chordjack' : 'jack';
    } else if (
      (offBeatActivity >= 0.28 && (meanFlux >= 0.2 || meanHigh >= 0.32) && beatContrast < 1.45) ||
      (activeRatio >= 0.7 && meanHigh >= 0.28 && beatContrast < 1.45)
    ) {
      if (meanEnergy >= 0.74 && meanLow >= 0.42) {
        detectedStyle = 'handstream';
      } else if (meanEnergy >= 0.56 && meanLow >= 0.28) {
        detectedStyle = 'jumpstream';
      } else if (peakiness >= 1.65 && meanFlux >= 0.28) {
        detectedStyle = 'technical';
      } else if (meanHigh >= 0.55 && meanLow < 0.15) {
        detectedStyle = 'trill';
      } else {
        detectedStyle = 'stream';
      }
    } else if (sustainRatio >= 2.0 && meanVocal >= 0.3 && meanHigh < 0.32 && meanFlux < 0.24) {
      detectedStyle = 'ln';
    } else if (beatContrast >= 1.18 && meanLow > meanHigh) {
      detectedStyle = 'jack';
    } else if (offBeatActivity >= 0.28) {
      detectedStyle = 'stream';
    }

    styleTally[detectedStyle]++;
    groupProfiles.push({
      groupIndex: g,
      meanEnergy,
      meanVocal,
      meanLow,
      meanHigh,
      meanBacking,
      peakiness,
      sustainRatio,
      beatContrast,
      offBeatActivity,
      activeRatio,
      detectedStyle,
    });
  }

  // Determine overall song character from active (non-quiet) groups
  let dominantSongStyle: DetectedSectionStyle = 'balanced';
  let bestTally = 0;
  for (const st of [
    'stream',
    'jumpstream',
    'handstream',
    'jack',
    'chordjack',
    'trill',
    'technical',
    'ln',
    'vocal_solo',
    'balanced',
  ] as DetectedSectionStyle[]) {
    if (styleTally[st] > bestTally) {
      bestTally = styleTally[st];
      dominantSongStyle = st;
    }
  }

  return {
    spectralEnergy,
    onsetStrength,
    fftWindows,
    rmsEnergy,
    lowEnergy,
    vocalMidEnergy,
    highEnergy,
    spectralFlux,
    presenceScore,
    vocalSoloScore,
    groupProfiles,
    dominantSongStyle,
  };
}
