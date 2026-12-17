import type { GeneratedManiaNote, GeneratingParams, ManiaHitObject, ManiaMapEntry, TimingPoint } from '../types/mania';

const yieldToMain = (): Promise<void> => new Promise((resolve) => setTimeout(resolve, 0));

export function parseOsuText(
  content: string,
  meta: {
    fileName: string;
    folderName: string;
    fullPath: string;
    sourceType: ManiaMapEntry['sourceType'];
    audioFile?: File;
  },
): ManiaMapEntry | null {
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
  let hpDrain = 7;
  let circleSize = 4;
  let overallDifficulty = 8;
  let approachRate = 5;
  let sliderVelocity = 1.4;

  const timingPoints: TimingPoint[] = [];
  const rawTimingLines: string[] = [];
  const hitObjects: ManiaHitObject[] = [];

  let currentUninheritedMsPerBeat = 500;
  let currentSliderMult = 1.0;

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
        if (!Number.isNaN(val)) {
          if (key === 'hpdrainrate') hpDrain = val;
          else if (key === 'circlesize') circleSize = val;
          else if (key === 'overalldifficulty') overallDifficulty = val;
          else if (key === 'approachrate') approachRate = val;
          else if (key === 'slidermultiplier') sliderVelocity = val;
        }
      }
    } else if (section === '[timingpoints]') {
      const parts = line.split(',');
      if (parts.length >= 2) {
        rawTimingLines.push(line);
        const time = parseFloat(parts[0]) || 0;
        const beatLen = parseFloat(parts[1]) || 500;
        const meter = parts.length >= 3 ? parseInt(parts[2], 10) || 4 : 4;
        const uninherited = parts.length >= 7 ? parseInt(parts[6], 10) === 1 : beatLen > 0;
        if (uninherited && beatLen > 0) {
          currentUninheritedMsPerBeat = beatLen;
          currentSliderMult = 1.0;
          timingPoints.push({
            time,
            msPerBeat: beatLen,
            meter,
            uninherited: true,
            sliderMultiplier: 1.0,
          });
        } else if (beatLen < 0) {
          currentSliderMult = Math.max(0.1, Math.min(10, -100 / beatLen));
          timingPoints.push({
            time,
            msPerBeat: currentUninheritedMsPerBeat,
            meter,
            uninherited: false,
            sliderMultiplier: currentSliderMult,
          });
        }
      }
    } else if (section === '[hitobjects]') {
      const parts = line.split(',');
      if (parts.length >= 4) {
        const x = parseInt(parts[0], 10) || 0;
        const y = parseInt(parts[1], 10) || 192;
        const time = parseInt(parts[2], 10) || 0;
        const type = parseInt(parts[3], 10) || 1;
        const isHold = (type & 128) > 0;
        let endTime = time;
        if (isHold) {
          nHolds++;
          const holdParts = (parts[5] || '').split(':');
          endTime = Math.max(time, parseInt(holdParts[0], 10) || time);
        } else {
          nCircles++;
        }

        if (time < firstObjTime) firstObjTime = time;
        if (endTime > lastObjTime) lastObjTime = endTime;

        const keyCountEst = Math.max(1, Math.min(18, Math.round(circleSize)));
        const keyCol = Math.max(0, Math.min(keyCountEst - 1, Math.floor((x * keyCountEst) / 512)));

        hitObjects.push({
          x,
          y,
          time,
          type,
          endTime,
          key: keyCol,
          isHold,
        });
      }
    }
  }

  // Strictly osu!mania (Mode === 3)
  if (mode !== 3) return null;

  const keyCount = Math.max(1, Math.min(18, Math.round(circleSize)));
  // Re-ensure column index uses final parsed keyCount in case [HitObjects] preceded [Difficulty]
  for (const obj of hitObjects) {
    obj.key = Math.max(0, Math.min(keyCount - 1, Math.floor((obj.x * keyCount) / 512)));
  }

  timingPoints.sort((a, b) =>
    a.time !== b.time ? a.time - b.time : a.uninherited === b.uninherited ? 0 : a.uninherited ? -1 : 1,
  );

  const firstUninherited = timingPoints.find((tp) => tp.uninherited);
  const bpm = firstUninherited ? Math.round((60000 / firstUninherited.msPerBeat) * 100) / 100 : 120;
  const nObjects = nCircles + nHolds;
  const drainTime =
    nObjects > 0 && Number.isFinite(firstObjTime)
      ? Math.max(1, Math.round((lastObjTime - firstObjTime) / 1000))
      : 0;

  return {
    id: meta.fullPath,
    artist_name: artist || 'Unknown Artist',
    artist_name_unicode: artistUnicode || artist || 'Unknown Artist',
    song_title: title || meta.fileName.replace(/\.osu$/i, ''),
    song_title_unicode: titleUnicode || title || meta.fileName.replace(/\.osu$/i, ''),
    creator_name: creator || 'Unknown',
    difficulty: version || 'Normal',
    osu_file_name: meta.fileName,
    folder_name: meta.folderName,
    full_path: meta.fullPath,
    mode,
    key_count: keyCount,
    n_hitcircles: nCircles,
    n_holds: nHolds,
    n_objects: nObjects,
    bpm,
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
    timingPoints,
    rawTimingLines,
    hitObjects,
    rawOsuText: content,
    audioFile: meta.audioFile,
    sourceType: meta.sourceType,
  };
}

export interface ScanProgress {
  scanned: number;
  total: number;
  maniaFound: number;
}

export async function scanBrowserFiles(
  files: FileList | File[],
  options?: { onProgress?: (progress: ScanProgress) => void },
): Promise<{
  maps: ManiaMapEntry[];
  totalOsuScanned: number;
  skippedNonMania: number;
}> {
  const fileArray = Array.from(files);
  const audioByFolderAndName = new Map<string, File>();
  const osuFiles: Array<{ file: File; folder: string; relPath: string }> = [];

  for (let i = 0; i < fileArray.length; i++) {
    const f = fileArray[i];
    const relPath = ((f as File & { webkitRelativePath?: string }).webkitRelativePath || f.name).replace(/\\/g, '/');
    const parts = relPath.split('/');
    const folder = parts.length > 1 ? parts.slice(0, -1).join('/') : '';
    const lowerName = f.name.toLowerCase();

    if (lowerName.endsWith('.osu')) {
      osuFiles.push({ file: f, folder, relPath });
    } else if (
      lowerName.endsWith('.mp3') ||
      lowerName.endsWith('.ogg') ||
      lowerName.endsWith('.wav') ||
      lowerName.endsWith('.flac')
    ) {
      // Store by exact relative folder + filename to prevent cross-folder audio.mp3 collisions
      audioByFolderAndName.set(`${folder}::${lowerName}`, f);
      if (folder === '') {
        audioByFolderAndName.set(`::${lowerName}`, f);
      }
    }

    if (i > 0 && i % 400 === 0) {
      await yieldToMain();
    }
  }

  const maps: ManiaMapEntry[] = [];
  let skippedNonMania = 0;

  for (let idx = 0; idx < osuFiles.length; idx++) {
    const item = osuFiles[idx];
    try {
      const text = await item.file.text();
      const audioNameMatch = text.match(/AudioFilename\s*:\s*([^\r\n]+)/i);
      const rawAudioName = audioNameMatch ? audioNameMatch[1].trim().replace(/\\/g, '/').replace(/^\.\//, '') : '';
      const audioName = rawAudioName.toLowerCase();
      const audioBaseName = audioName.split('/').pop() || '';

      // Match within the beatmap's own folder first; only use flat fallback if files were uploaded without folder structure
      const matchedAudio =
        (audioName && audioByFolderAndName.get(`${item.folder}::${audioName}`)) ||
        (audioBaseName && audioByFolderAndName.get(`${item.folder}::${audioBaseName}`)) ||
        (item.folder === '' && audioBaseName ? audioByFolderAndName.get(`::${audioBaseName}`) : undefined) ||
        undefined;

      const parsed = parseOsuText(text, {
        fileName: item.file.name,
        folderName: item.folder || 'Uploaded',
        fullPath: item.relPath,
        sourceType: item.folder ? 'local-folder' : 'uploaded-file',
        audioFile: matchedAudio,
      });

      if (parsed) {
        maps.push(parsed);
      } else {
        skippedNonMania++;
      }
    } catch {
      // skip invalid file
    }

    if ((idx + 1) % 20 === 0 || idx === osuFiles.length - 1) {
      options?.onProgress?.({
        scanned: idx + 1,
        total: osuFiles.length,
        maniaFound: maps.length,
      });
      await yieldToMain();
    }
  }

  return {
    maps,
    totalOsuScanned: osuFiles.length,
    skippedNonMania,
  };
}

async function readEntryRecursive(
  entry: FileSystemEntry,
  prefix = '',
  maxDepth = 4,
): Promise<File[]> {
  const nextPath = prefix ? `${prefix}/${entry.name}` : entry.name;
  if (entry.isFile) {
    const fileEntry = entry as FileSystemFileEntry;
    const file = await new Promise<File>((resolve, reject) => {
      fileEntry.file(resolve, reject);
    });
    const lower = file.name.toLowerCase();
    if (
      lower.endsWith('.osu') ||
      lower.endsWith('.mp3') ||
      lower.endsWith('.ogg') ||
      lower.endsWith('.wav') ||
      lower.endsWith('.flac')
    ) {
      Object.defineProperty(file, 'webkitRelativePath', {
        value: nextPath,
        configurable: true,
      });
      return [file];
    }
    return [];
  }

  if (entry.isDirectory && maxDepth > 0) {
    const dirEntry = entry as FileSystemDirectoryEntry;
    const reader = dirEntry.createReader();
    const entries: FileSystemEntry[] = [];
    while (true) {
      const batch = await new Promise<FileSystemEntry[]>((resolve, reject) => {
        reader.readEntries(resolve, reject);
      });
      if (batch.length === 0) break;
      entries.push(...batch);
    }
    const collected: File[] = [];
    for (let i = 0; i < entries.length; i++) {
      const childFiles = await readEntryRecursive(entries[i], nextPath, maxDepth - 1);
      collected.push(...childFiles);
      if (i > 0 && i % 25 === 0) {
        await yieldToMain();
      }
    }
    return collected;
  }

  return [];
}

export async function extractFilesFromDataTransfer(dataTransfer: DataTransfer): Promise<File[]> {
  const items = Array.from(dataTransfer.items || []);
  const entries = items
    .map((item) => item.webkitGetAsEntry?.())
    .filter((entry): entry is FileSystemEntry => Boolean(entry));

  if (entries.length > 0) {
    const collected: File[] = [];
    for (const entry of entries) {
      const nested = await readEntryRecursive(entry, '', 4);
      collected.push(...nested);
    }
    return collected;
  }

  return Array.from(dataTransfer.files || []);
}

export function buildManiaOsuText(notes: GeneratedManiaNote[], params: GeneratingParams): string {
  const keyCount = Math.max(1, Math.min(18, Math.round(params.mania_key_count)));
  const tickLength = 60000 / Math.max(20, params.bpm || 120);
  const xCoords = Array.from({ length: keyCount }, (_, k) => Math.round(((0.5 + k) / keyCount) * 512));

  const hitObjectLines = notes.map((note) => {
    const x = xCoords[note.key] ?? 256;
    const begin = Math.max(0, Math.round(note.begin));
    const end = Math.max(begin, Math.round(note.end));
    if (!note.isHold || end <= begin) {
      return `${x},192,${begin},1,0,0:0:0:0:`;
    }
    return `${x},192,${begin},128,0,${end}:0:0:0:0:`;
  });

  return [
    'osu file format v14',
    '',
    '[General]',
    `AudioFilename: ${params.audio_filename || 'audio.mp3'}`,
    'AudioLeadIn: 0',
    'PreviewTime: -1',
    'Countdown: 0',
    'SampleSet: Soft',
    'StackLeniency: 0.5',
    'Mode: 3',
    'LetterboxInBreaks: 0',
    'SpecialStyle: 0',
    'WidescreenStoryboard: 1',
    '',
    '[Editor]',
    'DistanceSpacing: 1.0',
    `BeatDivisor: ${params.divisor}`,
    'GridSize: 8',
    'TimelineZoom: 1',
    '',
    '[Metadata]',
    `Title:${params.title || 'Untitled'}`,
    `TitleUnicode:${params.title_unicode || params.title || 'Untitled'}`,
    `Artist:${params.artist || 'Unknown'}`,
    `ArtistUnicode:${params.artist_unicode || params.artist || 'Unknown'}`,
    `Creator:${params.creator || 'osumapper'}`,
    `Version:${params.version || `${keyCount}K`}`,
    `Source:${params.source || ''}`,
    `Tags:${params.tags || 'osumapper mania'}`,
    '',
    '[Difficulty]',
    `HPDrainRate:${params.hp_drain}`,
    `CircleSize:${keyCount}`,
    `OverallDifficulty:${params.overall_difficulty}`,
    'ApproachRate:5',
    `SliderMultiplier:${params.slider_velocity}`,
    'SliderTickRate:1',
    '',
    '[Events]',
    '//Background and Video events',
    '//Break Periods',
    '//Storyboard Layer 0 (Background)',
    '//Storyboard Layer 1 (Fail)',
    '//Storyboard Layer 2 (Pass)',
    '//Storyboard Layer 3 (Foreground)',
    '//Storyboard Layer 4 (Overlay)',
    '//Storyboard Sound Samples',
    '',
    '[TimingPoints]',
    ...(params.rawTimingLines && params.rawTimingLines.length > 0
      ? params.rawTimingLines
      : params.timingPoints && params.timingPoints.length > 0
      ? params.timingPoints.map((tp) =>
          tp.uninherited
            ? `${Math.round(tp.time)},${tp.msPerBeat.toFixed(6)},${tp.meter || 4},2,1,100,1,0`
            : `${Math.round(tp.time)},${(-100 / Math.max(0.1, tp.sliderMultiplier || 1)).toFixed(6)},${tp.meter || 4},2,1,100,0,0`,
        )
      : [`${Math.round(params.offset)},${tickLength.toFixed(6)},4,2,1,100,1,0`]),
    '',
    '[HitObjects]',
    ...hitObjectLines,
    '',
  ].join('\r\n');
}

export function getManiaOsuFilename(params: GeneratingParams): string {
  const artist = (params.artist || '').trim();
  const title = (params.title || 'Untitled').trim();
  const creator = (params.creator || 'osumapper').trim();
  const version = (params.version || `${params.mania_key_count}K`).trim();
  const raw = `${artist ? `${artist} - ` : ''}${title} (${creator}) [${version}].osu`;
  return raw.replace(/[^a-zA-Z0-9()[\] .,!~`{}\-_=+&^@#$%;']/g, '');
}
