import React, { useMemo, useRef, useState } from 'react';
import {
  ArrowRight,
  Check,
  Download,
  FolderUp,
  Plus,
  Search,
  Shuffle,
  Trash2,
  Upload,
} from 'lucide-react';
import type { ManiaMapEntry, PresetInfo, UploadJobState } from '../types/mania';

interface DatasetViewProps {
  libraryMaps: ManiaMapEntry[];
  selectedIds: string[];
  setSelectedIds: React.Dispatch<React.SetStateAction<string[]>>;
  maplistText: string;
  setMaplistText: React.Dispatch<React.SetStateAction<string>>;
  osuRootPrefix: string;
  setOsuRootPrefix: React.Dispatch<React.SetStateAction<string>>;
  uploadJob: UploadJobState;
  setUploadJob: React.Dispatch<React.SetStateAction<UploadJobState>>;
  presets: PresetInfo | null;
  onUploadFiles: (files: FileList | File[], mergeWithExisting: boolean) => Promise<void>;
  onDropFolder: (dataTransfer: DataTransfer) => Promise<void>;
  onSendToTraining: (mapsToTrain: ManiaMapEntry[]) => void;
}

export const DatasetView: React.FC<DatasetViewProps> = ({
  libraryMaps,
  selectedIds,
  setSelectedIds,
  maplistText,
  setMaplistText,
  osuRootPrefix,
  setOsuRootPrefix,
  uploadJob,
  setUploadJob,
  presets,
  onUploadFiles,
  onDropFolder,
  onSendToTraining,
}) => {
  const folderInputRef = useRef<HTMLInputElement>(null);
  const filesInputRef = useRef<HTMLInputElement>(null);
  const maplistImportRef = useRef<HTMLInputElement>(null);

  const [isDraggingOver, setIsDraggingOver] = useState<boolean>(false);

  // Filter controls (strictly osu!mania)
  const [searchQuery, setSearchQuery] = useState<string>('');
  const [keyFilter, setKeyFilter] = useState<number | 'all'>('all');
  const [minBpm, setMinBpm] = useState<string>('');
  const [maxBpm, setMaxBpm] = useState<string>('');
  const [minObjects, setMinObjects] = useState<string>('');
  const [saveFeedback, setSaveFeedback] = useState<string>('');

  const selectedSet = useMemo(() => new Set(selectedIds), [selectedIds]);

  const availableKeyCounts = useMemo(() => {
    const counts = new Set<number>();
    for (const m of libraryMaps) counts.add(m.key_count);
    return Array.from(counts).sort((a, b) => a - b);
  }, [libraryMaps]);

  const filteredMaps = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    const minB = minBpm ? parseFloat(minBpm) : null;
    const maxB = maxBpm ? parseFloat(maxBpm) : null;
    const minO = minObjects ? parseInt(minObjects, 10) : null;

    return libraryMaps.filter((m) => {
      if (m.mode !== 3) return false;
      if (keyFilter !== 'all' && m.key_count !== keyFilter) return false;
      if (minB !== null && m.bpm < minB) return false;
      if (maxB !== null && m.bpm > maxB) return false;
      if (minO !== null && m.n_objects < minO) return false;
      if (q) {
        const haystack = `${m.artist_name} ${m.song_title} ${m.creator_name} ${m.difficulty} ${m.song_tags} ${m.key_count}k`.toLowerCase();
        if (!haystack.includes(q)) return false;
      }
      return true;
    });
  }, [libraryMaps, searchQuery, keyFilter, minBpm, maxBpm, minObjects]);

  const selectedMaps = useMemo(() => {
    return libraryMaps.filter((m) => selectedSet.has(m.id));
  }, [libraryMaps, selectedSet]);

  const syncMaplistTextFromMaps = (maps: ManiaMapEntry[], prefix = osuRootPrefix) => {
    const lines = maps.map((m) => {
      if (m.sourceType === 'server-folder') return m.full_path;
      const cleanPrefix = prefix.endsWith('\\') || prefix.endsWith('/') ? prefix : `${prefix}\\`;
      const rel = m.folder_name === 'Uploaded' ? m.osu_file_name : `${m.folder_name}\\${m.osu_file_name}`;
      return `${cleanPrefix}${rel.replace(/\//g, '\\')}`;
    });
    setMaplistText(lines.join('\n'));
    setSaveFeedback('');
  };

  const handleFolderUploadInput = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files;
    if (!files || files.length === 0) return;
    const fileArray = Array.from(files);
    e.target.value = '';
    await onUploadFiles(fileArray, false);
  };

  const handleUploadIndividualFiles = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const files = e.target.files;
    if (!files || files.length === 0) return;
    const fileArray = Array.from(files);
    e.target.value = '';
    await onUploadFiles(fileArray, true);
  };

  const handleDropFolder = async (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setIsDraggingOver(false);
    if (uploadJob.isRunning) return;
    await onDropFolder(e.dataTransfer);
  };

  const toggleMapSelection = (map: ManiaMapEntry) => {
    let nextIds: string[];
    if (selectedSet.has(map.id)) {
      nextIds = selectedIds.filter((id) => id !== map.id);
    } else {
      nextIds = [...selectedIds, map.id];
    }
    setSelectedIds(nextIds);
    const lookup = new Map(libraryMaps.map((m) => [m.id, m]));
    const nextMaps = nextIds.map((id) => lookup.get(id)).filter(Boolean) as ManiaMapEntry[];
    syncMaplistTextFromMaps(nextMaps);
  };

  const handleAddFiltered = () => {
    const nextIds = Array.from(new Set([...selectedIds, ...filteredMaps.map((m) => m.id)]));
    setSelectedIds(nextIds);
    const lookup = new Map(libraryMaps.map((m) => [m.id, m]));
    const nextMaps = nextIds.map((id) => lookup.get(id)).filter(Boolean) as ManiaMapEntry[];
    syncMaplistTextFromMaps(nextMaps);
  };

  const handleRandomHalf = () => {
    const shuffled = [...filteredMaps].sort(() => Math.random() - 0.5);
    const half = shuffled.slice(0, Math.max(1, Math.floor(shuffled.length / 2)));
    setSelectedIds(half.map((m) => m.id));
    syncMaplistTextFromMaps(half);
  };

  const handleClearMaplist = () => {
    setSelectedIds([]);
    setMaplistText('');
    setSaveFeedback('');
  };

  const handleImportMaplist = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    const text = await file.text();
    const lines = text
      .split(/\r?\n/)
      .map((l) => l.trim())
      .filter((l) => l.length > 0 && !l.startsWith('#'));

    setMaplistText(lines.join('\n'));
    setSaveFeedback('');

    // Match by folder/filename first, then filename fallback
    const byRelSuffix = new Map<string, string>();
    const byFileName = new Map<string, string>();
    for (const m of libraryMaps) {
      const folderPart = m.folder_name ? m.folder_name.split(/[/\\]/).pop()?.toLowerCase() : '';
      const filePart = m.osu_file_name.toLowerCase();
      if (folderPart) byRelSuffix.set(`${folderPart}/${filePart}`, m.id);
      byFileName.set(filePart, m.id);
    }

    const matchedIds: string[] = [];
    for (const line of lines) {
      const parts = line.split(/[/\\]/).filter(Boolean);
      const base = (parts[parts.length - 1] || '').toLowerCase();
      const parent = (parts[parts.length - 2] || '').toLowerCase();
      const id = (parent && byRelSuffix.get(`${parent}/${base}`)) || byFileName.get(base);
      if (id) matchedIds.push(id);
    }
    if (matchedIds.length > 0) {
      setSelectedIds(Array.from(new Set(matchedIds)));
    }
    setUploadJob((prev) => ({
      ...prev,
      error: '',
      status: `Imported ${lines.length} entries from ${file.name}${
        matchedIds.length > 0 ? ` (${matchedIds.length} matched uploaded maps).` : '.'
      }`,
    }));
    e.target.value = '';
  };

  const handleExportMaplist = async () => {
    const content = maplistText.trim();
    if (!content) return;

    const blob = new Blob([content + '\n'], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = 'maplist.txt';
    a.click();
    URL.revokeObjectURL(url);

    try {
      const resp = await fetch('/api/maplist/save', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ contents: content }),
      });
      const res = await resp.json();
      if (res.ok) {
        setSaveFeedback(`Exported & saved to v7.0/maplist.txt (${res.lines} maps).`);
      }
    } catch {
      setSaveFeedback('Downloaded maplist.txt.');
    }
  };

  const handleLoadPresetMaplist = (presetId: 'mania_lowkey' | 'mania_highkey' | 'mania_pattern') => {
    if (!presets) return;
    let lines: string[] = [];
    if (presetId === 'mania_lowkey') {
      lines = presets.rhythmModels[0]?.sampleMaps || [];
    } else if (presetId === 'mania_highkey') {
      lines = presets.rhythmModels[1]?.sampleMaps || [];
    } else {
      lines = presets.patternDataset.sampleMaps || [];
    }
    setMaplistText(lines.join('\n'));
    setSaveFeedback('');
    setUploadJob((prev) => ({
      ...prev,
      error: '',
      status: `Loaded sample reference list for ${presetId} (${lines.length} entries). Upload your own osu!/Songs folder to load the actual .osu files.`,
    }));
  };

  const maplistLineCount = useMemo(
    () =>
      maplistText
        .split(/\r?\n/)
        .map((l) => l.trim())
        .filter((l) => l.length > 0 && !l.startsWith('#')).length,
    [maplistText],
  );

  const keyCountBreakdown = useMemo(() => {
    const map = new Map<number, number>();
    for (const m of selectedMaps) {
      map.set(m.key_count, (map.get(m.key_count) || 0) + 1);
    }
    return Array.from(map.entries()).sort((a, b) => a[0] - b[0]);
  }, [selectedMaps]);

  return (
    <div className="space-y-6">
      {/* Hidden file inputs */}
      <input
        ref={folderInputRef}
        type="file"
        className="hidden"
        webkitdirectory=""
        multiple
        onChange={handleFolderUploadInput}
      />
      <input
        ref={filesInputRef}
        type="file"
        className="hidden"
        accept=".osu,.mp3,.ogg,.wav,.flac"
        multiple
        onChange={handleUploadIndividualFiles}
      />
      <input
        ref={maplistImportRef}
        type="file"
        className="hidden"
        accept=".txt"
        onChange={handleImportMaplist}
      />

      {/* Top Upload osu!/Songs Folder Card */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          e.stopPropagation();
          setIsDraggingOver(true);
        }}
        onDragLeave={(e) => {
          e.preventDefault();
          e.stopPropagation();
          setIsDraggingOver(false);
        }}
        onDrop={handleDropFolder}
        className={`bg-[#111827] border rounded-xl p-6 transition-colors ${
          isDraggingOver ? 'border-sky-500 bg-sky-950/20' : 'border-slate-800'
        }`}
      >
        <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
          <div className="space-y-1">
            <h1 className="text-xl font-semibold text-slate-100">
              01. Creating Dataset (osu!mania Only)
            </h1>
            <p className="text-sm text-slate-400">
              Upload your own <span className="font-mono text-slate-300">osu!/Songs</span> folder (click button or drag &amp; drop folder here). Only beatmaps with <span className="font-mono text-slate-300">Mode: 3</span> (osu!mania) are loaded, and you manually curate your maplist below.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2.5 shrink-0">
            <button
              type="button"
              onClick={() => folderInputRef.current?.click()}
              disabled={uploadJob.isRunning}
              className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium rounded-lg bg-sky-600 hover:bg-sky-500 text-white transition-colors whitespace-nowrap shrink-0 disabled:opacity-50"
            >
              <FolderUp className="w-4 h-4" />
              {uploadJob.isRunning ? 'Uploading in Background...' : 'Upload osu!/Songs Folder'}
            </button>

            <button
              type="button"
              onClick={() => filesInputRef.current?.click()}
              disabled={uploadJob.isRunning}
              className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 transition-colors whitespace-nowrap shrink-0 disabled:opacity-50"
            >
              <Upload className="w-4 h-4" />
              Upload .osu &amp; Audio Files
            </button>
          </div>
        </div>

        {/* maplist.txt Path Prefix */}
        <div className="mt-5 pt-4 border-t border-slate-800/80 flex flex-col sm:flex-row sm:items-center justify-between gap-3">
          <div className="flex items-center gap-2 flex-1 max-w-xl">
            <label className="text-xs text-slate-400 whitespace-nowrap shrink-0">
              maplist.txt Path Prefix:
            </label>
            <input
              type="text"
              value={osuRootPrefix}
              onChange={(e) => {
                const next = e.target.value;
                setOsuRootPrefix(next);
                if (selectedMaps.length > 0) syncMaplistTextFromMaps(selectedMaps, next);
              }}
              className="flex-1 font-mono bg-[#0B0F17] border border-slate-800 rounded-lg px-3 py-1.5 text-xs text-slate-200 focus:outline-none focus:border-sky-500"
            />
          </div>
          <p className="text-xs text-slate-500">
            Folder parsing runs in the background so you can switch tabs anytime.
          </p>
        </div>

        {(uploadJob.status || uploadJob.error) && (
          <div className="mt-4 text-sm">
            {uploadJob.status && <p className="text-emerald-400">{uploadJob.status}</p>}
            {uploadJob.error && <p className="text-rose-400">{uploadJob.error}</p>}
          </div>
        )}
      </div>

      {/* Main Workspace Split: Left Beatmap Table + Right Maplist Export/Send */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        {/* Left 8 cols: Filter + Beatmap Table */}
        <div className="xl:col-span-8 bg-[#111827] border border-slate-800 rounded-xl overflow-hidden">
          {/* Filter Toolbar */}
          <div className="p-4 border-b border-slate-800 space-y-3">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div className="relative flex-1 min-w-[220px]">
                <Search className="w-4 h-4 text-slate-500 absolute left-3 top-1/2 -translate-y-1/2" />
                <input
                  type="text"
                  value={searchQuery}
                  onChange={(e) => setSearchQuery(e.target.value)}
                  placeholder="Search title, artist, mapper, difficulty, or 4K/7K..."
                  className="w-full bg-[#0B0F17] border border-slate-800 rounded-lg pl-9 pr-3 py-2 text-sm text-slate-200 placeholder:text-slate-500 focus:outline-none focus:border-sky-500"
                />
              </div>

              <div className="flex items-center gap-2">
                <input
                  type="number"
                  value={minBpm}
                  onChange={(e) => setMinBpm(e.target.value)}
                  placeholder="Min BPM"
                  className="w-24 bg-[#0B0F17] border border-slate-800 rounded-lg px-2.5 py-2 text-xs font-mono text-slate-200 placeholder:text-slate-500 focus:outline-none focus:border-sky-500"
                />
                <input
                  type="number"
                  value={maxBpm}
                  onChange={(e) => setMaxBpm(e.target.value)}
                  placeholder="Max BPM"
                  className="w-24 bg-[#0B0F17] border border-slate-800 rounded-lg px-2.5 py-2 text-xs font-mono text-slate-200 placeholder:text-slate-500 focus:outline-none focus:border-sky-500"
                />
                <input
                  type="number"
                  value={minObjects}
                  onChange={(e) => setMinObjects(e.target.value)}
                  placeholder="Min Obj"
                  className="w-24 bg-[#0B0F17] border border-slate-800 rounded-lg px-2.5 py-2 text-xs font-mono text-slate-200 placeholder:text-slate-500 focus:outline-none focus:border-sky-500"
                />
              </div>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-3">
              {/* Interactive Key Count Segmented Filter */}
              <div className="flex items-center gap-1 p-1 bg-[#0B0F17] border border-slate-800 rounded-lg overflow-x-auto">
                <button
                  type="button"
                  onClick={() => setKeyFilter('all')}
                  className={`px-2.5 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                    keyFilter === 'all'
                      ? 'bg-slate-800 text-white'
                      : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  All Keys
                </button>
                {(availableKeyCounts.length > 0 ? availableKeyCounts : [4, 5, 6, 7, 8, 9, 10]).map(
                  (k) => (
                    <button
                      key={k}
                      type="button"
                      onClick={() => setKeyFilter(k)}
                      className={`px-2.5 py-1 text-xs font-mono font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                        keyFilter === k
                          ? 'bg-sky-600 text-white'
                          : 'text-slate-400 hover:text-slate-200'
                      }`}
                    >
                      {k}K
                    </button>
                  ),
                )}
              </div>

              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={handleAddFiltered}
                  disabled={filteredMaps.length === 0}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 transition-colors whitespace-nowrap shrink-0 disabled:opacity-40"
                >
                  <Plus className="w-3.5 h-3.5" />
                  Select All ({filteredMaps.length})
                </button>
                <button
                  type="button"
                  onClick={handleRandomHalf}
                  disabled={filteredMaps.length < 2}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 transition-colors whitespace-nowrap shrink-0 disabled:opacity-40"
                >
                  <Shuffle className="w-3.5 h-3.5" />
                  Random Half
                </button>
              </div>
            </div>
          </div>

          {/* Table */}
          {libraryMaps.length === 0 ? (
            <div className="p-10 text-center space-y-4">
              <p className="text-base font-medium text-slate-200">
                No osu!mania beatmaps uploaded yet
              </p>
              <p className="text-sm text-slate-400 max-w-lg mx-auto">
                Click <span className="text-slate-200 font-medium">Upload osu!/Songs Folder</span> or drag and drop your local <span className="font-mono text-slate-300">Songs</span> folder above to load osu!mania beatmaps and audio files.
              </p>
              {presets && (
                <div className="pt-2 flex flex-wrap items-center justify-center gap-2">
                  <button
                    type="button"
                    onClick={() => handleLoadPresetMaplist('mania_lowkey')}
                    className="px-3 py-1.5 text-xs font-medium rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 border border-slate-700 transition-colors whitespace-nowrap shrink-0"
                  >
                    Preview 4K–5K Reference Maplist ({presets.rhythmModels[0]?.mapCount || 194})
                  </button>
                  <button
                    type="button"
                    onClick={() => handleLoadPresetMaplist('mania_highkey')}
                    className="px-3 py-1.5 text-xs font-medium rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-300 border border-slate-700 transition-colors whitespace-nowrap shrink-0"
                  >
                    Preview 6K–10K Reference Maplist ({presets.rhythmModels[1]?.mapCount || 188})
                  </button>
                </div>
              )}
            </div>
          ) : (
            <div className="overflow-x-auto max-h-[480px] overflow-y-auto">
              <table className="w-full text-left border-collapse">
                <thead className="sticky top-0 bg-[#0F1522] border-b border-slate-800 text-xs text-slate-400">
                  <tr>
                    <th className="py-2.5 px-4 font-medium">Map &amp; Difficulty</th>
                    <th className="py-2.5 px-3 font-medium">Mapper</th>
                    <th className="py-2.5 px-3 font-medium text-right">Keys</th>
                    <th className="py-2.5 px-3 font-medium text-right">BPM</th>
                    <th className="py-2.5 px-3 font-medium text-right">Tap / LN</th>
                    <th className="py-2.5 px-3 font-medium text-right">Audio</th>
                    <th className="py-2.5 px-4 font-medium text-right">Action</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-slate-800/70 text-sm">
                  {filteredMaps.slice(0, 300).map((m) => {
                    const isSelected = selectedSet.has(m.id);
                    return (
                      <tr
                        key={m.id}
                        className={`transition-colors hover:bg-slate-800/40 ${
                          isSelected ? 'bg-sky-950/20' : ''
                        }`}
                      >
                        <td className="py-2.5 px-4 max-w-[280px]">
                          <div className="font-medium text-slate-100 truncate">
                            {m.artist_name} - {m.song_title}
                          </div>
                          <div className="text-xs text-slate-400 truncate">
                            [{m.difficulty}]
                          </div>
                        </td>
                        <td className="py-2.5 px-3 text-slate-300 truncate max-w-[130px]">
                          {m.creator_name}
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono text-sky-400 tabular-nums">
                          {m.key_count}K
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono text-slate-300 tabular-nums">
                          {m.bpm}
                        </td>
                        <td className="py-2.5 px-3 text-right font-mono text-slate-300 tabular-nums">
                          {m.n_hitcircles} / {m.n_holds}
                        </td>
                        <td className="py-2.5 px-3 text-right text-xs">
                          <span className={m.audioFile ? 'text-emerald-400' : 'text-slate-500'}>
                            {m.audioFile ? 'Yes' : '—'}
                          </span>
                        </td>
                        <td className="py-2.5 px-4 text-right">
                          <button
                            type="button"
                            onClick={() => toggleMapSelection(m)}
                            className={`inline-flex items-center gap-1 px-2.5 py-1 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                              isSelected
                                ? 'bg-sky-600/20 text-sky-300 border border-sky-500/40 hover:bg-sky-600/30'
                                : 'bg-slate-800 text-slate-300 border border-slate-700 hover:bg-slate-700'
                            }`}
                          >
                            {isSelected ? (
                              <>
                                <Check className="w-3.5 h-3.5" /> Selected
                              </>
                            ) : (
                              <>
                                <Plus className="w-3.5 h-3.5" /> Add
                              </>
                            )}
                          </button>
                        </td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
              {filteredMaps.length > 300 && (
                <div className="px-4 py-2 text-xs text-slate-400 border-t border-slate-800">
                  Showing 300 of {filteredMaps.length} filtered maps. Narrow down with search or key filters.
                </div>
              )}
            </div>
          )}
        </div>

        {/* Right 4 cols: Import/Export Maplist & Send to Training */}
        <div className="xl:col-span-4 bg-[#111827] border border-slate-800 rounded-xl p-5 space-y-4">
          <div className="flex items-center justify-between gap-2">
            <div>
              <h2 className="text-base font-semibold text-slate-100">Dataset Maplist</h2>
              <p className="text-xs text-slate-400 font-mono tabular-nums mt-0.5">
                {selectedMaps.length} maps selected · {maplistLineCount} maplist.txt lines
              </p>
            </div>
            <button
              type="button"
              onClick={handleClearMaplist}
              className="p-2 text-slate-400 hover:text-rose-400 rounded-lg hover:bg-slate-800 transition-colors"
              title="Clear maplist"
            >
              <Trash2 className="w-4 h-4" />
            </button>
          </div>

          {keyCountBreakdown.length > 0 && (
            <div className="text-xs text-slate-300 font-mono tabular-nums py-2 border-y border-slate-800/80">
              Key Distribution:{' '}
              {keyCountBreakdown.map(([k, count], i) => (
                <span key={k}>
                  {i > 0 ? ' · ' : ''}
                  {k}K ({count})
                </span>
              ))}
            </div>
          )}

          <textarea
            value={maplistText}
            onChange={(e) => {
              setMaplistText(e.target.value);
              setSaveFeedback('');
            }}
            rows={12}
            placeholder="# Select beatmaps from the table or import maplist.txt..."
            className="w-full bg-[#0B0F17] border border-slate-800 rounded-lg p-3 text-xs font-mono text-slate-200 placeholder:text-slate-600 focus:outline-none focus:border-sky-500 resize-y"
          />

          <div className="grid grid-cols-2 gap-2.5">
            <button
              type="button"
              onClick={() => maplistImportRef.current?.click()}
              className="inline-flex items-center justify-center gap-1.5 px-3 py-2 text-xs font-medium rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 transition-colors whitespace-nowrap shrink-0"
            >
              <Upload className="w-3.5 h-3.5" />
              Import maplist.txt
            </button>
            <button
              type="button"
              onClick={handleExportMaplist}
              disabled={!maplistText.trim()}
              className="inline-flex items-center justify-center gap-1.5 px-3 py-2 text-xs font-medium rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 transition-colors whitespace-nowrap shrink-0 disabled:opacity-40"
            >
              <Download className="w-3.5 h-3.5" />
              Export maplist.txt
            </button>
          </div>

          {saveFeedback && <p className="text-xs text-emerald-400">{saveFeedback}</p>}

          <div className="pt-2 border-t border-slate-800">
            <button
              type="button"
              onClick={() => onSendToTraining(selectedMaps)}
              disabled={selectedMaps.length === 0}
              className="w-full inline-flex items-center justify-center gap-2 px-4 py-2.5 text-sm font-semibold rounded-lg bg-sky-600 hover:bg-sky-500 text-white transition-colors whitespace-nowrap shrink-0 disabled:opacity-40"
            >
              Send to Training ({selectedMaps.length} Mania Maps)
              <ArrowRight className="w-4 h-4" />
            </button>
            {selectedMaps.length === 0 && (
              <p className="text-xs text-slate-500 mt-2 text-center">
                {libraryMaps.length === 0
                  ? 'Upload your osu!/Songs folder, then select maps to build your maplist.'
                  : 'Select beatmaps from the table (Add / Select All / Random Half) or import maplist.txt to enable Send to Training.'}
              </p>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
