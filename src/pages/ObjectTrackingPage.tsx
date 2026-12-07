import React, { useEffect, useMemo, useState } from 'react';
import { Camera, Film, Layers, Navigation, Radio, Search } from 'lucide-react';
import { useVision } from '../context/VisionContext';
import { fetchSessionById } from '../services/api';
import type { TrackedObjectRecord, TrackingCategoryGroup } from '../types/vision';
import {
  TrackingArena3D,
  type ArenaCameraPreset,
} from '../components/three/TrackingArena3D';
import { CATEGORY_LABELS, getCategoryColor } from '../utils/webgl';

const FILTER_CATEGORIES: TrackingCategoryGroup[] = [
  'all',
  'person',
  'car',
  'bike',
  'bus',
  'truck',
  'animal',
];

export function ObjectTrackingPage() {
  const {
    settings,
    updateSettings,
    activeApiBase,
    sessions,
    liveTracks,
    activeTrackingSessionId,
    setActiveTrackingSessionId,
    setActivePage,
  } = useVision();

  const [sessionTracks, setSessionTracks] = useState<TrackedObjectRecord[]>([]);
  const [loadingSession, setLoadingSession] = useState(false);
  const [categoryFilter, setCategoryFilter] = useState<TrackingCategoryGroup>('all');
  const [searchQuery, setSearchQuery] = useState('');
  const [minConfidence, setMinConfidence] = useState(0);
  const [cameraPreset, setCameraPreset] = useState<ArenaCameraPreset>('perspective');
  const [selectedTrack, setSelectedTrack] = useState<TrackedObjectRecord | null>(null);

  // Load real tracks for a selected stored session
  useEffect(() => {
    if (!activeTrackingSessionId) {
      setSessionTracks([]);
      return;
    }
    let cancelled = false;
    setLoadingSession(true);
    fetchSessionById(activeApiBase, activeTrackingSessionId)
      .then((session) => {
        if (!cancelled) {
          setSessionTracks(session.tracks ?? []);
        }
      })
      .catch(() => {
        if (!cancelled) setSessionTracks([]);
      })
      .finally(() => {
        if (!cancelled) setLoadingSession(false);
      });
    return () => {
      cancelled = true;
    };
  }, [activeApiBase, activeTrackingSessionId]);

  const rawTracks = activeTrackingSessionId ? sessionTracks : liveTracks;

  const filteredTracks = useMemo(() => {
    const q = searchQuery.trim().toLowerCase().replace(/^#/, '');
    return rawTracks.filter((t) => {
      if (categoryFilter !== 'all' && t.category !== categoryFilter) return false;
      if (minConfidence > 0 && t.confidence < minConfidence) return false;
      if (q) {
        const idMatch = String(t.track_id).includes(q);
        const clsMatch = t.class_name.toLowerCase().includes(q);
        const catMatch = t.category.toLowerCase().includes(q);
        if (!idMatch && !clsMatch && !catMatch) return false;
      }
      return true;
    });
  }, [rawTracks, categoryFilter, searchQuery, minConfidence]);

  // Keep selectedTrack synchronized if tracks update
  useEffect(() => {
    if (!selectedTrack) return;
    const updated = filteredTracks.find((t) => t.track_id === selectedTrack.track_id);
    if (updated) {
      if (updated !== selectedTrack) {
        setSelectedTrack(updated);
      }
    } else if (filteredTracks.length === 0) {
      setSelectedTrack(null);
    }
  }, [filteredTracks, selectedTrack]);

  return (
    <div className="space-y-6 pb-10">
      {/* Header & Session Source Switcher */}
      <header className="flex flex-col justify-between gap-4 lg:flex-row lg:items-end">
        <div>
          <h1 className="font-display text-2xl font-bold text-white sm:text-3xl">
            3D Spatial Object Tracking
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Interactive 3D tracking arena rendering real backend ByteTrack and BoT-SORT tracking IDs and movement trajectories.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <select
            aria-label="Select tracking data source"
            value={activeTrackingSessionId ?? '__live__'}
            onChange={(e) => {
              const val = e.target.value;
              setActiveTrackingSessionId(val === '__live__' ? null : val);
              setSelectedTrack(null);
            }}
            className="rounded-xl border border-slate-700 bg-[#050d1e] px-3.5 py-2 text-xs text-slate-200 focus:border-cyan-400 focus:outline-none"
          >
            <option value="__live__">Live Detection Stream ({liveTracks.length} tracks)</option>
            {sessions.map((s) => (
              <option key={s.id} value={s.id}>
                {s.source_name} · {s.unique_tracks} tracks (
                {new Date(s.created_at).toLocaleDateString()})
              </option>
            ))}
          </select>

          <button
            type="button"
            onClick={() => updateSettings({ showTrajectories: !settings.showTrajectories })}
            className={`inline-flex cursor-pointer items-center gap-1.5 rounded-xl border px-3.5 py-2 text-xs font-medium transition-colors whitespace-nowrap ${
              settings.showTrajectories
                ? 'border-cyan-400/45 bg-cyan-500/15 text-cyan-200'
                : 'border-slate-700 bg-[#050d1e] text-slate-400 hover:text-white'
            }`}
          >
            <Navigation className="h-3.5 w-3.5" />
            <span>Trajectories</span>
          </button>
        </div>
      </header>

      {/* Category Filters + Camera View Controls */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-wrap items-center gap-1.5 rounded-xl border border-slate-800 bg-[#050c1d] p-1">
          {FILTER_CATEGORIES.map((cat) => {
            const count =
              cat === 'all'
                ? rawTracks.length
                : rawTracks.filter((t) => t.category === cat).length;
            const active = categoryFilter === cat;
            return (
              <button
                key={cat}
                type="button"
                onClick={() => setCategoryFilter(cat)}
                className={`cursor-pointer rounded-lg px-3 py-1.5 text-xs font-medium transition-colors whitespace-nowrap ${
                  active
                    ? 'bg-cyan-500/20 text-cyan-200'
                    : 'text-slate-400 hover:bg-slate-800/60 hover:text-slate-200'
                }`}
              >
                {CATEGORY_LABELS[cat]}{' '}
                <span className="font-mono-tabular text-[11px] opacity-75">({count})</span>
              </button>
            );
          })}
        </div>

        <div className="flex items-center gap-1.5 rounded-xl border border-slate-800 bg-[#050c1d] p-1 text-xs">
          {(
            [
              { id: 'perspective', label: 'Perspective' },
              { id: 'top', label: 'Top Radar' },
              { id: 'side', label: 'Side Angle' },
            ] as Array<{ id: ArenaCameraPreset; label: string }>
          ).map((cam) => (
            <button
              key={cam.id}
              type="button"
              onClick={() => setCameraPreset(cam.id)}
              className={`cursor-pointer rounded-lg px-3 py-1.5 font-medium transition-colors whitespace-nowrap ${
                cameraPreset === cam.id
                  ? 'bg-blue-500/20 text-blue-200'
                  : 'text-slate-400 hover:text-white'
              }`}
            >
              {cam.label}
            </button>
          ))}
        </div>
      </div>

      {/* Object Search & Confidence Filter Bar */}
      <div className="lab-panel flex flex-wrap items-center justify-between gap-3 rounded-xl px-4 py-2.5 text-xs">
        <div className="relative min-w-[220px] flex-1">
          <Search className="pointer-events-none absolute left-3 top-2 h-3.5 w-3.5 text-slate-500" />
          <input
            type="text"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Search by Tracking ID (e.g. #4) or object class..."
            className="w-full rounded-lg border border-slate-800 bg-[#030712] py-1.5 pl-8 pr-3 text-xs text-slate-100 placeholder-slate-500 focus:border-cyan-400 focus:outline-none"
          />
        </div>

        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-2 text-slate-300">
            <span>Min Confidence:</span>
            <input
              type="range"
              min={0}
              max={0.95}
              step={0.05}
              value={minConfidence}
              onChange={(e) => setMinConfidence(parseFloat(e.target.value))}
              className="w-28 accent-cyan-400"
            />
            <span className="font-mono-tabular text-cyan-300">
              {Math.round(minConfidence * 100)}%
            </span>
          </div>
          {(searchQuery || minConfidence > 0 || categoryFilter !== 'all') && (
            <button
              type="button"
              onClick={() => {
                setSearchQuery('');
                setMinConfidence(0);
                setCategoryFilter('all');
              }}
              className="cursor-pointer rounded-lg border border-slate-700 px-2.5 py-1 text-slate-300 hover:border-cyan-400/50 hover:text-white"
            >
              Reset
            </button>
          )}
        </div>
      </div>

      {/* Main 3D Tracking Viewport + Inspector */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        {/* Interactive 3D Digital Tracking Arena */}
        <div className="relative h-[500px] xl:col-span-8">
          <TrackingArena3D
            tracks={filteredTracks}
            selectedTrackId={selectedTrack?.track_id ?? null}
            onSelectTrack={(tr) => setSelectedTrack(tr)}
            showTrajectories={settings.showTrajectories}
            cameraPreset={cameraPreset}
            accentTheme={settings.accentTheme}
          />

          {/* Subtle empty-state callout when no real backend tracks are loaded */}
          {!loadingSession && filteredTracks.length === 0 && (
            <div className="pointer-events-none absolute inset-0 flex items-center justify-center p-6">
              <div className="lab-hud-surface pointer-events-auto max-w-md rounded-2xl p-6 text-center">
                <Radio className="mx-auto h-7 w-7 text-cyan-400" />
                <h2 className="mt-3 font-display text-base font-bold text-white">
                  No Active Backend Tracks
                </h2>
                <p className="mt-1.5 text-xs leading-relaxed text-slate-400">
                  {rawTracks.length > 0
                    ? `No tracked objects match the "${CATEGORY_LABELS[categoryFilter]}" category filter.`
                    : 'Run Live Camera Detection or upload a video to project real ByteTrack / BoT-SORT tracking IDs and trajectories onto this 3D grid.'}
                </p>
                {rawTracks.length === 0 && (
                  <div className="mt-4 flex flex-wrap items-center justify-center gap-2.5">
                    <button
                      type="button"
                      onClick={() => setActivePage('live')}
                      className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg bg-cyan-400 px-3.5 py-2 text-xs font-bold text-slate-950 hover:bg-cyan-300"
                    >
                      <Camera className="h-3.5 w-3.5" />
                      <span>Start Live Detection</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => setActivePage('upload')}
                      className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-cyan-400/40 px-3.5 py-2 text-xs font-semibold text-cyan-200 hover:bg-cyan-500/15"
                    >
                      <Film className="h-3.5 w-3.5" />
                      <span>Upload Video</span>
                    </button>
                  </div>
                )}
              </div>
            </div>
          )}
        </div>

        {/* Right: Tracked Target Details & List */}
        <div className="space-y-4 xl:col-span-4">
          {/* Selected Object Telemetry */}
          <div className="lab-panel rounded-2xl p-5">
            <div className="flex items-center gap-2">
              <Layers className="h-4 w-4 text-cyan-400" />
              <h2 className="font-display text-base font-bold text-white">Target Inspector</h2>
            </div>

            {selectedTrack ? (
              <div className="mt-4 space-y-3 text-xs">
                <div className="flex items-center justify-between border-b border-slate-800 pb-3">
                  <div>
                    <div className="font-mono-tabular text-lg font-bold text-cyan-300">
                      Track #{selectedTrack.track_id}
                    </div>
                    <div className="capitalize text-slate-300">
                      {selectedTrack.class_name} · {selectedTrack.category}
                    </div>
                  </div>
                  <span className="font-mono-tabular text-sm font-semibold text-white">
                    {(selectedTrack.confidence * 100).toFixed(1)}%
                  </span>
                </div>

                <div className="grid grid-cols-2 gap-2.5">
                  <div className="rounded-lg border border-slate-800 bg-[#030712] p-2.5">
                    <div className="text-slate-400">Status</div>
                    <div className="mt-0.5 capitalize font-semibold text-emerald-400">
                      {selectedTrack.status}
                    </div>
                  </div>
                  <div className="rounded-lg border border-slate-800 bg-[#030712] p-2.5">
                    <div className="text-slate-400">Peak Confidence</div>
                    <div className="mt-0.5 font-mono-tabular font-semibold text-white">
                      {(selectedTrack.max_confidence * 100).toFixed(1)}%
                    </div>
                  </div>
                  <div className="rounded-lg border border-slate-800 bg-[#030712] p-2.5">
                    <div className="text-slate-400">Frame Span</div>
                    <div className="mt-0.5 font-mono-tabular font-semibold text-slate-200">
                      {selectedTrack.first_seen_frame} – {selectedTrack.last_seen_frame}
                    </div>
                  </div>
                  <div className="rounded-lg border border-slate-800 bg-[#030712] p-2.5">
                    <div className="text-slate-400">Trajectory Points</div>
                    <div className="mt-0.5 font-mono-tabular font-semibold text-cyan-300">
                      {selectedTrack.trajectory.length}
                    </div>
                  </div>
                  <div className="rounded-lg border border-slate-800 bg-[#030712] p-2.5">
                    <div className="text-slate-400">
                      Speed {selectedTrack.speed_calibrated ? '(Cal.)' : '(Approx)'}
                    </div>
                    <div className="mt-0.5 font-mono-tabular font-semibold text-violet-300">
                      {typeof selectedTrack.speed_kmh === 'number' && selectedTrack.speed_kmh > 0
                        ? `${selectedTrack.speed_calibrated ? '' : '~'}${selectedTrack.speed_kmh.toFixed(1)} km/h`
                        : '—'}
                    </div>
                  </div>
                  <div className="rounded-lg border border-slate-800 bg-[#030712] p-2.5">
                    <div className="text-slate-400">Gate Crossing</div>
                    <div
                      className={`mt-0.5 font-mono-tabular font-semibold uppercase ${
                        selectedTrack.last_crossing === 'entry'
                          ? 'text-emerald-400'
                          : selectedTrack.last_crossing === 'exit'
                            ? 'text-rose-400'
                            : 'text-slate-400'
                      }`}
                    >
                      {selectedTrack.last_crossing ?? 'None'}
                    </div>
                  </div>
                </div>
              </div>
            ) : (
              <p className="mt-3 text-xs leading-relaxed text-slate-400">
                Click any glowing 3D object marker or list entry below to inspect its tracking ID, confidence score, frame span, and trajectory coordinates.
              </p>
            )}
          </div>

          {/* Tracked Objects List */}
          <div className="lab-panel rounded-2xl p-5">
            <div className="flex items-center justify-between">
              <h2 className="font-display text-base font-bold text-white">Tracked Entities</h2>
              <span className="font-mono-tabular text-xs text-slate-400">
                {filteredTracks.length} total
              </span>
            </div>

            <div className="mt-3 max-h-64 space-y-2 overflow-y-auto pr-1">
              {loadingSession ? (
                <p className="py-6 text-center text-xs text-slate-400">
                  Loading tracked objects...
                </p>
              ) : filteredTracks.length === 0 ? (
                <p className="py-6 text-center text-xs text-slate-500">
                  No tracked objects available.
                </p>
              ) : (
                filteredTracks.map((tr) => {
                  const isSelected = selectedTrack?.track_id === tr.track_id;
                  return (
                    <button
                      key={tr.track_id}
                      type="button"
                      onClick={() => setSelectedTrack(tr)}
                      className={`flex w-full cursor-pointer items-center justify-between rounded-xl border px-3 py-2.5 text-left text-xs transition-colors ${
                        isSelected
                          ? 'border-cyan-400/60 bg-cyan-500/12 text-white'
                          : 'border-slate-800/90 bg-[#030712]/80 text-slate-300 hover:border-slate-600'
                      }`}
                    >
                      <div className="min-w-0">
                        <div className="flex items-center gap-2">
                          <span
                            className="font-mono-tabular font-bold"
                            style={{ color: getCategoryColor(tr.category) }}
                          >
                            #{tr.track_id}
                          </span>
                          <span className="truncate capitalize font-medium text-slate-100">
                            {tr.class_name}
                          </span>
                        </div>
                        <div className="mt-0.5 text-[11px] text-slate-400">
                          {tr.status} · {tr.trajectory.length} pts
                          {typeof tr.speed_kmh === 'number' && tr.speed_kmh > 0.2
                            ? ` · ${tr.speed_calibrated ? '' : '~'}${tr.speed_kmh.toFixed(1)} km/h`
                            : ''}
                          {tr.last_crossing ? ` · ${tr.last_crossing.toUpperCase()}` : ''}
                        </div>
                      </div>
                      <span className="font-mono-tabular font-semibold text-cyan-200">
                        {(tr.confidence * 100).toFixed(0)}%
                      </span>
                    </button>
                  );
                })
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
