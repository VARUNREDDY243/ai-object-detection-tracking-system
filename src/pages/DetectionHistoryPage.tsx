import React, { useMemo, useState } from 'react';
import {
  Clock,
  Download,
  Film,
  Radio,
  RefreshCw,
  Search,
  Server,
  Trash2,
  Camera,
} from 'lucide-react';
import { useVision } from '../context/VisionContext';
import { getCategoryColor } from '../utils/webgl';

export function DetectionHistoryPage() {
  const {
    sessions,
    sessionsLoading,
    refreshSessions,
    removeSession,
    wipeSessions,
    setActivePage,
    setActiveTrackingSessionId,
    activeApiBase,
    health,
    setSetupModalOpen,
  } = useVision();

  const [query, setQuery] = useState('');
  const [sourceFilter, setSourceFilter] = useState<'all' | 'webcam' | 'video'>('all');
  const [confirmClear, setConfirmClear] = useState(false);
  const [deletingId, setDeletingId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const filteredSessions = useMemo(() => {
    const q = query.trim().toLowerCase();
    return sessions.filter((s) => {
      if (sourceFilter !== 'all' && s.source_type !== sourceFilter) return false;
      if (!q) return true;
      return (
        s.source_name.toLowerCase().includes(q) ||
        s.id.toLowerCase().includes(q) ||
        s.model_name.toLowerCase().includes(q)
      );
    });
  }, [sessions, query, sourceFilter]);

  const handleDelete = async (id: string) => {
    setError(null);
    setDeletingId(id);
    try {
      await removeSession(id);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to delete session.');
    } finally {
      setDeletingId(null);
    }
  };

  const handleClearAll = async () => {
    setError(null);
    try {
      await wipeSessions();
      setConfirmClear(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to clear history.');
    }
  };

  return (
    <div className="space-y-6 pb-10">
      <header className="flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
        <div>
          <h1 className="font-display text-2xl font-bold text-white sm:text-3xl">
            Detection History
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Stored webcam and uploaded video detection sessions persisted in the FastAPI SQLite database.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            onClick={() => void refreshSessions()}
            disabled={sessionsLoading}
            className="inline-flex cursor-pointer items-center gap-2 rounded-xl border border-slate-700 bg-[#050d1e] px-3.5 py-2 text-xs font-medium text-slate-200 hover:border-cyan-400/50 hover:text-white disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${sessionsLoading ? 'animate-spin' : ''}`} />
            <span>Refresh</span>
          </button>

          {sessions.length > 0 && !confirmClear && (
            <button
              type="button"
              onClick={() => setConfirmClear(true)}
              className="inline-flex cursor-pointer items-center gap-2 rounded-xl border border-rose-500/35 bg-rose-500/10 px-3.5 py-2 text-xs font-semibold text-rose-200 hover:bg-rose-500/20"
            >
              <Trash2 className="h-3.5 w-3.5" />
              <span>Clear History</span>
            </button>
          )}

          {confirmClear && (
            <div className="flex items-center gap-2 rounded-xl border border-rose-500/40 bg-rose-950/40 px-3 py-1.5 text-xs">
              <span className="text-rose-200">Delete all sessions?</span>
              <button
                type="button"
                onClick={() => void handleClearAll()}
                className="cursor-pointer rounded-md bg-rose-500 px-2.5 py-1 font-semibold text-white hover:bg-rose-400"
              >
                Confirm
              </button>
              <button
                type="button"
                onClick={() => setConfirmClear(false)}
                className="cursor-pointer rounded-md border border-slate-700 px-2.5 py-1 text-slate-300 hover:text-white"
              >
                Cancel
              </button>
            </div>
          )}
        </div>
      </header>

      {/* Search & Filter Toolbar */}
      <div className="flex flex-col justify-between gap-3 sm:flex-row sm:items-center">
        <div className="relative flex-1 max-w-md">
          <Search className="pointer-events-none absolute left-3.5 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-500" />
          <input
            type="search"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Search by video name, model, or session ID..."
            className="w-full rounded-xl border border-slate-800 bg-[#050d1e] py-2 pl-10 pr-4 text-xs text-slate-100 placeholder-slate-500 focus:border-cyan-400 focus:outline-none"
          />
        </div>

        <div className="flex items-center gap-1 rounded-xl border border-slate-800 bg-[#050c1d] p-1 text-xs">
          {(
            [
              { id: 'all', label: 'All Sessions' },
              { id: 'webcam', label: 'Live Camera' },
              { id: 'video', label: 'Video Uploads' },
            ] as const
          ).map((tab) => (
            <button
              key={tab.id}
              type="button"
              onClick={() => setSourceFilter(tab.id)}
              className={`cursor-pointer rounded-lg px-3 py-1.5 font-medium transition-colors whitespace-nowrap ${
                sourceFilter === tab.id
                  ? 'bg-cyan-500/20 text-cyan-200'
                  : 'text-slate-400 hover:text-white'
              }`}
            >
              {tab.label}
            </button>
          ))}
        </div>
      </div>

      {error && (
        <div className="rounded-xl border border-rose-500/35 bg-rose-950/30 px-4 py-3 text-xs text-rose-200">
          {error}
        </div>
      )}

      {/* Sessions List */}
      {sessionsLoading ? (
        <div className="space-y-3">
          {[1, 2, 3].map((n) => (
            <div
              key={n}
              className="lab-panel h-28 animate-pulse rounded-2xl opacity-60"
            />
          ))}
        </div>
      ) : filteredSessions.length === 0 ? (
        <div className="lab-panel flex flex-col items-center justify-center rounded-2xl p-12 text-center">
          <Clock className="h-10 w-10 text-cyan-400/80" />
          <h2 className="mt-4 font-display text-lg font-bold text-white">
            {sessions.length === 0 ? 'No Detection Sessions Stored' : 'No Matching Sessions'}
          </h2>
          <p className="mt-1.5 max-w-md text-sm text-slate-400">
            {sessions.length === 0
              ? health.connected
                ? 'Complete a Live Camera Detection stream or upload a video to record actual session statistics and trajectories.'
                : 'Start the Python FastAPI server to store and review real detection sessions.'
              : 'Try adjusting your search query or source filter.'}
          </p>
          {sessions.length === 0 && (
            <div className="mt-5 flex flex-wrap items-center justify-center gap-3">
              {!health.connected ? (
                <button
                  type="button"
                  onClick={() => setSetupModalOpen(true)}
                  className="inline-flex cursor-pointer items-center gap-2 rounded-xl bg-cyan-400 px-5 py-2.5 text-xs font-bold text-slate-950 hover:bg-cyan-300"
                >
                  <Server className="h-4 w-4" />
                  <span>Open Backend Setup</span>
                </button>
              ) : (
                <>
                  <button
                    type="button"
                    onClick={() => setActivePage('live')}
                    className="inline-flex cursor-pointer items-center gap-2 rounded-xl bg-cyan-400 px-4 py-2.5 text-xs font-bold text-slate-950 hover:bg-cyan-300"
                  >
                    <Camera className="h-4 w-4" />
                    <span>Start Live Detection</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => setActivePage('upload')}
                    className="inline-flex cursor-pointer items-center gap-2 rounded-xl border border-cyan-400/40 px-4 py-2.5 text-xs font-semibold text-cyan-200 hover:bg-cyan-500/15"
                  >
                    <Film className="h-4 w-4" />
                    <span>Upload Video</span>
                  </button>
                </>
              )}
            </div>
          )}
        </div>
      ) : (
        <div className="space-y-4">
          {filteredSessions.map((session) => {
            const downloadHref = session.download_url
              ? session.download_url.startsWith('http') || session.download_url.startsWith('blob:')
                ? session.download_url
                : `${activeApiBase.replace(/\/+$/, '')}${session.download_url}`
              : null;

            return (
              <article
                key={session.id}
                className="lab-panel rounded-2xl p-5 transition-colors hover:border-cyan-400/35"
              >
                <div className="flex flex-col justify-between gap-4 lg:flex-row lg:items-center">
                  <div className="min-w-0 space-y-1.5">
                    <div className="flex flex-wrap items-center gap-2">
                      {session.source_type === 'video' ? (
                        <Film className="h-4 w-4 shrink-0 text-blue-400" />
                      ) : (
                        <Camera className="h-4 w-4 shrink-0 text-cyan-400" />
                      )}
                      <h2 className="truncate font-display text-base font-bold text-white">
                        {session.source_name}
                      </h2>
                    </div>

                    {/* Clean unboxed metadata with typographic separators */}
                    <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1 font-mono-tabular text-xs text-slate-400">
                      <span>{new Date(session.created_at).toLocaleString()}</span>
                      <span aria-hidden="true">·</span>
                      <span>{session.model_name}</span>
                      <span aria-hidden="true">·</span>
                      <span className="capitalize">{session.tracker_name}</span>
                      <span aria-hidden="true">·</span>
                      <span>{session.total_frames} frames</span>
                      <span aria-hidden="true">·</span>
                      <span>
                        Avg Conf {(session.average_confidence * 100).toFixed(1)}%
                      </span>
                    </div>
                  </div>

                  {/* Numeric KPIs + Actions */}
                  <div className="flex flex-wrap items-center gap-4">
                    <div className="flex items-center gap-5 border-r border-slate-800 pr-5 font-mono-tabular">
                      <div>
                        <div className="text-[11px] text-slate-500">Detections</div>
                        <div className="text-base font-bold text-white">
                          {session.total_detections.toLocaleString()}
                        </div>
                      </div>
                      <div>
                        <div className="text-[11px] text-slate-500">Track IDs</div>
                        <div className="text-base font-bold text-cyan-300">
                          {session.unique_tracks.toLocaleString()}
                        </div>
                      </div>
                      {(typeof session.entry_count === 'number' ||
                        typeof session.exit_count === 'number') && (
                        <div>
                          <div className="text-[11px] text-slate-500">IN / OUT</div>
                          <div className="text-base font-bold">
                            <span className="text-emerald-400">{session.entry_count ?? 0}</span>
                            <span className="mx-1 text-slate-600">/</span>
                            <span className="text-rose-400">{session.exit_count ?? 0}</span>
                          </div>
                        </div>
                      )}
                    </div>

                    <div className="flex flex-wrap items-center gap-2">
                      <button
                        type="button"
                        onClick={() => {
                          setActiveTrackingSessionId(session.id);
                          setActivePage('tracking');
                        }}
                        className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-cyan-500/35 bg-cyan-500/10 px-3 py-1.5 text-xs font-medium text-cyan-200 hover:bg-cyan-500/20 whitespace-nowrap"
                      >
                        <Radio className="h-3.5 w-3.5" />
                        <span>3D Tracks</span>
                      </button>

                      {downloadHref && (
                        <a
                          href={downloadHref}
                          download
                          className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-500/35 bg-emerald-500/10 px-3 py-1.5 text-xs font-medium text-emerald-200 hover:bg-emerald-500/20 whitespace-nowrap"
                        >
                          <Download className="h-3.5 w-3.5" />
                          <span>Video</span>
                        </a>
                      )}

                      <button
                        type="button"
                        onClick={() => void handleDelete(session.id)}
                        disabled={deletingId === session.id}
                        aria-label={`Delete session ${session.source_name}`}
                        className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-slate-700 px-2.5 py-1.5 text-xs text-slate-400 hover:border-rose-500/50 hover:text-rose-300 disabled:opacity-50"
                      >
                        <Trash2 className="h-3.5 w-3.5" />
                        <span>Delete</span>
                      </button>
                    </div>
                  </div>
                </div>

                {/* Category Statistics Row */}
                {Object.keys(session.category_counts || {}).length > 0 && (
                  <div className="mt-4 flex flex-wrap items-center gap-x-5 gap-y-1.5 border-t border-slate-800/80 pt-3 text-xs">
                    {Object.entries(session.category_counts || {}).map(([cat, count]) => (
                      <div key={cat} className="flex items-center gap-1.5">
                        <span className="capitalize text-slate-400">{cat}:</span>
                        <span
                          className="font-mono-tabular font-semibold"
                          style={{ color: getCategoryColor(cat) }}
                        >
                          {count}
                        </span>
                      </div>
                    ))}
                  </div>
                )}
              </article>
            );
          })}
        </div>
      )}
    </div>
  );
}
