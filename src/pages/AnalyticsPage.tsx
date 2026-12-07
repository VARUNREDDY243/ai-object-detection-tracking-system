import React, { useEffect, useMemo, useRef, useState } from 'react';
import {
  BarChart3,
  Download,
  FileSpreadsheet,
  FileText,
  Flame,
  RefreshCw,
  Server,
} from 'lucide-react';
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Legend,
  Line,
  LineChart,
  Pie,
  PieChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { useVision } from '../context/VisionContext';
import { getAnalyticsCsvExportUrl } from '../services/api';
import {
  drawHeatmapOverlay,
  exportAnalyticsCsv,
  exportAnalyticsPdf,
} from '../services/reportExport';
import type { AnalyticsPeriod, HeatmapData } from '../types/vision';
import { TiltCard3D } from '../components/ui/TiltCard3D';
import { getCategoryColor } from '../utils/webgl';

const TOOLTIP_STYLE = {
  backgroundColor: '#050c1e',
  border: '1px solid rgba(56, 189, 248, 0.25)',
  borderRadius: '10px',
  fontSize: '12px',
  color: '#e2e8f0',
};

function StoredHeatmapCanvas({ heatmap }: { heatmap: HeatmapData | null | undefined }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    // Subtle spatial reference grid
    ctx.fillStyle = '#030712';
    ctx.fillRect(0, 0, w, h);
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.08)';
    ctx.lineWidth = 1;
    for (let x = 0; x <= w; x += w / 12) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, h);
      ctx.stroke();
    }
    for (let y = 0; y <= h; y += h / 8) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    }

    if (heatmap && heatmap.max_value > 0) {
      drawHeatmapOverlay(ctx, heatmap, 0, 0, w, h, 0.85);
    }
  }, [heatmap]);

  const hasHeat = Boolean(heatmap && heatmap.max_value > 0);

  return (
    <div className="relative overflow-hidden rounded-xl border border-cyan-500/25 bg-[#030712]">
      <canvas ref={canvasRef} width={640} height={360} className="aspect-video w-full block" />
      {!hasHeat && (
        <div className="absolute inset-0 flex flex-col items-center justify-center p-4 text-center">
          <Flame className="h-7 w-7 text-slate-600" />
          <p className="mt-2 max-w-xs text-xs text-slate-400">
            No spatial heatmap cells recorded yet. Run Live Detection or Video Upload to capture real movement density zones.
          </p>
        </div>
      )}
      {hasHeat && (
        <div className="flex items-center justify-between border-t border-slate-800/80 bg-[#040a18] px-3 py-2 text-[11px] text-slate-400">
          <span>Low Activity</span>
          <div className="mx-3 h-2 flex-1 rounded-full bg-gradient-to-r from-cyan-400/60 via-amber-400 to-rose-500" />
          <span>High Density ({heatmap?.max_value} hits)</span>
        </div>
      )}
    </div>
  );
}

export function AnalyticsPage() {
  const {
    analytics,
    analyticsLoading,
    refreshAnalytics,
    sessions,
    activeApiBase,
    health,
    setSetupModalOpen,
  } = useVision();

  const [selectedSessionId, setSelectedSessionId] = useState<string>('');
  const [period, setPeriod] = useState<AnalyticsPeriod>('daily');
  const [exportingCsv, setExportingCsv] = useState(false);
  const [exportError, setExportError] = useState<string | null>(null);

  useEffect(() => {
    if (health.connected) {
      void refreshAnalytics(selectedSessionId || undefined, period);
    }
  }, [health.connected, period, refreshAnalytics, selectedSessionId]);

  const scopedSessions = useMemo(
    () => (selectedSessionId ? sessions.filter((s) => s.id === selectedSessionId) : sessions),
    [selectedSessionId, sessions],
  );

  const handleExportCsv = async () => {
    setExportError(null);
    setExportingCsv(true);
    try {
      const url = getAnalyticsCsvExportUrl(activeApiBase, period, selectedSessionId || undefined);
      const res = await fetch(url);
      const contentType = res.headers.get('content-type')?.toLowerCase() || '';
      if (!res.ok || !contentType.includes('text/csv')) {
        throw new Error('Backend CSV route unavailable');
      }
      const blob = await res.blob();
      const dlUrl = URL.createObjectURL(blob);
      const a = document.createElement('a');
      a.href = dlUrl;
      a.download = `visionlab-report-${period}-${new Date().toISOString().slice(0, 10)}.csv`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
      window.setTimeout(() => URL.revokeObjectURL(dlUrl), 1000);
    } catch {
      try {
        exportAnalyticsCsv(analytics, scopedSessions, period);
      } catch (err) {
        setExportError(err instanceof Error ? err.message : 'Unable to generate CSV report.');
      }
    } finally {
      setExportingCsv(false);
    }
  };

  const handleExportPdf = () => {
    setExportError(null);
    try {
      exportAnalyticsPdf(analytics, scopedSessions, period);
    } catch (err) {
      setExportError(err instanceof Error ? err.message : 'Unable to generate PDF report.');
    }
  };

  const safeNum = (val: unknown): number => {
    const n = Number(val);
    return Number.isFinite(n) ? n : 0;
  };

  const totalPeopleDet = safeNum(analytics.total_people);
  const peopleCountVal = safeNum(analytics.total_people_unique) || totalPeopleDet;
  const totalVehiclesDet = safeNum(analytics.total_vehicles);
  const vehiclesCountVal = safeNum(analytics.total_vehicles_unique) || totalVehiclesDet;
  const avgConfidenceVal = safeNum(analytics.average_confidence);
  const maxSpeedVal = safeNum(analytics.max_speed_kmh);

  const kpiCards = [
    {
      label: 'Total Detections',
      value: safeNum(analytics.total_detected_objects).toLocaleString(),
      sub: `${safeNum(analytics.processed_frames).toLocaleString()} frames`,
      accent: 'text-white',
    },
    {
      label: 'People Counted',
      value: peopleCountVal.toLocaleString(),
      sub: `${totalPeopleDet.toLocaleString()} detections`,
      accent: 'text-cyan-300',
    },
    {
      label: 'Vehicles Counted',
      value: vehiclesCountVal.toLocaleString(),
      sub: `${totalVehiclesDet.toLocaleString()} detections`,
      accent: 'text-blue-300',
    },
    {
      label: 'Entry / Exit Line',
      value: `${safeNum(analytics.total_entries)} / ${safeNum(analytics.total_exits)}`,
      sub: 'IN / OUT crossings',
      accent: 'text-emerald-300',
    },
    {
      label: 'Tracked IDs',
      value: safeNum(analytics.active_tracking_ids).toLocaleString(),
      sub: `${safeNum(analytics.total_alerts)} alerts`,
      accent: 'text-violet-300',
    },
    {
      label: 'Avg. Confidence',
      value: avgConfidenceVal > 0 ? `${(avgConfidenceVal * 100).toFixed(1)}%` : '0.0%',
      sub:
        maxSpeedVal > 0
          ? `Peak ~${maxSpeedVal.toFixed(1)} km/h`
          : `${safeNum(analytics.total_sessions)} sessions`,
      accent: 'text-amber-300',
    },
  ];

  const vehicleBreakdown = {
    car: safeNum(analytics.vehicle_breakdown?.car),
    bike: safeNum(analytics.vehicle_breakdown?.bike),
    bus: safeNum(analytics.vehicle_breakdown?.bus),
    truck: safeNum(analytics.vehicle_breakdown?.truck),
  };
  const periodRows = Array.isArray(analytics.period_summary) ? analytics.period_summary : [];
  const categoryDist = Array.isArray(analytics.category_distribution)
    ? analytics.category_distribution
    : [];
  const hasData =
    safeNum(analytics.total_detected_objects) > 0 || safeNum(analytics.processed_frames) > 0;

  return (
    <div className="space-y-6 pb-10">
      {/* Header + Period Switcher + Export Reports (CSV / PDF) */}
      <header className="flex flex-col justify-between gap-4 xl:flex-row xl:items-end">
        <div>
          <h1 className="font-display text-2xl font-bold text-white sm:text-3xl">
            Detection Analytics &amp; Reports
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Daily and weekly detection summaries, vehicle category breakdown, movement heatmaps, and real PDF / CSV report exports.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          {/* Period Selector */}
          <div className="flex items-center rounded-xl border border-slate-800 bg-[#050d1e] p-1 text-xs">
            {(
              [
                { id: 'all', label: 'All Time' },
                { id: 'daily', label: 'Daily' },
                { id: 'weekly', label: 'Weekly' },
              ] as Array<{ id: AnalyticsPeriod; label: string }>
            ).map((tab) => (
              <button
                key={tab.id}
                type="button"
                onClick={() => setPeriod(tab.id)}
                className={`cursor-pointer rounded-lg px-3 py-1.5 font-medium transition-colors whitespace-nowrap ${
                  period === tab.id
                    ? 'bg-cyan-500/20 text-cyan-200'
                    : 'text-slate-400 hover:text-white'
                }`}
              >
                {tab.label}
              </button>
            ))}
          </div>

          <select
            aria-label="Filter analytics by session"
            value={selectedSessionId}
            onChange={(e) => setSelectedSessionId(e.target.value)}
            className="rounded-xl border border-slate-700 bg-[#050d1e] px-3 py-2 text-xs text-slate-200 focus:border-cyan-400 focus:outline-none"
          >
            <option value="">All Stored Sessions ({sessions.length})</option>
            {sessions.map((s) => (
              <option key={s.id} value={s.id}>
                {s.source_name} ({new Date(s.created_at).toLocaleDateString()})
              </option>
            ))}
          </select>

          <button
            type="button"
            onClick={() => void handleExportCsv()}
            disabled={exportingCsv}
            className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-emerald-500/40 bg-emerald-500/15 px-3.5 py-2 text-xs font-semibold text-emerald-200 transition-colors hover:bg-emerald-500/25 disabled:opacity-50 whitespace-nowrap"
          >
            <FileSpreadsheet className="h-3.5 w-3.5" />
            <span>{exportingCsv ? 'Exporting...' : 'Export CSV'}</span>
          </button>

          <button
            type="button"
            onClick={handleExportPdf}
            className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl bg-cyan-400 px-3.5 py-2 text-xs font-bold text-slate-950 transition-colors hover:bg-cyan-300 whitespace-nowrap"
          >
            <FileText className="h-3.5 w-3.5" />
            <span>Export PDF</span>
          </button>

          <button
            type="button"
            onClick={() => void refreshAnalytics(selectedSessionId || undefined, period)}
            disabled={analyticsLoading}
            aria-label="Refresh analytics"
            className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-slate-700 bg-[#050d1e] px-3 py-2 text-xs font-medium text-slate-200 hover:border-cyan-400/50 hover:text-white disabled:opacity-50"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${analyticsLoading ? 'animate-spin' : ''}`} />
          </button>
        </div>
      </header>

      {exportError && (
        <div className="rounded-xl border border-rose-500/35 bg-rose-950/30 px-4 py-3 text-xs text-rose-200">
          {exportError}
        </div>
      )}

      {/* 3D Tilted KPI Metric Cards */}
      <section className="grid grid-cols-2 gap-4 md:grid-cols-3 xl:grid-cols-6">
        {kpiCards.map((kpi) => (
          <TiltCard3D key={kpi.label} className="p-4">
            <div className="text-xs text-slate-400">{kpi.label}</div>
            <div className={`mt-1.5 font-mono-tabular text-2xl font-bold ${kpi.accent}`}>
              {kpi.value}
            </div>
            <div className="mt-0.5 font-mono-tabular text-[11px] text-slate-500">{kpi.sub}</div>
          </TiltCard3D>
        ))}
      </section>

      {/* Vehicle Category-Wise Summary Strip */}
      <section className="lab-panel rounded-2xl p-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="font-display text-sm font-bold text-white">
            Vehicle Category Statistics
          </h2>
          <span className="font-mono-tabular text-xs text-slate-400">
            Total Vehicles: {vehicleBreakdown.car + vehicleBreakdown.bike + vehicleBreakdown.bus + vehicleBreakdown.truck}
          </span>
        </div>
        <div className="mt-3 grid grid-cols-2 gap-3 sm:grid-cols-4">
          {(
            [
              { key: 'car', label: 'Cars', color: '#3b82f6' },
              { key: 'bike', label: 'Bikes / Motorcycles', color: '#06b6d4' },
              { key: 'bus', label: 'Buses', color: '#f59e0b' },
              { key: 'truck', label: 'Trucks', color: '#8b5cf6' },
            ] as const
          ).map((item) => (
            <div
              key={item.key}
              className="flex items-center justify-between rounded-xl border border-slate-800 bg-[#030712] px-4 py-3"
            >
              <span className="text-xs text-slate-300">{item.label}</span>
              <span
                className="font-mono-tabular text-xl font-bold"
                style={{ color: item.color }}
              >
                {vehicleBreakdown[item.key].toLocaleString()}
              </span>
            </div>
          ))}
        </div>
      </section>

      {!hasData ? (
        <div className="lab-panel flex flex-col items-center justify-center rounded-2xl p-12 text-center">
          <BarChart3 className="h-10 w-10 text-cyan-400/80" />
          <h2 className="mt-4 font-display text-lg font-bold text-white">
            No Analytics Data Recorded Yet
          </h2>
          <p className="mt-1.5 max-w-md text-sm text-slate-400">
            {health.connected
              ? 'Run Live Camera Detection or process an uploaded video to populate real daily/weekly summaries, category distributions, heatmaps, and downloadable reports.'
              : 'Connect your Python FastAPI YOLO11 backend and run a detection session to view real analytics.'}
          </p>
          {!health.connected && (
            <button
              type="button"
              onClick={() => setSetupModalOpen(true)}
              className="mt-5 inline-flex cursor-pointer items-center gap-2 rounded-xl bg-cyan-400 px-5 py-2.5 text-xs font-bold text-slate-950 hover:bg-cyan-300"
            >
              <Server className="h-4 w-4" />
              <span>Configure FastAPI Backend</span>
            </button>
          )}
        </div>
      ) : (
        <>
          {/* Row 1: Daily / Weekly Period Summary + Spatial Movement Heatmap */}
          <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
            <div className="lab-panel rounded-2xl p-5 xl:col-span-7">
              <div className="flex items-center justify-between">
                <div>
                  <h2 className="font-display text-base font-bold text-white">
                    {period === 'weekly'
                      ? 'Weekly Detection Summary'
                      : period === 'daily'
                        ? 'Daily Detection Summary'
                        : 'Session Period Summary'}
                  </h2>
                  <p className="mt-0.5 text-xs text-slate-400">
                    Real aggregated people, vehicles, and entry/exit counts grouped by{' '}
                    {period === 'weekly' ? 'ISO week' : 'calendar date'}
                  </p>
                </div>
                <button
                  type="button"
                  onClick={handleExportPdf}
                  className="inline-flex cursor-pointer items-center gap-1 text-xs text-cyan-300 hover:text-cyan-200"
                >
                  <Download className="h-3.5 w-3.5" />
                  <span>PDF</span>
                </button>
              </div>

              <div className="mt-4 h-64 w-full">
                {periodRows.length > 0 ? (
                  <ResponsiveContainer width="100%" height={256} minWidth={0}>
                    <BarChart
                      data={periodRows}
                      margin={{ top: 10, right: 16, left: 0, bottom: 8 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" />
                      <XAxis dataKey="period_label" stroke="#94a3b8" fontSize={11} tickLine={false} />
                      <YAxis stroke="#94a3b8" fontSize={11} tickLine={false} />
                      <Tooltip contentStyle={TOOLTIP_STYLE} />
                      <Legend wrapperStyle={{ fontSize: '12px' }} />
                      <Bar dataKey="people" name="People" fill="#22d3ee" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="vehicles" name="Vehicles" fill="#3b82f6" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="entries" name="Entries" fill="#10b981" radius={[4, 4, 0, 0]} />
                      <Bar dataKey="exits" name="Exits" fill="#f43f5e" radius={[4, 4, 0, 0]} />
                    </BarChart>
                  </ResponsiveContainer>
                ) : (
                  <div className="flex h-full items-center justify-center rounded-xl border border-slate-800/80 bg-[#030712]/60 text-xs text-slate-400">
                    No sessions recorded in the selected {period} window.
                  </div>
                )}
              </div>

              {periodRows.length > 0 && (
                <div className="mt-4 overflow-x-auto border-t border-slate-800/80 pt-3">
                  <table className="w-full text-left font-mono-tabular text-xs">
                    <thead>
                      <tr className="text-[11px] text-slate-400">
                        <th className="pb-2 pr-3 font-medium">Period</th>
                        <th className="pb-2 pr-3 font-medium">Sessions</th>
                        <th className="pb-2 pr-3 font-medium">Detections</th>
                        <th className="pb-2 pr-3 font-medium">People</th>
                        <th className="pb-2 pr-3 font-medium">Vehicles</th>
                        <th className="pb-2 pr-3 font-medium">IN / OUT</th>
                        <th className="pb-2 font-medium">Conf</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-800/60 text-slate-200">
                      {periodRows.slice(-8).map((row) => (
                        <tr key={row.date_key}>
                          <td className="py-1.5 pr-3 text-cyan-300">{row.period_label}</td>
                          <td className="py-1.5 pr-3">{row.sessions}</td>
                          <td className="py-1.5 pr-3">{row.total_detections}</td>
                          <td className="py-1.5 pr-3">{row.people}</td>
                          <td className="py-1.5 pr-3">{row.vehicles}</td>
                          <td className="py-1.5 pr-3">
                            <span className="text-emerald-400">{row.entries}</span>
                            <span className="mx-1 text-slate-600">/</span>
                            <span className="text-rose-400">{row.exits}</span>
                          </td>
                          <td className="py-1.5">{(safeNum(row.avg_confidence) * 100).toFixed(1)}%</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </div>

            <div className="lab-panel rounded-2xl p-5 xl:col-span-5">
              <div className="flex items-center gap-2">
                <Flame className="h-4 w-4 text-amber-400" />
                <h2 className="font-display text-base font-bold text-white">
                  Spatial Movement Heatmap
                </h2>
              </div>
              <p className="mt-0.5 text-xs text-slate-400">
                Aggregated 24×16 object trajectory density highlighting frequently visited zones
              </p>
              <div className="mt-4">
                <StoredHeatmapCanvas heatmap={analytics.aggregated_heatmap} />
              </div>
            </div>
          </div>

          {/* Row 2: Category Distribution Bar + Pie */}
          <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
            <div className="lab-panel rounded-2xl p-5 xl:col-span-7">
              <h2 className="font-display text-base font-bold text-white">
                Category Distribution
              </h2>
              <p className="mt-0.5 text-xs text-slate-400">
                Total YOLO detections grouped by object class category
              </p>
              <div className="mt-4 h-[280px] w-full">
                {categoryDist.length > 0 ? (
                  <ResponsiveContainer width="100%" height={280} minWidth={0}>
                    <BarChart
                      data={categoryDist}
                      margin={{ top: 10, right: 16, left: 0, bottom: 8 }}
                    >
                      <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" />
                      <XAxis
                        dataKey="label"
                        stroke="#94a3b8"
                        fontSize={12}
                        tickLine={false}
                      />
                      <YAxis stroke="#94a3b8" fontSize={12} tickLine={false} />
                      <Tooltip contentStyle={TOOLTIP_STYLE} />
                      <Bar dataKey="count" name="Detections" radius={[6, 6, 0, 0]}>
                        {categoryDist.map((entry) => (
                          <Cell key={entry.category} fill={getCategoryColor(entry.category)} />
                        ))}
                      </Bar>
                    </BarChart>
                  </ResponsiveContainer>
                ) : (
                  <div className="flex h-full items-center justify-center rounded-xl border border-slate-800/80 bg-[#030712]/60 text-xs text-slate-400">
                    No category detections in this range.
                  </div>
                )}
              </div>
            </div>

            <div className="lab-panel rounded-2xl p-5 xl:col-span-5">
              <h2 className="font-display text-base font-bold text-white">
                Category Share
              </h2>
              <p className="mt-0.5 text-xs text-slate-400">
                Proportional breakdown of detected entities
              </p>
              <div className="mt-4 h-[280px] w-full">
                {categoryDist.length > 0 ? (
                  <ResponsiveContainer width="100%" height={280} minWidth={0}>
                    <PieChart>
                      <Pie
                        data={categoryDist}
                        dataKey="count"
                        nameKey="label"
                        cx="50%"
                        cy="50%"
                        innerRadius={56}
                        outerRadius={92}
                        paddingAngle={3}
                      >
                        {categoryDist.map((entry) => (
                          <Cell key={entry.category} fill={getCategoryColor(entry.category)} />
                        ))}
                      </Pie>
                      <Tooltip contentStyle={TOOLTIP_STYLE} />
                      <Legend wrapperStyle={{ fontSize: '12px', color: '#cbd5e1' }} />
                    </PieChart>
                  </ResponsiveContainer>
                ) : (
                  <div className="flex h-full items-center justify-center rounded-xl border border-slate-800/80 bg-[#030712]/60 text-xs text-slate-400">
                    No category distribution recorded.
                  </div>
                )}
              </div>
            </div>
          </div>

          {/* Row 3: Detection Timeline & Object Counting Graphs */}
          <div className="grid grid-cols-1 gap-6 xl:grid-cols-2">
            <div className="lab-panel rounded-2xl p-5">
              <h2 className="font-display text-base font-bold text-white">
                Detection Timeline
              </h2>
              <p className="mt-0.5 text-xs text-slate-400">
                Total detections across processed frames / sessions
              </p>
              <div className="mt-4 h-[280px] w-full">
                <ResponsiveContainer width="100%" height={280} minWidth={0}>
                  <AreaChart
                    data={Array.isArray(analytics.detection_timeline) ? analytics.detection_timeline : []}
                    margin={{ top: 10, right: 16, left: 0, bottom: 8 }}
                  >
                    <defs>
                      <linearGradient id="totalDetGrad" x1="0" y1="0" x2="0" y2="1">
                        <stop offset="5%" stopColor="#22d3ee" stopOpacity={0.45} />
                        <stop offset="95%" stopColor="#22d3ee" stopOpacity={0.02} />
                      </linearGradient>
                    </defs>
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" />
                    <XAxis dataKey="label" stroke="#94a3b8" fontSize={11} tickLine={false} />
                    <YAxis stroke="#94a3b8" fontSize={11} tickLine={false} />
                    <Tooltip contentStyle={TOOLTIP_STYLE} />
                    <Area
                      type="monotone"
                      dataKey="total"
                      name="Total Objects"
                      stroke="#22d3ee"
                      strokeWidth={2}
                      fill="url(#totalDetGrad)"
                    />
                  </AreaChart>
                </ResponsiveContainer>
              </div>
            </div>

            <div className="lab-panel rounded-2xl p-5">
              <h2 className="font-display text-base font-bold text-white">
                Object Counting Graph
              </h2>
              <p className="mt-0.5 text-xs text-slate-400">
                Multi-category counts across people, vehicles, and animals
              </p>
              <div className="mt-4 h-[280px] w-full">
                <ResponsiveContainer width="100%" height={280} minWidth={0}>
                  <LineChart
                    data={Array.isArray(analytics.object_counting_series) ? analytics.object_counting_series : []}
                    margin={{ top: 10, right: 16, left: 0, bottom: 8 }}
                  >
                    <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.1)" />
                    <XAxis dataKey="step" stroke="#94a3b8" fontSize={11} tickLine={false} />
                    <YAxis stroke="#94a3b8" fontSize={11} tickLine={false} />
                    <Tooltip contentStyle={TOOLTIP_STYLE} />
                    <Legend wrapperStyle={{ fontSize: '12px' }} />
                    <Line
                      type="monotone"
                      dataKey="people"
                      name="People"
                      stroke="#22d3ee"
                      strokeWidth={2}
                      dot={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="cars"
                      name="Cars"
                      stroke="#3b82f6"
                      strokeWidth={2}
                      dot={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="bikes"
                      name="Bikes"
                      stroke="#10b981"
                      strokeWidth={2}
                      dot={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="buses"
                      name="Buses"
                      stroke="#f59e0b"
                      strokeWidth={2}
                      dot={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="trucks"
                      name="Trucks"
                      stroke="#a855f7"
                      strokeWidth={2}
                      dot={false}
                    />
                    <Line
                      type="monotone"
                      dataKey="animals"
                      name="Animals"
                      stroke="#f43f5e"
                      strokeWidth={2}
                      dot={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            </div>
          </div>
        </>
      )}
    </div>
  );
}
