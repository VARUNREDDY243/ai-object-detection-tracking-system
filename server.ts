import fs from 'fs';
import path from 'path';
import express from 'express';
import { createServer as createViteServer } from 'vite';

const PORT = Number(process.env.PORT || 3000);
const STORAGE_DIR = path.resolve(process.cwd(), 'storage');
const SESSIONS_FILE = path.join(STORAGE_DIR, 'sessions.json');

interface VehicleBreakdown {
  car: number;
  bike: number;
  bus: number;
  truck: number;
}

interface HeatmapData {
  cols: number;
  rows: number;
  cells: number[];
  max_value: number;
}

interface StoredSession {
  id: string;
  source_type: 'webcam' | 'video';
  source_name: string;
  created_at: string;
  model_name: string;
  tracker_name: string;
  confidence_threshold: number;
  total_frames: number;
  total_detections: number;
  unique_tracks: number;
  average_confidence: number;
  category_counts: Record<string, number>;
  people_total_unique?: number;
  vehicle_total_unique?: number;
  vehicle_breakdown_unique?: VehicleBreakdown;
  entry_count?: number;
  exit_count?: number;
  avg_speed_kmh?: number;
  max_speed_kmh?: number;
  speed_calibrated?: boolean;
  alerts?: unknown[];
  heatmap?: HeatmapData | null;
  tracks: unknown[];
  timeline: Array<{
    frame: number;
    time_sec: number;
    total: number;
    people: number;
    vehicles: number;
    cars?: number;
    bikes?: number;
    buses?: number;
    trucks?: number;
    animals: number;
    other: number;
  }>;
  download_url?: string | null;
}

const CATEGORY_DISPLAY: Record<string, string> = {
  person: 'People',
  car: 'Cars',
  bike: 'Bikes',
  bus: 'Buses',
  truck: 'Trucks',
  animal: 'Animals',
  other: 'Other',
};

function ensureStorage() {
  if (!fs.existsSync(STORAGE_DIR)) {
    fs.mkdirSync(STORAGE_DIR, { recursive: true });
  }
  if (!fs.existsSync(SESSIONS_FILE)) {
    fs.writeFileSync(SESSIONS_FILE, '[]', 'utf8');
  }
}

function readSessions(): StoredSession[] {
  ensureStorage();
  try {
    const raw = fs.readFileSync(SESSIONS_FILE, 'utf8');
    const parsed = JSON.parse(raw);
    return Array.isArray(parsed) ? parsed : [];
  } catch {
    return [];
  }
}

function writeSessions(sessions: StoredSession[]) {
  ensureStorage();
  fs.writeFileSync(SESSIONS_FILE, JSON.stringify(sessions, null, 2), 'utf8');
}

function getIsoWeekKey(date: Date): { key: string; label: string } {
  const d = new Date(Date.UTC(date.getUTCFullYear(), date.getUTCMonth(), date.getUTCDate()));
  const dayNum = d.getUTCDay() || 7;
  d.setUTCDate(d.getUTCDate() + 4 - dayNum);
  const yearStart = new Date(Date.UTC(d.getUTCFullYear(), 0, 1));
  const weekNo = Math.ceil(((d.getTime() - yearStart.getTime()) / 86400000 + 1) / 7);
  const key = `${d.getUTCFullYear()}-W${String(weekNo).padStart(2, '0')}`;
  return { key, label: `W${String(weekNo).padStart(2, '0')} ${d.getUTCFullYear()}` };
}

function filterByPeriod(
  sessions: StoredSession[],
  period: 'all' | 'daily' | 'weekly',
): StoredSession[] {
  if (period === 'all') return sessions;
  const days = period === 'daily' ? 30 : 84;
  const cutoff = Date.now() - days * 86400000;
  return sessions.filter((s) => {
    const t = Date.parse(s.created_at || '');
    return Number.isNaN(t) || t >= cutoff;
  });
}

function computeAnalytics(sessionId?: string, period: 'all' | 'daily' | 'weekly' = 'all') {
  const all = readSessions();
  const records = sessionId ? all.filter((s) => s.id === sessionId) : filterByPeriod(all, period);

  let totalDetected = 0;
  let totalFrames = 0;
  let totalTracks = 0;
  let weightedConfSum = 0;
  let totalPeopleUnique = 0;
  let totalVehiclesUnique = 0;
  let totalEntries = 0;
  let totalExits = 0;
  let totalAlerts = 0;
  let speedSum = 0;
  let speedCount = 0;
  let maxSpeedKmh = 0;

  const categoryTotals: Record<string, number> = {};
  const vehicleBreakdown: VehicleBreakdown = { car: 0, bike: 0, bus: 0, truck: 0 };

  let aggCols = 24;
  let aggRows = 16;
  let aggCells: number[] | null = null;

  const bucketMap = new Map<
    string,
    {
      period_label: string;
      date_key: string;
      sessions: number;
      total_detections: number;
      people: number;
      vehicles: number;
      cars: number;
      bikes: number;
      buses: number;
      trucks: number;
      animals: number;
      entries: number;
      exits: number;
      confWeighted: number;
      confWeight: number;
    }
  >();

  for (const rec of records) {
    const dets = Number(rec.total_detections) || 0;
    const avgConfRec = Number(rec.average_confidence) || 0;
    totalDetected += dets;
    totalFrames += Number(rec.total_frames) || 0;
    totalTracks += Number(rec.unique_tracks) || 0;
    weightedConfSum += avgConfRec * Math.max(dets, 1);

    const cats = rec.category_counts || {};
    for (const [cat, cnt] of Object.entries(cats)) {
      categoryTotals[cat] = (categoryTotals[cat] || 0) + (Number(cnt) || 0);
    }

    const vBreak = rec.vehicle_breakdown_unique;
    if (vBreak) {
      vehicleBreakdown.car += Number(vBreak.car) || 0;
      vehicleBreakdown.bike += Number(vBreak.bike) || 0;
      vehicleBreakdown.bus += Number(vBreak.bus) || 0;
      vehicleBreakdown.truck += Number(vBreak.truck) || 0;
    } else {
      vehicleBreakdown.car += Number(cats.car) || 0;
      vehicleBreakdown.bike += Number(cats.bike) || 0;
      vehicleBreakdown.bus += Number(cats.bus) || 0;
      vehicleBreakdown.truck += Number(cats.truck) || 0;
    }

    totalPeopleUnique +=
      typeof rec.people_total_unique === 'number'
        ? rec.people_total_unique
        : Number(cats.person) || 0;
    totalVehiclesUnique +=
      typeof rec.vehicle_total_unique === 'number'
        ? rec.vehicle_total_unique
        : (Number(cats.car) || 0) +
          (Number(cats.bike) || 0) +
          (Number(cats.bus) || 0) +
          (Number(cats.truck) || 0);

    const recEntries = Number(rec.entry_count) || 0;
    const recExits = Number(rec.exit_count) || 0;
    totalEntries += recEntries;
    totalExits += recExits;
    totalAlerts += Array.isArray(rec.alerts) ? rec.alerts.length : 0;

    if (typeof rec.avg_speed_kmh === 'number' && rec.avg_speed_kmh > 0) {
      speedSum += rec.avg_speed_kmh;
      speedCount += 1;
    }
    if (typeof rec.max_speed_kmh === 'number' && rec.max_speed_kmh > maxSpeedKmh) {
      maxSpeedKmh = rec.max_speed_kmh;
    }

    if (rec.heatmap && Array.isArray(rec.heatmap.cells) && rec.heatmap.cells.length > 0) {
      const cols = Number(rec.heatmap.cols) || 24;
      const rows = Number(rec.heatmap.rows) || 16;
      if (!aggCells) {
        aggCols = cols;
        aggRows = rows;
        aggCells = new Array(cols * rows).fill(0);
      }
      if (aggCells.length === rec.heatmap.cells.length) {
        for (let i = 0; i < aggCells.length; i += 1) {
          aggCells[i] += Number(rec.heatmap.cells[i]) || 0;
        }
      }
    }

    const dt = new Date(rec.created_at || Date.now());
    const validDt = Number.isNaN(dt.getTime()) ? new Date() : dt;
    let dateKey: string;
    let periodLabel: string;
    if (period === 'weekly') {
      const wk = getIsoWeekKey(validDt);
      dateKey = wk.key;
      periodLabel = wk.label;
    } else {
      dateKey = validDt.toISOString().slice(0, 10);
      periodLabel = validDt.toLocaleDateString('en-US', { month: 'short', day: 'numeric' });
    }

    const existing = bucketMap.get(dateKey) || {
      period_label: periodLabel,
      date_key: dateKey,
      sessions: 0,
      total_detections: 0,
      people: 0,
      vehicles: 0,
      cars: 0,
      bikes: 0,
      buses: 0,
      trucks: 0,
      animals: 0,
      entries: 0,
      exits: 0,
      confWeighted: 0,
      confWeight: 0,
    };

    const cars = Number(cats.car) || 0;
    const bikes = Number(cats.bike) || 0;
    const buses = Number(cats.bus) || 0;
    const trucks = Number(cats.truck) || 0;
    existing.sessions += 1;
    existing.total_detections += dets;
    existing.people += Number(cats.person) || 0;
    existing.cars += cars;
    existing.bikes += bikes;
    existing.buses += buses;
    existing.trucks += trucks;
    existing.vehicles += cars + bikes + buses + trucks;
    existing.animals += Number(cats.animal) || 0;
    existing.entries += recEntries;
    existing.exits += recExits;
    const w = Math.max(dets, 1);
    existing.confWeighted += avgConfRec * w;
    existing.confWeight += w;
    bucketMap.set(dateKey, existing);
  }

  const avgConf =
    totalDetected > 0
      ? weightedConfSum / totalDetected
      : records.length > 0
        ? records.reduce((acc, r) => acc + (Number(r.average_confidence) || 0), 0) /
          records.length
        : 0;

  const totalPeople = categoryTotals.person || 0;
  const totalVehicles =
    (categoryTotals.car || 0) +
    (categoryTotals.bike || 0) +
    (categoryTotals.bus || 0) +
    (categoryTotals.truck || 0);
  const totalAnimals = categoryTotals.animal || 0;

  const categoryDistribution = Object.entries(categoryTotals)
    .filter(([, count]) => count > 0)
    .sort((a, b) => b[1] - a[1])
    .map(([category, count]) => ({
      category,
      label: CATEGORY_DISPLAY[category] || category,
      count,
    }));

  const detectionTimeline: Array<{
    label: string;
    timestamp: string;
    total: number;
    people: number;
    vehicles: number;
    animals: number;
    avg_confidence: number;
  }> = [];

  const objectCountingSeries: Array<{
    step: string;
    people: number;
    cars: number;
    bikes: number;
    buses: number;
    trucks: number;
    animals: number;
  }> = [];

  if (records.length === 1 && Array.isArray(records[0].timeline) && records[0].timeline.length > 0) {
    const rec = records[0];
    rec.timeline.forEach((pt, idx) => {
      const label = `F${pt.frame ?? idx + 1}`;
      detectionTimeline.push({
        label,
        timestamp: rec.created_at,
        total: Number(pt.total) || 0,
        people: Number(pt.people) || 0,
        vehicles: Number(pt.vehicles) || 0,
        animals: Number(pt.animals) || 0,
        avg_confidence: Number(rec.average_confidence) || 0,
      });
      objectCountingSeries.push({
        step: label,
        people: Number(pt.people) || 0,
        cars: pt.cars !== undefined ? Number(pt.cars) || 0 : Number(pt.vehicles) || 0,
        bikes: Number(pt.bikes) || 0,
        buses: Number(pt.buses) || 0,
        trucks: Number(pt.trucks) || 0,
        animals: Number(pt.animals) || 0,
      });
    });
  } else {
    [...records].reverse().forEach((rec, idx) => {
      const label = `S${idx + 1}`;
      const cats = rec.category_counts || {};
      const veh =
        (cats.car || 0) + (cats.bike || 0) + (cats.bus || 0) + (cats.truck || 0);
      detectionTimeline.push({
        label,
        timestamp: rec.created_at,
        total: Number(rec.total_detections) || 0,
        people: cats.person || 0,
        vehicles: veh,
        animals: cats.animal || 0,
        avg_confidence: Number(rec.average_confidence) || 0,
      });
      objectCountingSeries.push({
        step: label,
        people: cats.person || 0,
        cars: cats.car || 0,
        bikes: cats.bike || 0,
        buses: cats.bus || 0,
        trucks: cats.truck || 0,
        animals: cats.animal || 0,
      });
    });
  }

  const periodSummary = Array.from(bucketMap.values())
    .sort((a, b) => a.date_key.localeCompare(b.date_key))
    .map((b) => ({
      period_label: b.period_label,
      date_key: b.date_key,
      sessions: b.sessions,
      total_detections: b.total_detections,
      people: b.people,
      vehicles: b.vehicles,
      cars: b.cars,
      bikes: b.bikes,
      buses: b.buses,
      trucks: b.trucks,
      animals: b.animals,
      entries: b.entries,
      exits: b.exits,
      avg_confidence: b.confWeight > 0 ? Number((b.confWeighted / b.confWeight).toFixed(4)) : 0,
    }));

  const aggregatedHeatmap: HeatmapData | null = aggCells
    ? {
        cols: aggCols,
        rows: aggRows,
        cells: aggCells,
        max_value: Math.max(...aggCells, 0),
      }
    : null;

  return {
    period,
    total_sessions: records.length,
    total_detected_objects: totalDetected,
    total_people: totalPeople,
    total_people_unique: totalPeopleUnique,
    total_vehicles: totalVehicles,
    total_vehicles_unique: totalVehiclesUnique,
    vehicle_breakdown: vehicleBreakdown,
    total_animals: totalAnimals,
    total_entries: totalEntries,
    total_exits: totalExits,
    total_alerts: totalAlerts,
    avg_speed_kmh: speedCount > 0 ? Number((speedSum / speedCount).toFixed(1)) : 0,
    max_speed_kmh: Number(maxSpeedKmh.toFixed(1)),
    active_tracking_ids: totalTracks,
    average_confidence: Number(avgConf.toFixed(4)),
    processed_frames: totalFrames,
    category_distribution: categoryDistribution,
    detection_timeline: detectionTimeline,
    object_counting_series: objectCountingSeries,
    period_summary: periodSummary,
    aggregated_heatmap: aggregatedHeatmap,
  };
}

function generateCsvReport(sessionId?: string, period: 'all' | 'daily' | 'weekly' = 'all'): string {
  const analytics = computeAnalytics(sessionId, period);
  const all = readSessions();
  const records = sessionId ? all.filter((s) => s.id === sessionId) : filterByPeriod(all, period);

  const esc = (v: unknown) => {
    const s = String(v ?? '');
    return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
  };

  const lines: string[] = [];
  lines.push('AI OBJECT DETECTION & REAL-TIME TRACKING REPORT');
  lines.push(`Generated At,${esc(new Date().toISOString())}`);
  lines.push(`Period,${esc(period.toUpperCase())}`);
  lines.push('');
  lines.push('SUMMARY METRICS');
  lines.push('Metric,Value');
  lines.push(`Total Sessions,${analytics.total_sessions}`);
  lines.push(`Processed Frames,${analytics.processed_frames}`);
  lines.push(`Total Detections,${analytics.total_detected_objects}`);
  lines.push(`Unique Tracking IDs,${analytics.active_tracking_ids}`);
  lines.push(`People Detections,${analytics.total_people}`);
  lines.push(`Unique People Counted,${analytics.total_people_unique}`);
  lines.push(`Vehicle Detections,${analytics.total_vehicles}`);
  lines.push(`Unique Vehicles Counted,${analytics.total_vehicles_unique}`);
  lines.push(`Cars,${analytics.vehicle_breakdown.car}`);
  lines.push(`Bikes,${analytics.vehicle_breakdown.bike}`);
  lines.push(`Buses,${analytics.vehicle_breakdown.bus}`);
  lines.push(`Trucks,${analytics.vehicle_breakdown.truck}`);
  lines.push(`Virtual Line Entries,${analytics.total_entries}`);
  lines.push(`Virtual Line Exits,${analytics.total_exits}`);
  lines.push(`Smart Alerts Triggered,${analytics.total_alerts}`);
  lines.push(`Average Confidence (%),${(analytics.average_confidence * 100).toFixed(2)}`);
  lines.push('');
  lines.push(`${period.toUpperCase()} PERIOD SUMMARY`);
  lines.push('Date/Week,Sessions,Detections,People,Vehicles,Cars,Bikes,Buses,Trucks,Entries,Exits,Avg Confidence (%)');
  for (const row of analytics.period_summary) {
    lines.push(
      [
        row.date_key,
        row.sessions,
        row.total_detections,
        row.people,
        row.vehicles,
        row.cars,
        row.bikes,
        row.buses,
        row.trucks,
        row.entries,
        row.exits,
        (row.avg_confidence * 100).toFixed(2),
      ]
        .map(esc)
        .join(','),
    );
  }
  lines.push('');
  lines.push('SESSION LOG');
  lines.push('Session ID,Timestamp,Source Type,Source Name,Model,Tracker,Frames,Detections,Unique Tracks,Entries,Exits,Avg Confidence (%)');
  for (const rec of records) {
    lines.push(
      [
        rec.id,
        rec.created_at,
        rec.source_type,
        rec.source_name,
        rec.model_name,
        rec.tracker_name,
        rec.total_frames,
        rec.total_detections,
        rec.unique_tracks,
        rec.entry_count ?? 0,
        rec.exit_count ?? 0,
        ((Number(rec.average_confidence) || 0) * 100).toFixed(2),
      ]
        .map(esc)
        .join(','),
    );
  }
  return lines.join('\n');
}

async function startServer() {
  const app = express();
  app.use(express.json({ limit: '25mb' }));

  let runtimeSettings = {
    confidence_threshold: 0.35,
    yolo_model: 'yolo11n.pt',
    tracker_algorithm: 'botsort',
    detection_fps: 12,
  };

  // Built-in Same-Origin Vision Lab API (zero CORS/Mixed-Content issues in preview)
  app.get('/api/health', (_req, res) => {
    const trackerLabel =
      runtimeSettings.tracker_algorithm === 'botsort' ? 'BoT-SORT' : 'ByteTrack';
    res.json({
      status: 'ok',
      engine: 'builtin',
      model_loaded: `COCO-SSD Neural + ${trackerLabel}`,
      tracker_active: runtimeSettings.tracker_algorithm,
      device: 'Browser TFJS / WebGL',
      opencv_version: 'Browser Canvas',
      ultralytics_version: 'YOLO11n FastAPI Ready',
    });
  });

  app.post(['/detect', '/api/detect'], (_req, res) => {
    res.status(503).json({
      detail:
        'Python FastAPI YOLO11n inference server runs on port 8000 (uvicorn main:app --port 8000). Use the Built-in Neural Engine in the browser or point Backend URL to your running FastAPI server.',
    });
  });

  app.get('/api/settings', (_req, res) => {
    res.json(runtimeSettings);
  });

  app.put('/api/settings', (req, res) => {
    const body = req.body || {};
    runtimeSettings = {
      confidence_threshold:
        typeof body.confidence_threshold === 'number'
          ? body.confidence_threshold
          : runtimeSettings.confidence_threshold,
      yolo_model:
        typeof body.yolo_model === 'string' ? body.yolo_model : runtimeSettings.yolo_model,
      tracker_algorithm:
        body.tracker_algorithm === 'botsort' || body.tracker_algorithm === 'bytetrack'
          ? body.tracker_algorithm
          : runtimeSettings.tracker_algorithm,
      detection_fps:
        typeof body.detection_fps === 'number'
          ? body.detection_fps
          : runtimeSettings.detection_fps,
    };
    res.json(runtimeSettings);
  });

  app.get('/api/sessions', (_req, res) => {
    const sessions = readSessions().sort(
      (a, b) => new Date(b.created_at).getTime() - new Date(a.created_at).getTime(),
    );
    res.json(sessions);
  });

  app.post('/api/sessions', (req, res) => {
    const payload = req.body as Partial<StoredSession>;
    if (!payload || !payload.id || !payload.source_name) {
      res.status(400).json({ detail: 'Invalid session payload.' });
      return;
    }
    const sessions = readSessions().filter((s) => s.id !== payload.id);
    const record: StoredSession = {
      id: String(payload.id),
      source_type: payload.source_type === 'video' ? 'video' : 'webcam',
      source_name: String(payload.source_name),
      created_at: payload.created_at || new Date().toISOString(),
      model_name: String(payload.model_name || runtimeSettings.yolo_model),
      tracker_name: String(payload.tracker_name || runtimeSettings.tracker_algorithm),
      confidence_threshold: Number(payload.confidence_threshold ?? 0.35),
      total_frames: Number(payload.total_frames ?? 0),
      total_detections: Number(payload.total_detections ?? 0),
      unique_tracks: Number(payload.unique_tracks ?? 0),
      average_confidence: Number(payload.average_confidence ?? 0),
      category_counts: payload.category_counts || {},
      people_total_unique:
        typeof payload.people_total_unique === 'number' ? payload.people_total_unique : undefined,
      vehicle_total_unique:
        typeof payload.vehicle_total_unique === 'number' ? payload.vehicle_total_unique : undefined,
      vehicle_breakdown_unique: payload.vehicle_breakdown_unique,
      entry_count: typeof payload.entry_count === 'number' ? payload.entry_count : 0,
      exit_count: typeof payload.exit_count === 'number' ? payload.exit_count : 0,
      avg_speed_kmh: typeof payload.avg_speed_kmh === 'number' ? payload.avg_speed_kmh : 0,
      max_speed_kmh: typeof payload.max_speed_kmh === 'number' ? payload.max_speed_kmh : 0,
      speed_calibrated: Boolean(payload.speed_calibrated),
      alerts: Array.isArray(payload.alerts) ? payload.alerts : [],
      heatmap: payload.heatmap ?? null,
      tracks: Array.isArray(payload.tracks) ? payload.tracks : [],
      timeline: Array.isArray(payload.timeline) ? payload.timeline : [],
      download_url: payload.download_url ?? null,
    };
    sessions.unshift(record);
    writeSessions(sessions);
    res.status(201).json(record);
  });

  app.get('/api/sessions/:id', (req, res) => {
    const found = readSessions().find((s) => s.id === req.params.id);
    if (!found) {
      res.status(404).json({ detail: 'Session not found.' });
      return;
    }
    res.json(found);
  });

  app.delete('/api/sessions/:id', (req, res) => {
    const sessions = readSessions();
    const next = sessions.filter((s) => s.id !== req.params.id);
    if (next.length === sessions.length) {
      res.status(404).json({ detail: 'Session not found.' });
      return;
    }
    writeSessions(next);
    res.json({ deleted: true, session_id: req.params.id });
  });

  app.delete('/api/sessions', (_req, res) => {
    writeSessions([]);
    res.json({ cleared: true });
  });

  app.get('/api/analytics', (req, res) => {
    const sessionId =
      typeof req.query.session_id === 'string' && req.query.session_id.trim()
        ? req.query.session_id.trim()
        : undefined;
    const rawPeriod = typeof req.query.period === 'string' ? req.query.period.trim().toLowerCase() : 'all';
    const period: 'all' | 'daily' | 'weekly' =
      rawPeriod === 'daily' || rawPeriod === 'weekly' ? rawPeriod : 'all';
    res.json(computeAnalytics(sessionId, period));
  });

  app.get('/api/reports/csv', (req, res) => {
    const sessionId =
      typeof req.query.session_id === 'string' && req.query.session_id.trim()
        ? req.query.session_id.trim()
        : undefined;
    const rawPeriod = typeof req.query.period === 'string' ? req.query.period.trim().toLowerCase() : 'all';
    const period: 'all' | 'daily' | 'weekly' =
      rawPeriod === 'daily' || rawPeriod === 'weekly' ? rawPeriod : 'all';
    const csv = generateCsvReport(sessionId, period);
    const filename = `visionlab-report-${period}-${new Date().toISOString().slice(0, 10)}.csv`;
    res.setHeader('Content-Type', 'text/csv; charset=utf-8');
    res.setHeader('Content-Disposition', `attachment; filename="${filename}"`);
    res.send(csv);
  });

  if (process.env.NODE_ENV !== 'production') {
    const vite = await createViteServer({
      server: { middlewareMode: true },
      appType: 'spa',
    });
    app.use(vite.middlewares);
  } else {
    const distDir = path.resolve(process.cwd(), 'dist');
    app.use(express.static(distDir));
    app.get('*', (_req, res) => {
      res.sendFile(path.join(distDir, 'index.html'));
    });
  }

  app.listen(PORT, '0.0.0.0', () => {
    console.log(`VisionLab 3D server running on http://0.0.0.0:${PORT}`);
  });
}

startServer().catch((err) => {
  console.error('Failed to start VisionLab server:', err);
  process.exit(1);
});
