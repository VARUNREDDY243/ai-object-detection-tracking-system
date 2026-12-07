import { jsPDF } from 'jspdf';
import type {
  AnalyticsPeriod,
  AnalyticsSummary,
  DetectionSession,
  HeatmapData,
} from '../types/vision';

/**
 * Renders a real spatial density heatmap grid onto a 2D canvas context
 * inside the target rectangle using a smooth thermal gradient.
 */
export function drawHeatmapOverlay(
  ctx: CanvasRenderingContext2D,
  heatmap: HeatmapData | null | undefined,
  offsetX: number,
  offsetY: number,
  drawW: number,
  drawH: number,
  opacity = 0.55,
) {
  if (!heatmap || heatmap.max_value <= 0 || !heatmap.cells.length) return;
  const { cols, rows, cells, max_value } = heatmap;
  const cellW = drawW / cols;
  const cellH = drawH / rows;
  const radius = Math.max(cellW, cellH) * 1.35;

  ctx.save();
  ctx.globalCompositeOperation = 'screen';

  for (let r = 0; r < rows; r++) {
    for (let c = 0; c < cols; c++) {
      const val = cells[r * cols + c] || 0;
      if (val <= 0) continue;
      const intensity = Math.min(1, Math.pow(val / max_value, 0.72));
      const cx = offsetX + (c + 0.5) * cellW;
      const cy = offsetY + (r + 0.5) * cellH;

      // Thermal palette: cyan -> emerald -> amber -> crimson
      let red = 0;
      let green = 0;
      let blue = 0;
      if (intensity < 0.35) {
        const t = intensity / 0.35;
        red = 0;
        green = Math.round(140 + 115 * t);
        blue = Math.round(255 - 40 * t);
      } else if (intensity < 0.7) {
        const t = (intensity - 0.35) / 0.35;
        red = Math.round(245 * t);
        green = Math.round(255 - 65 * t);
        blue = Math.round(215 * (1 - t));
      } else {
        const t = (intensity - 0.7) / 0.3;
        red = Math.round(245 + 10 * t);
        green = Math.round(190 * (1 - t) + 35 * t);
        blue = Math.round(45 * (1 - t));
      }

      const alpha = Math.min(0.88, intensity * opacity);
      const grad = ctx.createRadialGradient(cx, cy, 0, cx, cy, radius);
      grad.addColorStop(0, `rgba(${red}, ${green}, ${blue}, ${alpha.toFixed(3)})`);
      grad.addColorStop(0.55, `rgba(${red}, ${green}, ${blue}, ${(alpha * 0.45).toFixed(3)})`);
      grad.addColorStop(1, `rgba(${red}, ${green}, ${blue}, 0)`);

      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(cx, cy, radius, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  ctx.restore();
}

function escapeCsvCell(val: unknown): string {
  const s = String(val ?? '');
  if (s.includes(',') || s.includes('"') || s.includes('\n')) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}

/**
 * Generates and downloads a real CSV analytics & session report.
 */
export function exportAnalyticsCsv(
  analytics: AnalyticsSummary,
  sessions: DetectionSession[],
  period: AnalyticsPeriod,
) {
  const lines: string[] = [];
  const generatedAt = new Date().toISOString();

  lines.push('AI OBJECT DETECTION & REAL-TIME TRACKING SYSTEM - ANALYTICS REPORT');
  lines.push(`Generated At,${escapeCsvCell(generatedAt)}`);
  lines.push(`Report Period,${escapeCsvCell(period.toUpperCase())}`);
  lines.push('');

  const num = (v: unknown) => (typeof v === 'number' && Number.isFinite(v) ? v : 0);

  lines.push('SUMMARY METRICS');
  lines.push('Metric,Value');
  lines.push(`Total Sessions,${num(analytics.total_sessions)}`);
  lines.push(`Total Detected Objects,${num(analytics.total_detected_objects)}`);
  lines.push(`Total People Detections,${num(analytics.total_people)}`);
  lines.push(`Unique People Tracked,${num(analytics.total_people_unique)}`);
  lines.push(`Total Vehicle Detections,${num(analytics.total_vehicles)}`);
  lines.push(`Unique Vehicles Tracked,${num(analytics.total_vehicles_unique)}`);
  lines.push(`Cars,${num(analytics.vehicle_breakdown?.car)}`);
  lines.push(`Bikes,${num(analytics.vehicle_breakdown?.bike)}`);
  lines.push(`Buses,${num(analytics.vehicle_breakdown?.bus)}`);
  lines.push(`Trucks,${num(analytics.vehicle_breakdown?.truck)}`);
  lines.push(`Animals,${num(analytics.total_animals)}`);
  lines.push(`Total Entries (Line Crossing),${num(analytics.total_entries)}`);
  lines.push(`Total Exits (Line Crossing),${num(analytics.total_exits)}`);
  lines.push(`Total Alerts Triggered,${num(analytics.total_alerts)}`);
  lines.push(`Unique Tracking IDs,${num(analytics.active_tracking_ids)}`);
  lines.push(`Average Confidence (%),${(num(analytics.average_confidence) * 100).toFixed(2)}`);
  lines.push(`Processed Frames,${num(analytics.processed_frames)}`);
  lines.push('');

  if (analytics.period_summary && analytics.period_summary.length > 0) {
    lines.push(`${period === 'weekly' ? 'WEEKLY' : 'DAILY'} SUMMARY BREAKDOWN`);
    lines.push(
      'Period,Sessions,Total Detections,People,Vehicles,Cars,Bikes,Buses,Trucks,Animals,Entries,Exits,Avg Confidence (%)',
    );
    for (const row of analytics.period_summary) {
      lines.push(
        [
          row.period_label,
          row.sessions,
          row.total_detections,
          row.people,
          row.vehicles,
          row.cars,
          row.bikes,
          row.buses,
          row.trucks,
          row.animals,
          row.entries,
          row.exits,
          (row.avg_confidence * 100).toFixed(2),
        ]
          .map(escapeCsvCell)
          .join(','),
      );
    }
    lines.push('');
  }

  lines.push('STORED DETECTION SESSIONS');
  lines.push(
    'Session ID,Timestamp,Source Type,Source Name,Model,Tracker,Frames,Total Detections,Unique Tracks,People (Unique),Vehicles (Unique),Entries,Exits,Avg Confidence (%),Max Speed (km/h)',
  );
  for (const s of sessions) {
    lines.push(
      [
        s.id,
        s.created_at,
        s.source_type,
        s.source_name,
        s.model_name,
        s.tracker_name,
        s.total_frames,
        s.total_detections,
        s.unique_tracks,
        s.people_total_unique ?? s.category_counts?.person ?? 0,
        s.vehicle_total_unique ??
          (s.category_counts?.car ?? 0) +
            (s.category_counts?.bike ?? 0) +
            (s.category_counts?.bus ?? 0) +
            (s.category_counts?.truck ?? 0),
        s.entry_count ?? 0,
        s.exit_count ?? 0,
        (s.average_confidence * 100).toFixed(2),
        s.max_speed_kmh ? s.max_speed_kmh.toFixed(1) : '0.0',
      ]
        .map(escapeCsvCell)
        .join(','),
    );
  }

  const blob = new Blob([lines.join('\r\n')], { type: 'text/csv;charset=utf-8;' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = `visionlab_${period}_report_${new Date().toISOString().slice(0, 10)}.csv`;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

/**
 * Generates and downloads a structured multi-section PDF analytics report
 * computed strictly from real detection sessions and backend analytics.
 */
export function exportAnalyticsPdf(
  analytics: AnalyticsSummary,
  sessions: DetectionSession[],
  period: AnalyticsPeriod,
) {
  const doc = new jsPDF({ orientation: 'portrait', unit: 'mm', format: 'a4' });
  const pageWidth = doc.internal.pageSize.getWidth();
  const pageHeight = doc.internal.pageSize.getHeight();
  let y = 16;

  const ensureSpace = (needed: number) => {
    if (y + needed > pageHeight - 16) {
      doc.addPage();
      y = 18;
    }
  };

  // Header Banner
  doc.setFillColor(6, 15, 34);
  doc.rect(0, 0, pageWidth, 34, 'F');
  doc.setTextColor(34, 211, 238);
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(15);
  doc.text('AI OBJECT DETECTION & REAL-TIME TRACKING SYSTEM', 14, 14);

  doc.setTextColor(226, 232, 240);
  doc.setFont('helvetica', 'normal');
  doc.setFontSize(10);
  const periodTitle =
    period === 'daily'
      ? 'Daily Detection Summary Report'
      : period === 'weekly'
        ? 'Weekly Detection Summary Report'
        : 'Comprehensive Detection & Tracking Analytics Report';
  doc.text(periodTitle, 14, 22);
  doc.setFontSize(8.5);
  doc.setTextColor(148, 163, 184);
  doc.text(`Generated: ${new Date().toLocaleString()}   |   Stored Sessions: ${analytics.total_sessions}`, 14, 28);

  y = 43;

  // Section 1: Executive KPIs
  doc.setTextColor(15, 23, 42);
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(12);
  doc.text('1. Detection & Tracking KPI Summary', 14, y);
  y += 6;

  const num = (v: unknown) => (typeof v === 'number' && Number.isFinite(v) ? v : 0);

  const kpiRows: Array<[string, string, string, string]> = [
    [
      'Total Detections',
      num(analytics.total_detected_objects).toLocaleString(),
      'Processed Frames',
      num(analytics.processed_frames).toLocaleString(),
    ],
    [
      'People (Detections / Unique)',
      `${num(analytics.total_people).toLocaleString()} / ${num(analytics.total_people_unique).toLocaleString()}`,
      'Vehicles (Detections / Unique)',
      `${num(analytics.total_vehicles).toLocaleString()} / ${num(analytics.total_vehicles_unique).toLocaleString()}`,
    ],
    [
      'Entry / Exit Line Crossings',
      `${num(analytics.total_entries)} IN / ${num(analytics.total_exits)} OUT`,
      'Unique Tracking IDs',
      num(analytics.active_tracking_ids).toLocaleString(),
    ],
    [
      'Average Confidence',
      `${(num(analytics.average_confidence) * 100).toFixed(1)}%`,
      'Smart Alerts Logged',
      String(num(analytics.total_alerts)),
    ],
  ];

  doc.setFontSize(9);
  for (const [k1, v1, k2, v2] of kpiRows) {
    ensureSpace(10);
    doc.setFillColor(241, 245, 249);
    doc.rect(14, y, pageWidth - 28, 8, 'F');
    doc.setFont('helvetica', 'normal');
    doc.setTextColor(71, 85, 105);
    doc.text(k1, 16, y + 5.3);
    doc.setFont('helvetica', 'bold');
    doc.setTextColor(15, 23, 42);
    doc.text(v1, 66, y + 5.3);

    doc.setFont('helvetica', 'normal');
    doc.setTextColor(71, 85, 105);
    doc.text(k2, 108, y + 5.3);
    doc.setFont('helvetica', 'bold');
    doc.setTextColor(15, 23, 42);
    doc.text(v2, 162, y + 5.3);
    y += 9.5;
  }

  y += 4;

  // Section 2: Vehicle & Category Statistics
  ensureSpace(34);
  doc.setFont('helvetica', 'bold');
  doc.setFontSize(12);
  doc.setTextColor(15, 23, 42);
  doc.text('2. Category & Vehicle Breakdown', 14, y);
  y += 6;

  doc.setFontSize(9);
  doc.setFont('helvetica', 'normal');
  const vb = analytics.vehicle_breakdown;
  doc.setTextColor(51, 65, 85);
  doc.text(
    `Vehicles Breakdown — Cars: ${vb?.car ?? 0}  |  Bikes: ${vb?.bike ?? 0}  |  Buses: ${vb?.bus ?? 0}  |  Trucks: ${vb?.truck ?? 0}`,
    14,
    y,
  );
  y += 6;

  if (analytics.category_distribution.length > 0) {
    doc.setFillColor(15, 23, 42);
    doc.rect(14, y, pageWidth - 28, 7, 'F');
    doc.setTextColor(255, 255, 255);
    doc.setFont('helvetica', 'bold');
    doc.text('Category', 17, y + 4.8);
    doc.text('Total Detections', 90, y + 4.8);
    doc.text('Share (%)', 148, y + 4.8);
    y += 8;

    const grandTotal = Math.max(1, analytics.total_detected_objects);
    doc.setFont('helvetica', 'normal');
    for (const item of analytics.category_distribution) {
      ensureSpace(8);
      doc.setTextColor(30, 41, 59);
      doc.text(item.label, 17, y + 4.5);
      doc.text(item.count.toLocaleString(), 90, y + 4.5);
      doc.text(`${((item.count / grandTotal) * 100).toFixed(1)}%`, 148, y + 4.5);
      doc.setDrawColor(226, 232, 240);
      doc.line(14, y + 6.5, pageWidth - 14, y + 6.5);
      y += 7;
    }
  }

  y += 5;

  // Section 3: Daily / Weekly Summary Table
  if (analytics.period_summary && analytics.period_summary.length > 0) {
    ensureSpace(26);
    doc.setFont('helvetica', 'bold');
    doc.setFontSize(12);
    doc.setTextColor(15, 23, 42);
    doc.text(
      `3. ${period === 'weekly' ? 'Weekly' : 'Daily'} Detection Summary`,
      14,
      y,
    );
    y += 6;

    doc.setFillColor(15, 23, 42);
    doc.rect(14, y, pageWidth - 28, 7, 'F');
    doc.setTextColor(255, 255, 255);
    doc.setFontSize(8.5);
    doc.text('Period', 16, y + 4.8);
    doc.text('Sessions', 52, y + 4.8);
    doc.text('Detections', 74, y + 4.8);
    doc.text('People', 100, y + 4.8);
    doc.text('Vehicles', 122, y + 4.8);
    doc.text('IN / OUT', 148, y + 4.8);
    doc.text('Conf', 176, y + 4.8);
    y += 8;

    doc.setFont('helvetica', 'normal');
    for (const row of analytics.period_summary) {
      ensureSpace(8);
      doc.setTextColor(30, 41, 59);
      doc.text(row.period_label.slice(0, 18), 16, y + 4.5);
      doc.text(String(row.sessions), 52, y + 4.5);
      doc.text(row.total_detections.toLocaleString(), 74, y + 4.5);
      doc.text(String(row.people), 100, y + 4.5);
      doc.text(String(row.vehicles), 122, y + 4.5);
      doc.text(`${row.entries} / ${row.exits}`, 148, y + 4.5);
      doc.text(`${(row.avg_confidence * 100).toFixed(0)}%`, 176, y + 4.5);
      doc.setDrawColor(226, 232, 240);
      doc.line(14, y + 6.5, pageWidth - 14, y + 6.5);
      y += 7;
    }
    y += 5;
  }

  // Section 4: Recent Sessions Log
  if (sessions.length > 0) {
    ensureSpace(24);
    doc.setFont('helvetica', 'bold');
    doc.setFontSize(12);
    doc.setTextColor(15, 23, 42);
    doc.text('4. Recorded Detection Sessions', 14, y);
    y += 6;

    doc.setFillColor(15, 23, 42);
    doc.rect(14, y, pageWidth - 28, 7, 'F');
    doc.setTextColor(255, 255, 255);
    doc.setFontSize(8);
    doc.text('Source', 16, y + 4.8);
    doc.text('Date', 68, y + 4.8);
    doc.text('Model / Tracker', 102, y + 4.8);
    doc.text('Dets / Tracks', 144, y + 4.8);
    doc.text('IN / OUT', 174, y + 4.8);
    y += 8;

    doc.setFont('helvetica', 'normal');
    for (const s of sessions.slice(0, 20)) {
      ensureSpace(8);
      doc.setTextColor(30, 41, 59);
      doc.text(s.source_name.slice(0, 28), 16, y + 4.5);
      doc.text(new Date(s.created_at).toLocaleDateString(), 68, y + 4.5);
      doc.text(`${s.model_name.slice(0, 16)} (${s.tracker_name})`, 102, y + 4.5);
      doc.text(`${s.total_detections} / ${s.unique_tracks}`, 144, y + 4.5);
      doc.text(`${s.entry_count ?? 0} / ${s.exit_count ?? 0}`, 174, y + 4.5);
      doc.setDrawColor(226, 232, 240);
      doc.line(14, y + 6.5, pageWidth - 14, y + 6.5);
      y += 7;
    }
  }

  doc.save(`visionlab_${period}_report_${new Date().toISOString().slice(0, 10)}.pdf`);
}
