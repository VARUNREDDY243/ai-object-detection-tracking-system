import * as tf from '@tensorflow/tfjs';
import * as cocoSsd from '@tensorflow-models/coco-ssd';
import type {
  AlertSettingsConfig,
  BoundingBox,
  CountingLineConfig,
  DetectionAlert,
  DetectionItem,
  DetectionSession,
  FrameDetectionResponse,
  HeatmapData,
  LineCrossingEvent,
  ObjectCategory,
  SpeedCalibrationConfig,
  TrackedObjectRecord,
  VehicleBreakdown,
  VideoJobStatus,
} from '../types/vision';
import { getCategoryColor } from '../utils/webgl';
import { drawHeatmapOverlay } from './reportExport';

const ANIMAL_CLASSES = new Set([
  'bird',
  'cat',
  'dog',
  'horse',
  'sheep',
  'cow',
  'elephant',
  'bear',
  'zebra',
  'giraffe',
]);

export const DEFAULT_COUNTING_LINE: CountingLineConfig = {
  enabled: true,
  orientation: 'horizontal',
  position: 0.55,
  invertDirection: false,
};

export const DEFAULT_SPEED_CALIBRATION: SpeedCalibrationConfig = {
  enabled: true,
  calibrated: false,
  pixelsPerMeter: 35,
  unit: 'km/h',
};

export const DEFAULT_ALERT_SETTINGS: AlertSettingsConfig = {
  enabled: true,
  watchCategories: ['person', 'car', 'truck'],
  minConfidence: 0.55,
  triggerOnLineCrossing: true,
  speedLimitKmh: 0,
  soundEnabled: false,
  cooldownSec: 8,
};

const HEATMAP_COLS = 24;
const HEATMAP_ROWS = 16;

export function mapCocoClassToCategory(className: string): ObjectCategory {
  const lower = className.toLowerCase();
  if (lower === 'person') return 'person';
  if (lower === 'car') return 'car';
  if (lower === 'bicycle' || lower === 'motorcycle') return 'bike';
  if (lower === 'bus') return 'bus';
  if (lower === 'truck') return 'truck';
  if (ANIMAL_CLASSES.has(lower)) return 'animal';
  return 'other';
}

let modelPromise: Promise<cocoSsd.ObjectDetection> | null = null;
let loadedModel: cocoSsd.ObjectDetection | null = null;
let loadedBackendName = 'cpu';
let preferCpuBackend = false;

type CocoSsdLoadFn = typeof cocoSsd.load;

function resolveCocoSsdLoad(): CocoSsdLoadFn {
  const ns = cocoSsd as unknown as {
    load?: CocoSsdLoadFn;
    default?: { load?: CocoSsdLoadFn };
  };
  const fn = ns.load ?? ns.default?.load;
  if (typeof fn !== 'function') {
    throw new Error('COCO-SSD neural model loader is unavailable in this bundle.');
  }
  return fn;
}

export async function ensureLocalNeuralModel(
  forceCpu = false,
): Promise<cocoSsd.ObjectDetection> {
  if (forceCpu) {
    preferCpuBackend = true;
    if (tf.getBackend() !== 'cpu') {
      loadedModel = null;
      modelPromise = null;
    }
  }
  if (loadedModel && (!forceCpu || tf.getBackend() === 'cpu')) {
    return loadedModel;
  }
  if (!modelPromise) {
    modelPromise = (async () => {
      try {
        let webglOk = false;
        if (!preferCpuBackend) {
          try {
            webglOk = await tf.setBackend('webgl');
          } catch {
            webglOk = false;
          }
        }
        if (!webglOk) {
          preferCpuBackend = true;
          await tf.setBackend('cpu');
        }
        await tf.ready();
        loadedBackendName = tf.getBackend() || 'cpu';

        const loadCocoSsd = resolveCocoSsdLoad();
        try {
          const model = await loadCocoSsd({ base: 'mobilenet_v2' });
          loadedModel = model;
          return model;
        } catch {
          const fallbackModel = await loadCocoSsd({ base: 'lite_mobilenet_v2' });
          loadedModel = fallbackModel;
          return fallbackModel;
        }
      } catch (err) {
        modelPromise = null;
        throw err;
      }
    })();
  }
  return modelPromise;
}

/**
 * Runs COCO-SSD inference on a canvas and automatically falls back from WebGL to CPU
 * if a browser GPU/WebGL shader or context-limit error occurs at runtime.
 */
export async function detectObjectsSafe(
  canvas: HTMLCanvasElement,
  maxNumBoxes = 25,
  minScore = 0.2,
): Promise<cocoSsd.DetectedObject[]> {
  const model = await ensureLocalNeuralModel(preferCpuBackend);
  try {
    return await model.detect(canvas, maxNumBoxes, minScore);
  } catch (err) {
    if (tf.getBackend() !== 'cpu') {
      preferCpuBackend = true;
      try {
        await tf.setBackend('cpu');
        await tf.ready();
        loadedBackendName = tf.getBackend() || 'cpu';
        return await model.detect(canvas, maxNumBoxes, minScore);
      } catch {
        // Reload model cleanly on CPU backend if previous weights were bound to lost WebGL textures
        loadedModel = null;
        modelPromise = null;
        const freshModel = await ensureLocalNeuralModel(true);
        return await freshModel.detect(canvas, maxNumBoxes, minScore);
      }
    }
    throw err;
  }
}

export function isLocalModelReady(): boolean {
  return loadedModel !== null;
}

export function getLocalTfBackend(): string {
  return loadedBackendName;
}

function computeIoU(a: BoundingBox, b: BoundingBox): number {
  const x1 = Math.max(a.x1, b.x1);
  const y1 = Math.max(a.y1, b.y1);
  const x2 = Math.min(a.x2, b.x2);
  const y2 = Math.min(a.y2, b.y2);
  const interW = Math.max(0, x2 - x1);
  const interH = Math.max(0, y2 - y1);
  const interArea = interW * interH;
  if (interArea <= 0) return 0;
  const areaA = Math.max(1e-6, (a.x2 - a.x1) * (a.y2 - a.y1));
  const areaB = Math.max(1e-6, (b.x2 - b.x1) * (b.y2 - b.y1));
  return interArea / (areaA + areaB - interArea);
}

interface InternalTrackState {
  record: TrackedObjectRecord;
  vx: number;
  vy: number;
  missedFrames: number;
  lastPxX: number;
  lastPxY: number;
  lastFrameTimeSec: number;
  emaSpeedMps: number | null;
  lastSide: number; // -1 or +1 relative to virtual counting line, 0 = unset
  lastCrossFrame: number;
}

export interface TrackerRuntimeConfig {
  countingLine?: CountingLineConfig;
  speedCalibration?: SpeedCalibrationConfig;
  alertSettings?: AlertSettingsConfig;
}

/**
 * BoT-SORT / ByteTrack-inspired two-stage IoU + linear velocity multi-object tracker.
 * Computes real people & vehicle counts, line-crossing entry/exit, calibrated/approximate speed,
 * smart detection alerts, and 2D spatial movement heatmaps strictly from real predictions.
 */
export class LocalMultiObjectTracker {
  public readonly sessionId: string;
  public readonly sourceType: 'webcam' | 'video';
  public readonly sourceName: string;
  public readonly modelName: string;
  public readonly trackerName: string;
  public readonly createdAt: string;

  private nextTrackId = 1;
  private frameIndex = 0;
  private totalDetections = 0;
  private confidenceSum = 0;
  private categoryTotals: Record<string, number> = {};
  private tracks = new Map<number, InternalTrackState>();
  private uniquePeopleIds = new Set<number>();
  private uniqueVehicleIds: Record<keyof VehicleBreakdown, Set<number>> = {
    car: new Set<number>(),
    bike: new Set<number>(),
    bus: new Set<number>(),
    truck: new Set<number>(),
  };
  private entryCount = 0;
  private exitCount = 0;
  private recentCrossings: LineCrossingEvent[] = [];
  private allAlerts: DetectionAlert[] = [];
  private alertSeq = 0;
  private alertCooldownMap = new Map<string, number>();
  private heatmapCells: number[] = new Array(HEATMAP_COLS * HEATMAP_ROWS).fill(0);
  private heatmapMax = 0;
  private speedSampleSum = 0;
  private speedSampleCount = 0;
  private maxObservedSpeedKmh = 0;
  private lastSpeedCalibrated = false;

  private timeline: DetectionSession['timeline'] = [];
  private lastTimestamp = performance.now();
  private simTimeSec = 0;
  private lastConfidenceThreshold = 0.35;

  constructor(options: {
    sourceType: 'webcam' | 'video';
    sourceName: string;
    modelName: string;
    trackerName: string;
  }) {
    this.sessionId =
      typeof crypto !== 'undefined' && crypto.randomUUID
        ? crypto.randomUUID()
        : `sess-${Date.now()}-${Math.random().toString(36).slice(2, 8)}`;
    this.sourceType = options.sourceType;
    this.sourceName = options.sourceName;
    this.modelName = options.modelName;
    this.trackerName = options.trackerName;
    this.createdAt = new Date().toISOString();
  }

  public resetHeatmap() {
    this.heatmapCells.fill(0);
    this.heatmapMax = 0;
  }

  public resetLineCounts() {
    this.entryCount = 0;
    this.exitCount = 0;
    this.recentCrossings = [];
    for (const st of this.tracks.values()) {
      st.lastSide = 0;
      st.lastCrossFrame = -999;
      st.record.last_crossing = null;
    }
  }

  private getLineSide(
    cxNorm: number,
    cyNorm: number,
    line: CountingLineConfig,
  ): number {
    const coord = line.orientation === 'horizontal' ? cyNorm : cxNorm;
    const delta = coord - line.position;
    if (Math.abs(delta) < 0.004) return 0;
    return delta > 0 ? 1 : -1;
  }

  private registerUniqueCategory(trackId: number, category: ObjectCategory) {
    if (category === 'person') {
      this.uniquePeopleIds.add(trackId);
    } else if (
      category === 'car' ||
      category === 'bike' ||
      category === 'bus' ||
      category === 'truck'
    ) {
      this.uniqueVehicleIds[category].add(trackId);
    }
  }

  private accumulateHeatmap(cxNorm: number, cyNorm: number) {
    const col = Math.min(HEATMAP_COLS - 1, Math.max(0, Math.floor(cxNorm * HEATMAP_COLS)));
    const row = Math.min(HEATMAP_ROWS - 1, Math.max(0, Math.floor(cyNorm * HEATMAP_ROWS)));
    const idx = row * HEATMAP_COLS + col;
    this.heatmapCells[idx] += 1;
    if (this.heatmapCells[idx] > this.heatmapMax) {
      this.heatmapMax = this.heatmapCells[idx];
    }
  }

  private maybeEmitAlert(
    key: string,
    alert: Omit<DetectionAlert, 'id' | 'timestamp'>,
    nowSec: number,
    cooldownSec: number,
    outList: DetectionAlert[],
  ) {
    const prev = this.alertCooldownMap.get(key) ?? -Infinity;
    if (nowSec - prev < Math.max(1, cooldownSec)) return;
    this.alertCooldownMap.set(key, nowSec);
    this.alertSeq += 1;
    const full: DetectionAlert = {
      ...alert,
      id: `al-${this.frameIndex}-${this.alertSeq}`,
      timestamp: new Date().toISOString(),
    };
    this.allAlerts.unshift(full);
    if (this.allAlerts.length > 150) {
      this.allAlerts.length = 150;
    }
    outList.push(full);
  }

  public update(
    rawPredictions: cocoSsd.DetectedObject[],
    width: number,
    height: number,
    confidenceThreshold: number,
    inferenceMs: number,
    fpsHint?: number,
    runtimeConfig?: TrackerRuntimeConfig,
  ): FrameDetectionResponse {
    this.lastConfidenceThreshold = confidenceThreshold;
    this.frameIndex += 1;
    const nowMs = performance.now();
    const realDtSec = Math.max(0.001, (nowMs - this.lastTimestamp) / 1000);
    this.lastTimestamp = nowMs;

    // For batch video processing use frame-step timestamp; for live webcam use actual wall-clock delta
    const dtSec = fpsHint && fpsHint > 0 ? 1 / fpsHint : realDtSec;
    this.simTimeSec += dtSec;
    const measuredFps = Math.min(60, 1 / realDtSec);
    const wallNowSec = Date.now() / 1000;

    const countingLine = runtimeConfig?.countingLine ?? DEFAULT_COUNTING_LINE;
    const speedCal = runtimeConfig?.speedCalibration ?? DEFAULT_SPEED_CALIBRATION;
    const alertCfg = runtimeConfig?.alertSettings ?? DEFAULT_ALERT_SETTINGS;
    this.lastSpeedCalibrated = speedCal.calibrated;

    const lowThresh = Math.max(0.15, confidenceThreshold * 0.55);

    type Candidate = {
      className: string;
      category: ObjectCategory;
      score: number;
      bbox: BoundingBox;
      bboxNorm: BoundingBox;
    };

    const highDets: Candidate[] = [];
    const lowDets: Candidate[] = [];

    for (const pred of rawPredictions) {
      if (pred.score < lowThresh) continue;
      const [bx, by, bw, bh] = pred.bbox;
      const x1 = Math.max(0, bx);
      const y1 = Math.max(0, by);
      const x2 = Math.min(width, bx + bw);
      const y2 = Math.min(height, by + bh);
      if (x2 <= x1 || y2 <= y1) continue;

      const cand: Candidate = {
        className: pred.class,
        category: mapCocoClassToCategory(pred.class),
        score: pred.score,
        bbox: { x1, y1, x2, y2 },
        bboxNorm: {
          x1: x1 / Math.max(width, 1),
          y1: y1 / Math.max(height, 1),
          x2: x2 / Math.max(width, 1),
          y2: y2 / Math.max(height, 1),
        },
      };
      if (pred.score >= confidenceThreshold) highDets.push(cand);
      else lowDets.push(cand);
    }

    // Predict current track positions using velocity
    const predictedBoxes = new Map<number, BoundingBox>();
    for (const [id, st] of this.tracks.entries()) {
      if (st.missedFrames > 30) continue;
      const b = st.record.bbox_norm;
      predictedBoxes.set(id, {
        x1: Math.min(1, Math.max(0, b.x1 + st.vx)),
        y1: Math.min(1, Math.max(0, b.y1 + st.vy)),
        x2: Math.min(1, Math.max(0, b.x2 + st.vx)),
        y2: Math.min(1, Math.max(0, b.y2 + st.vy)),
      });
    }

    const matchedTrackIds = new Set<number>();
    const assignedDetections: DetectionItem[] = [];
    const frameAlerts: DetectionAlert[] = [];

    const processMatchedOrNew = (
      trackId: number,
      st: InternalTrackState,
      cand: Candidate,
      isNew: boolean,
    ) => {
      const nextCx = (cand.bboxNorm.x1 + cand.bboxNorm.x2) / 2;
      const footY = cand.bboxNorm.y2;
      const centerY = (cand.bboxNorm.y1 + cand.bboxNorm.y2) / 2;
      const pxX = nextCx * width;
      const pxY = footY * height;

      this.registerUniqueCategory(trackId, cand.category);
      this.accumulateHeatmap(nextCx, centerY);

      // 1. Speed Estimation using frame timestamps & pixel-to-meter calibration
      let speedKmh: number | null = null;
      let speedMps: number | null = null;
      if (!isNew && speedCal.enabled) {
        const dtTrack = Math.max(0.02, this.simTimeSec - st.lastFrameTimeSec);
        const distPx = Math.hypot(pxX - st.lastPxX, pxY - st.lastPxY);
        const ppm = Math.max(1, speedCal.pixelsPerMeter || 35);
        // Suppress tiny sub-2px detector bounding box jitter
        const instMps = distPx < 2.2 ? 0 : distPx / ppm / dtTrack;
        // Clamp implausible single-frame teleportation spikes
        const clampedMps = Math.min(60, instMps);
        st.emaSpeedMps =
          st.emaSpeedMps === null
            ? clampedMps
            : st.emaSpeedMps * 0.65 + clampedMps * 0.35;
        speedMps = Number(st.emaSpeedMps.toFixed(2));
        speedKmh = Number((st.emaSpeedMps * 3.6).toFixed(1));
        st.record.speed_kmh = speedKmh;
        st.record.max_speed_kmh = Number(
          Math.max(st.record.max_speed_kmh ?? 0, speedKmh).toFixed(1),
        );
        st.record.speed_calibrated = speedCal.calibrated;

        if (speedKmh > 0.3) {
          this.speedSampleSum += speedKmh;
          this.speedSampleCount += 1;
          if (speedKmh > this.maxObservedSpeedKmh) {
            this.maxObservedSpeedKmh = speedKmh;
          }
        }
      } else {
        st.record.speed_calibrated = speedCal.calibrated;
      }

      st.lastPxX = pxX;
      st.lastPxY = pxY;
      st.lastFrameTimeSec = this.simTimeSec;

      // 2. Entry / Exit Virtual Counting Line Detection
      let crossingEvent: LineCrossingEvent | null = null;
      if (countingLine.enabled) {
        const currentSide = this.getLineSide(nextCx, centerY, countingLine);
        if (currentSide !== 0) {
          if (
            st.lastSide !== 0 &&
            st.lastSide !== currentSide &&
            this.frameIndex - st.lastCrossFrame >= 8
          ) {
            // Default: moving from -1 -> +1 (top->bottom or left->right) = Entry; +1 -> -1 = Exit
            let direction: 'entry' | 'exit' =
              st.lastSide < currentSide ? 'entry' : 'exit';
            if (countingLine.invertDirection) {
              direction = direction === 'entry' ? 'exit' : 'entry';
            }
            if (direction === 'entry') this.entryCount += 1;
            else this.exitCount += 1;

            st.lastCrossFrame = this.frameIndex;
            st.record.last_crossing = direction;
            crossingEvent = {
              id: `cr-${this.frameIndex}-${trackId}`,
              track_id: trackId,
              class_name: cand.className,
              category: cand.category,
              direction,
              frame: this.frameIndex,
              timestamp: new Date().toISOString(),
            };
            this.recentCrossings.unshift(crossingEvent);
            if (this.recentCrossings.length > 30) {
              this.recentCrossings.length = 30;
            }
          }
          st.lastSide = currentSide;
        }
      }

      // 3. Smart Detection Alerts
      if (alertCfg.enabled) {
        if (
          alertCfg.watchCategories.includes(cand.category) &&
          cand.score >= alertCfg.minConfidence
        ) {
          this.maybeEmitAlert(
            `cat:${cand.category}:${trackId}`,
            {
              type: 'category',
              severity: cand.category === 'person' ? 'warning' : 'info',
              track_id: trackId,
              class_name: cand.className,
              category: cand.category,
              confidence: Number(cand.score.toFixed(4)),
              message: `${cand.className.toUpperCase()} detected (ID #${trackId}, ${Math.round(cand.score * 100)}% conf)`,
            },
            wallNowSec,
            alertCfg.cooldownSec,
            frameAlerts,
          );
        }

        if (alertCfg.triggerOnLineCrossing && crossingEvent) {
          this.maybeEmitAlert(
            `cross:${trackId}:${crossingEvent.direction}`,
            {
              type: 'line_crossing',
              severity: crossingEvent.direction === 'entry' ? 'warning' : 'info',
              track_id: trackId,
              class_name: cand.className,
              category: cand.category,
              confidence: Number(cand.score.toFixed(4)),
              message: `${cand.className.toUpperCase()} #${trackId} crossed virtual gate (${crossingEvent.direction.toUpperCase()})`,
            },
            wallNowSec,
            Math.min(3, alertCfg.cooldownSec),
            frameAlerts,
          );
        }

        if (
          alertCfg.speedLimitKmh > 0 &&
          speedKmh !== null &&
          speedKmh >= alertCfg.speedLimitKmh
        ) {
          const approxNote = speedCal.calibrated ? '' : ' (approx)';
          this.maybeEmitAlert(
            `speed:${trackId}`,
            {
              type: 'speed',
              severity: 'critical',
              track_id: trackId,
              class_name: cand.className,
              category: cand.category,
              confidence: Number(cand.score.toFixed(4)),
              message: `Speed limit exceeded: ${cand.className} #${trackId} at ${speedKmh.toFixed(1)} km/h${approxNote}`,
            },
            wallNowSec,
            alertCfg.cooldownSec,
            frameAlerts,
          );
        }
      }

      assignedDetections.push({
        track_id: trackId,
        class_id: 0,
        class_name: cand.className,
        category: cand.category,
        confidence: Number(cand.score.toFixed(4)),
        bbox: cand.bbox,
        bbox_norm: cand.bboxNorm,
        speed_kmh: speedKmh,
        speed_mps: speedMps,
        speed_calibrated: speedCal.calibrated,
        crossing_state: st.record.last_crossing ?? null,
      });
    };

    const matchStage = (candidates: Candidate[], minIou: number, createNew: boolean) => {
      const unmatchedCandidates: Candidate[] = [];

      for (const cand of candidates) {
        let bestId: number | null = null;
        let bestScore = minIou;

        for (const [tid, predBox] of predictedBoxes.entries()) {
          if (matchedTrackIds.has(tid)) continue;
          const st = this.tracks.get(tid);
          if (!st || st.record.category !== cand.category) continue;
          const iou = computeIoU(predBox, cand.bboxNorm);
          if (iou > bestScore) {
            bestScore = iou;
            bestId = tid;
          }
        }

        if (bestId !== null) {
          matchedTrackIds.add(bestId);
          const st = this.tracks.get(bestId)!;
          const prevBox = st.record.bbox_norm;
          const prevCx = (prevBox.x1 + prevBox.x2) / 2;
          const prevCy = (prevBox.y1 + prevBox.y2) / 2;
          const nextCx = (cand.bboxNorm.x1 + cand.bboxNorm.x2) / 2;
          const nextCy = (cand.bboxNorm.y1 + cand.bboxNorm.y2) / 2;
          st.vx = st.vx * 0.6 + (nextCx - prevCx) * 0.4;
          st.vy = st.vy * 0.6 + (nextCy - prevCy) * 0.4;
          st.missedFrames = 0;

          const area = Math.max(
            0.0001,
            (cand.bboxNorm.x2 - cand.bboxNorm.x1) * (cand.bboxNorm.y2 - cand.bboxNorm.y1),
          );
          st.record.class_name = cand.className;
          st.record.confidence = Number(cand.score.toFixed(4));
          st.record.max_confidence = Number(
            Math.max(st.record.max_confidence, cand.score).toFixed(4),
          );
          st.record.status = 'active';
          st.record.last_seen_frame = this.frameIndex;
          st.record.total_frames += 1;
          st.record.bbox_norm = cand.bboxNorm;
          st.record.trajectory.push({
            x: Number(nextCx.toFixed(4)),
            y: Number(cand.bboxNorm.y2.toFixed(4)),
            area: Number(area.toFixed(5)),
            frame: this.frameIndex,
            timestamp: Number(wallNowSec.toFixed(2)),
          });
          if (st.record.trajectory.length > 100) {
            st.record.trajectory = st.record.trajectory.slice(-100);
          }

          processMatchedOrNew(bestId, st, cand, false);
        } else {
          unmatchedCandidates.push(cand);
        }
      }

      if (createNew) {
        for (const cand of unmatchedCandidates) {
          const newId = this.nextTrackId++;
          const cx = (cand.bboxNorm.x1 + cand.bboxNorm.x2) / 2;
          const area = Math.max(
            0.0001,
            (cand.bboxNorm.x2 - cand.bboxNorm.x1) * (cand.bboxNorm.y2 - cand.bboxNorm.y1),
          );
          const rec: TrackedObjectRecord = {
            track_id: newId,
            class_name: cand.className,
            category: cand.category,
            confidence: Number(cand.score.toFixed(4)),
            max_confidence: Number(cand.score.toFixed(4)),
            status: 'active',
            first_seen_frame: this.frameIndex,
            last_seen_frame: this.frameIndex,
            total_frames: 1,
            bbox_norm: cand.bboxNorm,
            trajectory: [
              {
                x: Number(cx.toFixed(4)),
                y: Number(cand.bboxNorm.y2.toFixed(4)),
                area: Number(area.toFixed(5)),
                frame: this.frameIndex,
                timestamp: Number(wallNowSec.toFixed(2)),
              },
            ],
            speed_kmh: null,
            max_speed_kmh: 0,
            speed_calibrated: speedCal.calibrated,
            last_crossing: null,
          };
          const st: InternalTrackState = {
            record: rec,
            vx: 0,
            vy: 0,
            missedFrames: 0,
            lastPxX: cx * width,
            lastPxY: cand.bboxNorm.y2 * height,
            lastFrameTimeSec: this.simTimeSec,
            emaSpeedMps: null,
            lastSide: 0,
            lastCrossFrame: -999,
          };
          this.tracks.set(newId, st);
          matchedTrackIds.add(newId);

          processMatchedOrNew(newId, st, cand, true);
        }
      }
    };

    // Two-stage association: high-confidence first, then low-confidence recovery
    matchStage(highDets, 0.22, true);
    matchStage(lowDets, 0.35, false);

    // Mark unmatched tracks as lost
    for (const [tid, st] of this.tracks.entries()) {
      if (!matchedTrackIds.has(tid)) {
        st.missedFrames += 1;
        st.record.status = 'lost';
      }
    }

    const frameCatCounts: Record<string, number> = {};
    const frameClassCounts: Record<string, number> = {};
    for (const det of assignedDetections) {
      this.totalDetections += 1;
      this.confidenceSum += det.confidence;
      frameCatCounts[det.category] = (frameCatCounts[det.category] || 0) + 1;
      frameClassCounts[det.class_name] = (frameClassCounts[det.class_name] || 0) + 1;
      this.categoryTotals[det.category] = (this.categoryTotals[det.category] || 0) + 1;
    }

    const vehicleBreakdown: VehicleBreakdown = {
      car: frameCatCounts.car || 0,
      bike: frameCatCounts.bike || 0,
      bus: frameCatCounts.bus || 0,
      truck: frameCatCounts.truck || 0,
    };
    const vehicleBreakdownUnique: VehicleBreakdown = {
      car: this.uniqueVehicleIds.car.size,
      bike: this.uniqueVehicleIds.bike.size,
      bus: this.uniqueVehicleIds.bus.size,
      truck: this.uniqueVehicleIds.truck.size,
    };
    const vehicles =
      vehicleBreakdown.car +
      vehicleBreakdown.bike +
      vehicleBreakdown.bus +
      vehicleBreakdown.truck;
    const vehiclesUnique =
      vehicleBreakdownUnique.car +
      vehicleBreakdownUnique.bike +
      vehicleBreakdownUnique.bus +
      vehicleBreakdownUnique.truck;
    const avgConf =
      this.totalDetections > 0 ? this.confidenceSum / this.totalDetections : 0;

    if (this.frameIndex <= 120 || this.frameIndex % 4 === 0) {
      this.timeline.push({
        frame: this.frameIndex,
        time_sec: Number(
          (this.frameIndex / Math.max(fpsHint || measuredFps || 12, 1)).toFixed(2),
        ),
        total: assignedDetections.length,
        people: frameCatCounts.person || 0,
        vehicles,
        cars: vehicleBreakdown.car,
        bikes: vehicleBreakdown.bike,
        buses: vehicleBreakdown.bus,
        trucks: vehicleBreakdown.truck,
        animals: frameCatCounts.animal || 0,
        other: frameCatCounts.other || 0,
      });
      if (this.timeline.length > 200) {
        this.timeline = this.timeline.filter((_, idx) => idx % 2 === 0);
      }
    }

    const activeTracks = Array.from(this.tracks.values()).map((s) => ({
      ...s.record,
      trajectory: [...s.record.trajectory],
    }));

    const heatmap: HeatmapData = {
      cols: HEATMAP_COLS,
      rows: HEATMAP_ROWS,
      cells: [...this.heatmapCells],
      max_value: this.heatmapMax,
    };

    return {
      session_id: this.sessionId,
      frame_index: this.frameIndex,
      timestamp: wallNowSec,
      inference_ms: Number(inferenceMs.toFixed(1)),
      fps: Number(measuredFps.toFixed(1)),
      frame_width: width,
      frame_height: height,
      model_name: this.modelName,
      tracker_name: this.trackerName,
      detections: assignedDetections,
      active_tracks: activeTracks,
      category_counts: frameCatCounts,
      class_counts: frameClassCounts,
      total_detections_cumulative: this.totalDetections,
      people_count: frameCatCounts.person || 0,
      people_total_unique: this.uniquePeopleIds.size,
      vehicle_count: vehicles,
      vehicle_total_unique: vehiclesUnique,
      vehicle_breakdown: vehicleBreakdown,
      vehicle_breakdown_unique: vehicleBreakdownUnique,
      entry_count: this.entryCount,
      exit_count: this.exitCount,
      recent_crossings: [...this.recentCrossings.slice(0, 10)],
      new_alerts: frameAlerts,
      heatmap,
      average_confidence: Number(avgConf.toFixed(4)),
      unique_track_count: this.tracks.size,
    };
  }

  public getStats() {
    const vehicleBreakdownUnique: VehicleBreakdown = {
      car: this.uniqueVehicleIds.car.size,
      bike: this.uniqueVehicleIds.bike.size,
      bus: this.uniqueVehicleIds.bus.size,
      truck: this.uniqueVehicleIds.truck.size,
    };
    const vehicleTotalUnique =
      vehicleBreakdownUnique.car +
      vehicleBreakdownUnique.bike +
      vehicleBreakdownUnique.bus +
      vehicleBreakdownUnique.truck;

    return {
      frameIndex: this.frameIndex,
      totalDetections: this.totalDetections,
      uniqueTracks: this.tracks.size,
      peopleTotalUnique: this.uniquePeopleIds.size,
      vehicleTotalUnique,
      vehicleBreakdownUnique,
      entryCount: this.entryCount,
      exitCount: this.exitCount,
      alertsCount: this.allAlerts.length,
      avgSpeedKmh:
        this.speedSampleCount > 0 ? this.speedSampleSum / this.speedSampleCount : 0,
      maxSpeedKmh: this.maxObservedSpeedKmh,
      averageConfidence:
        this.totalDetections > 0 ? this.confidenceSum / this.totalDetections : 0,
      categoryTotals: { ...this.categoryTotals },
      heatmap: {
        cols: HEATMAP_COLS,
        rows: HEATMAP_ROWS,
        cells: [...this.heatmapCells],
        max_value: this.heatmapMax,
      } as HeatmapData,
    };
  }

  public toSessionRecord(): DetectionSession {
    const stats = this.getStats();
    const tracks: TrackedObjectRecord[] = Array.from(this.tracks.values()).map((s) => ({
      ...s.record,
      status: 'completed',
      trajectory: [...s.record.trajectory],
    }));
    return {
      id: this.sessionId,
      source_type: this.sourceType,
      source_name: this.sourceName,
      created_at: this.createdAt,
      model_name: this.modelName,
      tracker_name: this.trackerName,
      confidence_threshold: this.lastConfidenceThreshold,
      total_frames: this.frameIndex,
      total_detections: stats.totalDetections,
      unique_tracks: stats.uniqueTracks,
      average_confidence: Number(stats.averageConfidence.toFixed(4)),
      category_counts: stats.categoryTotals,
      people_total_unique: stats.peopleTotalUnique,
      vehicle_total_unique: stats.vehicleTotalUnique,
      vehicle_breakdown_unique: stats.vehicleBreakdownUnique,
      entry_count: stats.entryCount,
      exit_count: stats.exitCount,
      avg_speed_kmh: Number(stats.avgSpeedKmh.toFixed(1)),
      max_speed_kmh: Number(stats.maxSpeedKmh.toFixed(1)),
      speed_calibrated: this.lastSpeedCalibrated,
      alerts: this.allAlerts.slice(0, 60),
      heatmap: stats.heatmap.max_value > 0 ? stats.heatmap : null,
      tracks,
      timeline: this.timeline,
      download_url: null,
    };
  }
}

function drawAnnotatedFrame(
  ctx: CanvasRenderingContext2D,
  video: HTMLVideoElement,
  width: number,
  height: number,
  frameResult: FrameDetectionResponse,
  options?: {
    countingLine?: CountingLineConfig;
    speedCalibration?: SpeedCalibrationConfig;
    showHeatmap?: boolean;
  },
) {
  ctx.drawImage(video, 0, 0, width, height);

  if (options?.showHeatmap && frameResult.heatmap) {
    drawHeatmapOverlay(ctx, frameResult.heatmap, 0, 0, width, height, 0.48);
  }

  // Draw virtual counting line if enabled
  const line = options?.countingLine;
  if (line?.enabled) {
    ctx.save();
    ctx.strokeStyle = '#22d3ee';
    ctx.lineWidth = 2.5;
    ctx.setLineDash([10, 6]);
    ctx.beginPath();
    if (line.orientation === 'horizontal') {
      const ly = line.position * height;
      ctx.moveTo(0, ly);
      ctx.lineTo(width, ly);
    } else {
      const lx = line.position * width;
      ctx.moveTo(lx, 0);
      ctx.lineTo(lx, height);
    }
    ctx.stroke();
    ctx.setLineDash([]);

    const gateText = `GATE · IN ${frameResult.entry_count ?? 0} | OUT ${frameResult.exit_count ?? 0}`;
    ctx.font = '600 12px "JetBrains Mono", monospace';
    const gw = ctx.measureText(gateText).width + 16;
    const gx = line.orientation === 'horizontal' ? 12 : Math.min(width - gw - 8, line.position * width + 8);
    const gy = line.orientation === 'horizontal' ? Math.max(8, line.position * height - 28) : 12;
    ctx.fillStyle = 'rgba(3, 7, 18, 0.88)';
    ctx.fillRect(gx, gy, gw, 22);
    ctx.strokeStyle = '#22d3ee';
    ctx.lineWidth = 1;
    ctx.strokeRect(gx, gy, gw, 22);
    ctx.fillStyle = '#a5f3fc';
    ctx.fillText(gateText, gx + 8, gy + 15);
    ctx.restore();
  }

  // Draw active trajectory trails with fading segments
  for (const tr of frameResult.active_tracks) {
    if (tr.status !== 'active' || tr.trajectory.length < 2) continue;
    const color = getCategoryColor(tr.category);
    const pts = tr.trajectory.slice(-32);
    for (let i = 1; i < pts.length; i++) {
      const alpha = (i / pts.length) * 0.85;
      ctx.beginPath();
      ctx.moveTo(pts[i - 1].x * width, pts[i - 1].y * height);
      ctx.lineTo(pts[i].x * width, pts[i].y * height);
      ctx.strokeStyle = color;
      ctx.lineWidth = 1.5 + (i / pts.length) * 1.5;
      ctx.globalAlpha = alpha;
      ctx.stroke();
    }
    ctx.globalAlpha = 1;
  }

  // Draw bounding boxes, tracking IDs & speed labels
  const speedCfg = options?.speedCalibration;
  for (const det of frameResult.detections) {
    const x = det.bbox_norm.x1 * width;
    const y = det.bbox_norm.y1 * height;
    const w = (det.bbox_norm.x2 - det.bbox_norm.x1) * width;
    const h = (det.bbox_norm.y2 - det.bbox_norm.y1) * height;
    const color = getCategoryColor(det.category);

    ctx.fillStyle = `${color}20`;
    ctx.fillRect(x, y, w, h);
    ctx.strokeStyle = color;
    ctx.lineWidth = 2.2;
    ctx.strokeRect(x, y, w, h);

    let speedPart = '';
    if (speedCfg?.enabled && det.speed_kmh !== null && det.speed_kmh !== undefined && det.speed_kmh > 0.4) {
      const val =
        speedCfg.unit === 'm/s'
          ? `${(det.speed_mps ?? det.speed_kmh / 3.6).toFixed(1)} m/s`
          : `${det.speed_kmh.toFixed(1)} km/h`;
      speedPart = det.speed_calibrated ? ` · ${val}` : ` · ~${val}`;
    }

    const label = `${det.track_id !== null ? `#${det.track_id} · ` : ''}${det.class_name} ${Math.round(det.confidence * 100)}%${speedPart}`;
    ctx.font = '600 13px "JetBrains Mono", monospace';
    const textW = ctx.measureText(label).width;
    const bannerY = y > 26 ? y - 24 : y + 2;
    ctx.fillStyle = 'rgba(3, 7, 18, 0.88)';
    ctx.fillRect(x, bannerY, textW + 14, 22);
    ctx.strokeStyle = color;
    ctx.lineWidth = 1;
    ctx.strokeRect(x, bannerY, textW + 14, 22);
    ctx.fillStyle = '#f8fafc';
    ctx.fillText(label, x + 7, bannerY + 15);
  }
}

/**
 * Processes an uploaded video file frame-by-frame in the browser using real neural detection
 * and multi-object tracking, producing a real downloadable annotated video blob.
 */
export async function processVideoInBrowser(
  file: File,
  options: {
    modelName: string;
    trackerName: string;
    confidence: number;
    countingLine?: CountingLineConfig;
    speedCalibration?: SpeedCalibrationConfig;
    alertSettings?: AlertSettingsConfig;
    showHeatmap?: boolean;
    onProgress: (status: VideoJobStatus) => void;
    signal?: AbortSignal;
  },
): Promise<{ job: VideoJobStatus; session: DetectionSession; videoBlobUrl: string }> {
  await ensureLocalNeuralModel();
  const tracker = new LocalMultiObjectTracker({
    sourceType: 'video',
    sourceName: file.name,
    modelName: `COCO-SSD (${options.modelName})`,
    trackerName: options.trackerName,
  });

  const jobId = `local-${Date.now()}`;
  const sourceUrl = URL.createObjectURL(file);
  const video = document.createElement('video');
  video.muted = true;
  video.playsInline = true;
  video.preload = 'auto';

  try {
    await new Promise<void>((resolve, reject) => {
      const cleanup = () => {
        video.removeEventListener('loadeddata', onLoaded);
        video.removeEventListener('loadedmetadata', onMeta);
        video.removeEventListener('error', onErr);
      };
      const timer = window.setTimeout(() => {
        cleanup();
        if (video.videoWidth > 0 && video.videoHeight > 0) {
          resolve();
        } else {
          reject(
            new Error(
              'Timed out while loading video metadata. Try converting the file to MP4 (H.264).',
            ),
          );
        }
      }, 10000);
      const onLoaded = () => {
        window.clearTimeout(timer);
        cleanup();
        resolve();
      };
      const onMeta = () => {
        if (video.readyState >= 2) {
          onLoaded();
        }
      };
      const onErr = () => {
        window.clearTimeout(timer);
        cleanup();
        reject(
          new Error(
            'Browser could not decode this video codec directly. For AVI or uncommon codecs, connect the Python FastAPI OpenCV backend.',
          ),
        );
      };
      video.addEventListener('loadeddata', onLoaded);
      video.addEventListener('loadedmetadata', onMeta);
      video.addEventListener('error', onErr);
      video.src = sourceUrl;
      video.load();
    });
  } catch (loadErr) {
    URL.revokeObjectURL(sourceUrl);
    throw loadErr;
  }

  const width = Math.min(960, video.videoWidth || 640);
  const scale = width / (video.videoWidth || 640);
  const height = Math.max(1, Math.round((video.videoHeight || 360) * scale));
  const duration = Number.isFinite(video.duration) && video.duration > 0 ? video.duration : 1;
  const sampleFps = 10;
  const totalSteps = Math.max(1, Math.min(240, Math.ceil(duration * sampleFps)));
  const stepSec = duration / totalSteps;

  const canvas = document.createElement('canvas');
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext('2d');
  if (!ctx) {
    URL.revokeObjectURL(sourceUrl);
    throw new Error('Could not acquire 2D canvas context for video frame processing.');
  }

  const chunks: Blob[] = [];
  let recorder: MediaRecorder | null = null;
  let captureStream: MediaStream | null = null;
  if (typeof MediaRecorder !== 'undefined' && typeof canvas.captureStream === 'function') {
    try {
      captureStream = canvas.captureStream(sampleFps);
      const supportsMime = typeof MediaRecorder.isTypeSupported === 'function';
      const mimeType =
        supportsMime && MediaRecorder.isTypeSupported('video/webm;codecs=vp9')
          ? 'video/webm;codecs=vp9'
          : supportsMime && MediaRecorder.isTypeSupported('video/webm')
            ? 'video/webm'
            : '';
      recorder = mimeType
        ? new MediaRecorder(captureStream, { mimeType })
        : new MediaRecorder(captureStream);
      recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) chunks.push(ev.data);
      };
      recorder.start();
    } catch {
      captureStream?.getTracks().forEach((t) => t.stop());
      captureStream = null;
      recorder = null;
    }
  }

  options.onProgress({
    job_id: jobId,
    session_id: tracker.sessionId,
    filename: file.name,
    status: 'processing',
    progress: 2,
    processed_frames: 0,
    total_frames: totalSteps,
    fps: sampleFps,
    width,
    height,
    total_detections: 0,
    unique_tracks: 0,
    average_confidence: 0,
    category_counts: {},
    active_tracks: [],
    timeline: [],
  });

  try {
    for (let i = 0; i < totalSteps; i++) {
      if (options.signal?.aborted) {
        throw new Error('Video processing was cancelled.');
      }

      const targetTime = Math.max(0, Math.min(Math.max(0, duration - 0.02), i * stepSec));
      if (Math.abs(video.currentTime - targetTime) >= 0.005 || video.readyState < 2) {
        await new Promise<void>((resolve) => {
          let settled = false;
          const finish = () => {
            if (settled) return;
            settled = true;
            window.clearTimeout(seekTimer);
            video.removeEventListener('seeked', finish);
            resolve();
          };
          const seekTimer = window.setTimeout(finish, 1500);
          video.addEventListener('seeked', finish);
          video.currentTime = targetTime;
        });
      }

      // Draw current video frame onto canvas first so TFJS always gets exact pixel dimensions
      ctx.drawImage(video, 0, 0, width, height);

      const t0 = performance.now();
      const predictions = await detectObjectsSafe(
        canvas,
        20,
        Math.max(0.15, options.confidence * 0.55),
      );
      const t1 = performance.now();

      const frameRes = tracker.update(
        predictions,
        width,
        height,
        options.confidence,
        t1 - t0,
        sampleFps,
        {
          countingLine: options.countingLine,
          speedCalibration: options.speedCalibration,
          alertSettings: options.alertSettings,
        },
      );

      drawAnnotatedFrame(ctx, video, width, height, frameRes, {
        countingLine: options.countingLine,
        speedCalibration: options.speedCalibration,
        showHeatmap: options.showHeatmap,
      });

      const stats = tracker.getStats();
      options.onProgress({
        job_id: jobId,
        session_id: tracker.sessionId,
        filename: file.name,
        status: 'processing',
        progress: Math.min(99, Math.round(((i + 1) / totalSteps) * 100)),
        processed_frames: i + 1,
        total_frames: totalSteps,
        fps: sampleFps,
        width,
        height,
        total_detections: stats.totalDetections,
        unique_tracks: stats.uniqueTracks,
        average_confidence: Number(stats.averageConfidence.toFixed(4)),
        category_counts: stats.categoryTotals,
        people_total_unique: stats.peopleTotalUnique,
        vehicle_total_unique: stats.vehicleTotalUnique,
        vehicle_breakdown_unique: stats.vehicleBreakdownUnique,
        entry_count: stats.entryCount,
        exit_count: stats.exitCount,
        alerts_count: stats.alertsCount,
        heatmap: stats.heatmap,
        active_tracks: frameRes.active_tracks,
        timeline: [],
      });

      // Yield briefly to keep 3D processing animation responsive
      await new Promise((r) => window.setTimeout(r, 15));
    }

    let videoBlobUrl = sourceUrl;
    if (recorder && recorder.state !== 'inactive') {
      await new Promise<void>((resolve) => {
        let settled = false;
        const done = () => {
          if (settled) return;
          settled = true;
          window.clearTimeout(stopTimer);
          resolve();
        };
        const stopTimer = window.setTimeout(done, 1500);
        recorder!.onstop = done;
        try {
          recorder!.stop();
        } catch {
          done();
        }
      });
      if (chunks.length > 0) {
        const blob = new Blob(chunks, { type: recorder.mimeType || 'video/webm' });
        videoBlobUrl = URL.createObjectURL(blob);
        URL.revokeObjectURL(sourceUrl);
      }
    }

    const session = tracker.toSessionRecord();
    const completedJob: VideoJobStatus = {
      job_id: jobId,
      session_id: session.id,
      filename: file.name,
      status: 'completed',
      progress: 100,
      processed_frames: session.total_frames,
      total_frames: session.total_frames,
      fps: sampleFps,
      width,
      height,
      total_detections: session.total_detections,
      unique_tracks: session.unique_tracks,
      average_confidence: session.average_confidence,
      category_counts: session.category_counts,
      people_total_unique: session.people_total_unique,
      vehicle_total_unique: session.vehicle_total_unique,
      vehicle_breakdown_unique: session.vehicle_breakdown_unique,
      entry_count: session.entry_count,
      exit_count: session.exit_count,
      alerts_count: session.alerts?.length ?? 0,
      heatmap: session.heatmap ?? undefined,
      active_tracks: session.tracks,
      timeline: session.timeline,
      download_url: videoBlobUrl,
    };

    options.onProgress(completedJob);
    return { job: completedJob, session, videoBlobUrl };
  } catch (err) {
    URL.revokeObjectURL(sourceUrl);
    if (recorder && recorder.state !== 'inactive') {
      try {
        recorder.stop();
      } catch {
        // ignore stop errors
      }
    }
    throw err;
  } finally {
    captureStream?.getTracks().forEach((t) => t.stop());
    try {
      video.pause();
      video.removeAttribute('src');
      video.load();
    } catch {
      // ignore cleanup error
    }
  }
}
