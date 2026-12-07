export type NavPage =
  | 'home'
  | 'live'
  | 'upload'
  | 'tracking'
  | 'analytics'
  | 'history'
  | 'settings';

export type YoloModelOption =
  | 'yolo11n.pt'
  | 'yolo11s.pt'
  | 'yolo11m.pt'
  | 'yolo11l.pt'
  | 'yolo11x.pt'
  | 'yolov8n.pt'
  | 'yolov8s.pt'
  | 'yolov8m.pt'
  | 'yolov8l.pt'
  | 'yolov8x.pt';

export type TrackerAlgorithm = 'botsort' | 'bytetrack';

export type AccentTheme = 'cyan' | 'cobalt' | 'violet';

export type CameraFacingMode = 'user' | 'environment';

export type AnalyticsPeriod = 'all' | 'daily' | 'weekly';

export type TrackingCategoryGroup =
  | 'all'
  | 'person'
  | 'car'
  | 'bike'
  | 'bus'
  | 'truck'
  | 'animal'
  | 'other';

export type ObjectCategory = Exclude<TrackingCategoryGroup, 'all'>;

export interface BoundingBox {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
}

export interface CountingLineConfig {
  enabled: boolean;
  orientation: 'horizontal' | 'vertical';
  /** Normalized line position along Y (for horizontal) or X (for vertical), range [0.15 .. 0.85] */
  position: number;
  /** Flip which crossing direction counts as Entry vs Exit */
  invertDirection: boolean;
}

export interface SpeedCalibrationConfig {
  enabled: boolean;
  /** True only when the user has explicitly calibrated pixelsPerMeter for their camera setup */
  calibrated: boolean;
  /** Pixels per real-world meter at the scene plane (default 35 px/m when uncalibrated -> marked approximate) */
  pixelsPerMeter: number;
  unit: 'km/h' | 'm/s';
}

export interface AlertSettingsConfig {
  enabled: boolean;
  watchCategories: ObjectCategory[];
  minConfidence: number;
  triggerOnLineCrossing: boolean;
  /** Optional speed alert threshold in km/h (0 disables speed alerts) */
  speedLimitKmh: number;
  soundEnabled: boolean;
  cooldownSec: number;
}

export interface VehicleBreakdown {
  car: number;
  bike: number;
  bus: number;
  truck: number;
}

export interface LineCrossingEvent {
  id: string;
  track_id: number;
  class_name: string;
  category: ObjectCategory;
  direction: 'entry' | 'exit';
  frame: number;
  timestamp: string;
}

export interface DetectionAlert {
  id: string;
  type: 'category' | 'line_crossing' | 'speed';
  severity: 'info' | 'warning' | 'critical';
  track_id: number | null;
  class_name: string;
  category: ObjectCategory;
  confidence: number;
  message: string;
  timestamp: string;
}

export interface HeatmapData {
  cols: number;
  rows: number;
  /** Flat row-major density counts of length cols * rows */
  cells: number[];
  max_value: number;
}

export interface DetectionItem {
  track_id: number | null;
  class_id: number;
  class_name: string;
  category: ObjectCategory;
  confidence: number;
  bbox: BoundingBox;
  /** Normalized coordinates [0..1] for resolution-independent canvas & 3D arena projection */
  bbox_norm: BoundingBox;
  /** Estimated speed in km/h (null until >= 2 frames observed) */
  speed_kmh?: number | null;
  /** Estimated speed in m/s */
  speed_mps?: number | null;
  /** True when computed with calibrated camera geometry; false means approximate */
  speed_calibrated?: boolean;
  /** Latest line crossing direction if this track crossed the virtual gate */
  crossing_state?: 'entry' | 'exit' | null;
}

export interface TrajectoryPoint {
  x: number; // normalized [0..1]
  y: number; // normalized [0..1]
  area: number; // normalized box area [0..1], used to estimate depth Z in 3D arena
  frame: number;
  timestamp: number;
}

export interface TrackedObjectRecord {
  track_id: number;
  class_name: string;
  category: ObjectCategory;
  confidence: number;
  max_confidence: number;
  status: 'active' | 'lost' | 'completed';
  first_seen_frame: number;
  last_seen_frame: number;
  total_frames: number;
  bbox_norm: BoundingBox;
  trajectory: TrajectoryPoint[];
  speed_kmh?: number | null;
  max_speed_kmh?: number | null;
  speed_calibrated?: boolean;
  last_crossing?: 'entry' | 'exit' | null;
}

export interface FrameDetectionResponse {
  session_id: string;
  frame_index: number;
  timestamp: number;
  inference_ms: number;
  fps: number;
  frame_width: number;
  frame_height: number;
  model_name?: string;
  tracker_name?: string;
  detections: DetectionItem[];
  active_tracks: TrackedObjectRecord[];
  category_counts: Record<string, number>;
  class_counts?: Record<string, number>;
  total_detections_cumulative?: number;
  people_count?: number;
  people_total_unique?: number;
  vehicle_count?: number;
  vehicle_total_unique?: number;
  vehicle_breakdown?: VehicleBreakdown;
  vehicle_breakdown_unique?: VehicleBreakdown;
  entry_count?: number;
  exit_count?: number;
  recent_crossings?: LineCrossingEvent[];
  new_alerts?: DetectionAlert[];
  heatmap?: HeatmapData;
  average_confidence?: number;
  unique_track_count: number;
}

export interface VideoJobStatus {
  job_id: string;
  session_id: string;
  filename: string;
  status: 'queued' | 'processing' | 'completed' | 'failed';
  progress: number; // 0..100
  processed_frames: number;
  total_frames: number;
  fps: number;
  width: number;
  height: number;
  total_detections: number;
  unique_tracks: number;
  average_confidence: number;
  category_counts: Record<string, number>;
  people_total_unique?: number;
  vehicle_total_unique?: number;
  vehicle_breakdown_unique?: VehicleBreakdown;
  entry_count?: number;
  exit_count?: number;
  alerts_count?: number;
  heatmap?: HeatmapData;
  active_tracks: TrackedObjectRecord[];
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
  download_url?: string;
  error?: string;
}

export interface DetectionSession {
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
  alerts?: DetectionAlert[];
  heatmap?: HeatmapData | null;
  tracks: TrackedObjectRecord[];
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

export interface PeriodReportBucket {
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
  avg_confidence: number;
}

export interface AnalyticsSummary {
  period?: AnalyticsPeriod;
  total_sessions: number;
  total_detected_objects: number;
  total_people: number;
  total_people_unique?: number;
  total_vehicles: number;
  total_vehicles_unique?: number;
  vehicle_breakdown?: VehicleBreakdown;
  total_animals: number;
  total_entries?: number;
  total_exits?: number;
  total_alerts?: number;
  avg_speed_kmh?: number;
  max_speed_kmh?: number;
  active_tracking_ids: number;
  average_confidence: number;
  processed_frames: number;
  category_distribution: Array<{
    category: string;
    label: string;
    count: number;
  }>;
  detection_timeline: Array<{
    label: string;
    timestamp: string;
    total: number;
    people: number;
    vehicles: number;
    animals: number;
    avg_confidence: number;
  }>;
  object_counting_series: Array<{
    step: string;
    people: number;
    cars: number;
    bikes: number;
    buses: number;
    trucks: number;
    animals: number;
  }>;
  period_summary?: PeriodReportBucket[];
  aggregated_heatmap?: HeatmapData | null;
}

export type InferenceEngineMode = 'auto' | 'builtin' | 'fastapi';

export interface VisionSettings {
  inferenceEngine: InferenceEngineMode;
  backendUrl: string;
  confidenceThreshold: number;
  yoloModel: YoloModelOption;
  trackerAlgorithm: TrackerAlgorithm;
  showBoundingBoxes: boolean;
  showLabels: boolean;
  showTrackIds: boolean;
  showTrajectories: boolean;
  showHeatmap: boolean;
  detectionFps: number;
  accentTheme: AccentTheme;
  selectedCameraId: string;
  countingLine: CountingLineConfig;
  speedCalibration: SpeedCalibrationConfig;
  alertSettings: AlertSettingsConfig;
}

export interface BackendHealth {
  connected: boolean;
  checking: boolean;
  statusText: string;
  modelLoaded?: string;
  trackerActive?: string;
  device?: string;
  opencvVersion?: string;
  ultralyticsVersion?: string;
  errorMessage?: string;
  lastCheckedAt?: number;
}
