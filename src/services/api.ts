import type {
  AlertSettingsConfig,
  AnalyticsPeriod,
  AnalyticsSummary,
  BackendHealth,
  CountingLineConfig,
  DetectionSession,
  FrameDetectionResponse,
  SpeedCalibrationConfig,
  VideoJobStatus,
  VisionSettings,
} from '../types/vision';

export const DEFAULT_BACKEND_URL =
  (import.meta.env.VITE_API_URL as string | undefined)?.replace(/\/+$/, '') ||
  'http://localhost:8000';

export function normalizeBaseUrl(url: string): string {
  const trimmed = url.trim().replace(/\/+$/, '');
  return trimmed;
}

export function isInsecureCrossOriginFromHttps(targetUrl: string): boolean {
  if (typeof window === 'undefined') return false;
  return (
    window.location.protocol === 'https:' &&
    /^http:\/\//i.test(targetUrl) &&
    !/^https:\/\//i.test(targetUrl)
  );
}

export function deriveWebSocketUrl(baseUrl: string, path: string): string {
  const override = (import.meta.env.VITE_WS_URL as string | undefined)?.replace(/\/+$/, '');
  const base = normalizeBaseUrl(baseUrl);
  if (!base && typeof window !== 'undefined') {
    const wsProto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    return `${wsProto}//${window.location.host}${path}`;
  }
  if (override && base === DEFAULT_BACKEND_URL) {
    return `${override}${path}`;
  }
  const wsBase = base.replace(/^https:\/\//i, 'wss://').replace(/^http:\/\//i, 'ws://');
  return `${wsBase}${path}`;
}

async function fetchJson<T>(
  url: string,
  options: RequestInit = {},
  timeoutMs = 8000,
): Promise<T> {
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    const res = await fetch(url, {
      ...options,
      signal: controller.signal,
    });
    if (!res.ok) {
      let detail = `HTTP ${res.status} ${res.statusText}`;
      try {
        const errBody = await res.json();
        if (errBody?.detail) {
          detail =
            typeof errBody.detail === 'string'
              ? errBody.detail
              : JSON.stringify(errBody.detail);
        }
      } catch {
        // ignore JSON parse failure on error body
      }
      throw new Error(detail);
    }
    return (await res.json()) as T;
  } catch (err) {
    if (err instanceof DOMException && err.name === 'AbortError') {
      throw new Error('Request timed out while contacting the vision backend.');
    }
    throw err;
  } finally {
    window.clearTimeout(timer);
  }
}

export async function checkBackendHealth(baseUrl: string): Promise<BackendHealth> {
  const cleanUrl = normalizeBaseUrl(baseUrl);
  if (cleanUrl && isInsecureCrossOriginFromHttps(cleanUrl)) {
    return {
      connected: false,
      checking: false,
      statusText: 'Offline',
      errorMessage:
        'HTTPS page cannot call an HTTP localhost endpoint directly. Use the Built-in Neural Engine or expose FastAPI over HTTPS.',
      lastCheckedAt: Date.now(),
    };
  }

  try {
    const data = await fetchJson<{
      status: string;
      engine?: string;
      model_loaded: string;
      tracker_active: string;
      device: string;
      opencv_version: string;
      ultralytics_version: string;
    }>(`${cleanUrl}/api/health`, { method: 'GET' }, 3500);

    return {
      connected: true,
      checking: false,
      statusText: data.status === 'ok' ? 'Connected' : data.status,
      modelLoaded: data.model_loaded,
      trackerActive: data.tracker_active,
      device: data.device,
      opencvVersion: data.opencv_version,
      ultralyticsVersion: data.ultralytics_version,
      lastCheckedAt: Date.now(),
    };
  } catch (err) {
    const message =
      err instanceof Error
        ? err.message
        : 'Unable to reach Python FastAPI backend.';
    return {
      connected: false,
      checking: false,
      statusText: 'Offline',
      errorMessage: message,
      lastCheckedAt: Date.now(),
    };
  }
}

export async function detectFrameFormData(
  baseUrl: string,
  jpegBlob: Blob,
  options: {
    sessionId?: string;
    model: string;
    tracker: string;
    confidence: number;
    sourceName?: string;
    countingLine?: CountingLineConfig;
    speedCalibration?: SpeedCalibrationConfig;
    alertSettings?: AlertSettingsConfig;
  },
): Promise<FrameDetectionResponse> {
  const cleanUrl = normalizeBaseUrl(baseUrl);
  const formData = new FormData();
  formData.append('file', jpegBlob, 'frame.jpg');
  if (options.sessionId) formData.append('session_id', options.sessionId);
  formData.append('model', options.model);
  formData.append('tracker', options.tracker);
  formData.append('confidence', String(options.confidence));
  if (options.sourceName) formData.append('source_name', options.sourceName);
  if (options.countingLine) {
    formData.append('counting_line_json', JSON.stringify(options.countingLine));
  }
  if (options.speedCalibration) {
    formData.append('speed_calibration_json', JSON.stringify(options.speedCalibration));
  }
  if (options.alertSettings) {
    formData.append('alert_settings_json', JSON.stringify(options.alertSettings));
  }

  return fetchJson<FrameDetectionResponse>(
    `${cleanUrl}/detect`,
    {
      method: 'POST',
      body: formData,
    },
    12000,
  );
}

export async function detectSingleFrame(
  baseUrl: string,
  payload: {
    image_base64: string;
    session_id?: string;
    model?: string;
    tracker?: string;
    confidence?: number;
  },
): Promise<FrameDetectionResponse> {
  const cleanUrl = normalizeBaseUrl(baseUrl);
  return fetchJson<FrameDetectionResponse>(
    `${cleanUrl}/api/detect/frame`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    },
    15000,
  );
}

export async function saveSessionRecord(
  baseUrl: string,
  session: DetectionSession,
): Promise<DetectionSession> {
  const cleanUrl = normalizeBaseUrl(baseUrl);
  return fetchJson<DetectionSession>(
    `${cleanUrl}/api/sessions`,
    {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(session),
    },
    10000,
  );
}

export async function finalizeLiveSession(
  baseUrl: string,
  sessionId: string,
): Promise<DetectionSession> {
  const cleanUrl = normalizeBaseUrl(baseUrl);
  return fetchJson<DetectionSession>(
    `${cleanUrl}/api/sessions/${encodeURIComponent(sessionId)}/finalize`,
    { method: 'POST' },
    10000,
  );
}

export async function uploadVideoForProcessing(
  baseUrl: string,
  file: File,
  options: {
    model: string;
    tracker: string;
    confidence: number;
    countingLine?: CountingLineConfig;
    speedCalibration?: SpeedCalibrationConfig;
    alertSettings?: AlertSettingsConfig;
  },
): Promise<VideoJobStatus> {
  const cleanUrl = normalizeBaseUrl(baseUrl);
  const formData = new FormData();
  formData.append('file', file);
  formData.append('model', options.model);
  formData.append('tracker', options.tracker);
  formData.append('confidence', String(options.confidence));
  if (options.countingLine) {
    formData.append('counting_line_json', JSON.stringify(options.countingLine));
  }
  if (options.speedCalibration) {
    formData.append('speed_calibration_json', JSON.stringify(options.speedCalibration));
  }
  if (options.alertSettings) {
    formData.append('alert_settings_json', JSON.stringify(options.alertSettings));
  }

  return fetchJson<VideoJobStatus>(
    `${cleanUrl}/api/video/upload`,
    {
      method: 'POST',
      body: formData,
    },
    60000,
  );
}

export async function getVideoJobStatus(
  baseUrl: string,
  jobId: string,
): Promise<VideoJobStatus> {
  const cleanUrl = normalizeBaseUrl(baseUrl);
  return fetchJson<VideoJobStatus>(
    `${cleanUrl}/api/video/status/${encodeURIComponent(jobId)}`,
    { method: 'GET' },
    10000,
  );
}

export function getProcessedVideoDownloadUrl(baseUrl: string, jobId: string): string {
  const cleanUrl = normalizeBaseUrl(baseUrl);
  return `${cleanUrl}/api/video/download/${encodeURIComponent(jobId)}`;
}

export async function fetchAnalytics(
  baseUrl: string,
  sessionId?: string,
  period: AnalyticsPeriod = 'all',
): Promise<AnalyticsSummary> {
  const cleanUrl = normalizeBaseUrl(baseUrl);
  const params = new URLSearchParams();
  if (sessionId) params.set('session_id', sessionId);
  if (period && period !== 'all') params.set('period', period);
  const qs = params.toString();
  return fetchJson<AnalyticsSummary>(
    `${cleanUrl}/api/analytics${qs ? `?${qs}` : ''}`,
    { method: 'GET' },
    8000,
  );
}

export function getAnalyticsCsvExportUrl(
  baseUrl: string,
  period: AnalyticsPeriod = 'all',
  sessionId?: string,
): string {
  const cleanUrl = normalizeBaseUrl(baseUrl);
  const params = new URLSearchParams();
  if (period) params.set('period', period);
  if (sessionId) params.set('session_id', sessionId);
  return `${cleanUrl}/api/reports/csv?${params.toString()}`;
}

export async function fetchSessions(baseUrl: string): Promise<DetectionSession[]> {
  const cleanUrl = normalizeBaseUrl(baseUrl);
  return fetchJson<DetectionSession[]>(`${cleanUrl}/api/sessions`, { method: 'GET' }, 8000);
}

export async function fetchSessionById(
  baseUrl: string,
  sessionId: string,
): Promise<DetectionSession> {
  const cleanUrl = normalizeBaseUrl(baseUrl);
  return fetchJson<DetectionSession>(
    `${cleanUrl}/api/sessions/${encodeURIComponent(sessionId)}`,
    { method: 'GET' },
    8000,
  );
}

export async function deleteSessionById(baseUrl: string, sessionId: string): Promise<void> {
  const cleanUrl = normalizeBaseUrl(baseUrl);
  await fetchJson<{ deleted: boolean }>(
    `${cleanUrl}/api/sessions/${encodeURIComponent(sessionId)}`,
    { method: 'DELETE' },
    8000,
  );
}

export async function clearAllSessions(baseUrl: string): Promise<void> {
  const cleanUrl = normalizeBaseUrl(baseUrl);
  await fetchJson<{ cleared: boolean }>(`${cleanUrl}/api/sessions`, { method: 'DELETE' }, 8000);
}

export async function syncBackendSettings(
  baseUrl: string,
  settings: VisionSettings,
): Promise<void> {
  const cleanUrl = normalizeBaseUrl(baseUrl);
  await fetchJson(
    `${cleanUrl}/api/settings`,
    {
      method: 'PUT',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        confidence_threshold: settings.confidenceThreshold,
        yolo_model: settings.yoloModel,
        tracker_algorithm: settings.trackerAlgorithm,
        detection_fps: settings.detectionFps,
      }),
    },
    8000,
  );
}
