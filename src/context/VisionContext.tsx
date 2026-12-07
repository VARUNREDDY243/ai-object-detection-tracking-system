import React, { createContext, useCallback, useContext, useEffect, useRef, useState } from 'react';
import {
  DEFAULT_BACKEND_URL,
  checkBackendHealth,
  clearAllSessions,
  deleteSessionById,
  fetchAnalytics,
  fetchSessions,
  isInsecureCrossOriginFromHttps,
  saveSessionRecord,
  syncBackendSettings,
} from '../services/api';
import {
  DEFAULT_ALERT_SETTINGS,
  DEFAULT_COUNTING_LINE,
  DEFAULT_SPEED_CALIBRATION,
} from '../services/localVisionEngine';
import type {
  AnalyticsPeriod,
  AnalyticsSummary,
  BackendHealth,
  DetectionSession,
  InferenceEngineMode,
  NavPage,
  TrackedObjectRecord,
  VisionSettings,
} from '../types/vision';

const SETTINGS_STORAGE_KEY = 'vision_lab_3d_settings_v3';

export const DEFAULT_SETTINGS: VisionSettings = {
  inferenceEngine: 'auto',
  backendUrl: DEFAULT_BACKEND_URL,
  confidenceThreshold: 0.35,
  yoloModel: 'yolo11n.pt',
  trackerAlgorithm: 'botsort',
  showBoundingBoxes: true,
  showLabels: true,
  showTrackIds: true,
  showTrajectories: true,
  showHeatmap: false,
  detectionFps: 12,
  accentTheme: 'cyan',
  selectedCameraId: '',
  countingLine: DEFAULT_COUNTING_LINE,
  speedCalibration: DEFAULT_SPEED_CALIBRATION,
  alertSettings: DEFAULT_ALERT_SETTINGS,
};

export const EMPTY_ANALYTICS: AnalyticsSummary = {
  period: 'all',
  total_sessions: 0,
  total_detected_objects: 0,
  total_people: 0,
  total_people_unique: 0,
  total_vehicles: 0,
  total_vehicles_unique: 0,
  vehicle_breakdown: { car: 0, bike: 0, bus: 0, truck: 0 },
  total_animals: 0,
  total_entries: 0,
  total_exits: 0,
  total_alerts: 0,
  avg_speed_kmh: 0,
  max_speed_kmh: 0,
  active_tracking_ids: 0,
  average_confidence: 0,
  processed_frames: 0,
  category_distribution: [],
  detection_timeline: [],
  object_counting_series: [],
  period_summary: [],
  aggregated_heatmap: null,
};

interface VisionContextValue {
  activePage: NavPage;
  setActivePage: (page: NavPage) => void;
  settings: VisionSettings;
  updateSettings: (patch: Partial<VisionSettings>) => void;
  resetSettings: () => void;
  /** Resolved active engine currently powering detection and APIs */
  activeEngine: 'builtin' | 'fastapi';
  /** Base URL for REST calls: '' (same-origin Express) for builtin, or FastAPI URL */
  activeApiBase: string;
  health: BackendHealth;
  refreshHealth: (
    overrideUrl?: string,
    overrideEngine?: InferenceEngineMode,
  ) => Promise<BackendHealth>;
  sessions: DetectionSession[];
  sessionsLoading: boolean;
  refreshSessions: () => Promise<void>;
  persistLocalSession: (session: DetectionSession) => Promise<void>;
  removeSession: (sessionId: string) => Promise<void>;
  wipeSessions: () => Promise<void>;
  analytics: AnalyticsSummary;
  analyticsLoading: boolean;
  refreshAnalytics: (sessionId?: string, period?: AnalyticsPeriod) => Promise<void>;
  liveTracks: TrackedObjectRecord[];
  setLiveTracks: React.Dispatch<React.SetStateAction<TrackedObjectRecord[]>>;
  activeTrackingSessionId: string | null;
  setActiveTrackingSessionId: (id: string | null) => void;
  liveStats: {
    fps: number;
    inferenceMs: number;
    activeCount: number;
    uniqueTracks: number;
    isStreaming: boolean;
  };
  setLiveStats: React.Dispatch<
    React.SetStateAction<{
      fps: number;
      inferenceMs: number;
      activeCount: number;
      uniqueTracks: number;
      isStreaming: boolean;
    }>
  >;
  setupModalOpen: boolean;
  setSetupModalOpen: (open: boolean) => void;
}

const VisionContext = createContext<VisionContextValue | null>(null);

function clampSettingNum(val: unknown, fallback: number, min: number, max: number): number {
  const n = Number(val);
  if (!Number.isFinite(n)) return fallback;
  return Math.max(min, Math.min(max, n));
}

function loadStoredSettings(): VisionSettings {
  try {
    const raw = window.localStorage.getItem(SETTINGS_STORAGE_KEY);
    if (!raw) return DEFAULT_SETTINGS;
    const parsed = JSON.parse(raw) as Partial<VisionSettings>;
    return {
      ...DEFAULT_SETTINGS,
      ...parsed,
      confidenceThreshold: clampSettingNum(
        parsed.confidenceThreshold,
        DEFAULT_SETTINGS.confidenceThreshold,
        0.1,
        0.95,
      ),
      detectionFps: clampSettingNum(parsed.detectionFps, DEFAULT_SETTINGS.detectionFps, 1, 30),
      countingLine: {
        ...DEFAULT_SETTINGS.countingLine,
        ...(parsed.countingLine || {}),
        position: clampSettingNum(
          parsed.countingLine?.position,
          DEFAULT_SETTINGS.countingLine.position,
          0.1,
          0.9,
        ),
      },
      speedCalibration: {
        ...DEFAULT_SETTINGS.speedCalibration,
        ...(parsed.speedCalibration || {}),
        pixelsPerMeter: clampSettingNum(
          parsed.speedCalibration?.pixelsPerMeter,
          DEFAULT_SETTINGS.speedCalibration.pixelsPerMeter,
          1,
          1000,
        ),
      },
      alertSettings: {
        ...DEFAULT_SETTINGS.alertSettings,
        ...(parsed.alertSettings || {}),
        minConfidence: clampSettingNum(
          parsed.alertSettings?.minConfidence,
          DEFAULT_SETTINGS.alertSettings.minConfidence,
          0.1,
          0.99,
        ),
        cooldownSec: clampSettingNum(
          parsed.alertSettings?.cooldownSec,
          DEFAULT_SETTINGS.alertSettings.cooldownSec,
          1,
          300,
        ),
        speedLimitKmh: clampSettingNum(
          parsed.alertSettings?.speedLimitKmh,
          DEFAULT_SETTINGS.alertSettings.speedLimitKmh,
          0,
          300,
        ),
        watchCategories: Array.isArray(parsed.alertSettings?.watchCategories)
          ? parsed.alertSettings.watchCategories
          : DEFAULT_SETTINGS.alertSettings.watchCategories,
      },
    };
  } catch {
    return DEFAULT_SETTINGS;
  }
}

export function VisionProvider({ children }: { children: React.ReactNode }) {
  const [activePage, setActivePage] = useState<NavPage>('home');
  const [settings, setSettings] = useState<VisionSettings>(loadStoredSettings);
  const [activeEngine, setActiveEngine] = useState<'builtin' | 'fastapi'>('builtin');
  const [health, setHealth] = useState<BackendHealth>({
    connected: false,
    checking: true,
    statusText: 'Checking',
  });
  const [sessions, setSessions] = useState<DetectionSession[]>([]);
  const [sessionsLoading, setSessionsLoading] = useState(false);
  const [analytics, setAnalytics] = useState<AnalyticsSummary>(EMPTY_ANALYTICS);
  const [analyticsLoading, setAnalyticsLoading] = useState(false);
  const [liveTracks, setLiveTracks] = useState<TrackedObjectRecord[]>([]);
  const [activeTrackingSessionId, setActiveTrackingSessionId] = useState<string | null>(null);
  const [liveStats, setLiveStats] = useState({
    fps: 0,
    inferenceMs: 0,
    activeCount: 0,
    uniqueTracks: 0,
    isStreaming: false,
  });
  const [setupModalOpen, setSetupModalOpen] = useState(false);
  const healthCheckSeqRef = useRef(0);

  const activeApiBase = activeEngine === 'fastapi' ? settings.backendUrl : '';

  useEffect(() => {
    document.documentElement.setAttribute('data-accent', settings.accentTheme);
  }, [settings.accentTheme]);

  useEffect(() => {
    try {
      window.localStorage.setItem(SETTINGS_STORAGE_KEY, JSON.stringify(settings));
    } catch {
      // ignore storage quota errors
    }
  }, [settings]);

  const hydrateFromApi = useCallback(async (baseUrl: string) => {
    try {
      const [sessionList, analyticsData] = await Promise.all([
        fetchSessions(baseUrl),
        fetchAnalytics(baseUrl),
      ]);
      setSessions(sessionList);
      setAnalytics(analyticsData);
    } catch {
      // keep existing state cleanly
    }
  }, []);

  const refreshSessions = useCallback(async () => {
    setSessionsLoading(true);
    try {
      const data = await fetchSessions(activeApiBase);
      setSessions(data);
    } catch {
      setSessions([]);
    } finally {
      setSessionsLoading(false);
    }
  }, [activeApiBase]);

  const refreshAnalytics = useCallback(
    async (sessionId?: string, period: AnalyticsPeriod = 'all') => {
      setAnalyticsLoading(true);
      try {
        const data = await fetchAnalytics(activeApiBase, sessionId, period);
        setAnalytics(data);
      } catch {
        setAnalytics(EMPTY_ANALYTICS);
      } finally {
        setAnalyticsLoading(false);
      }
    },
    [activeApiBase],
  );

  const persistLocalSession = useCallback(
    async (session: DetectionSession) => {
      try {
        await saveSessionRecord('', session);
        await hydrateFromApi('');
      } catch {
        // Retain the session in local client state if server storage is temporarily unavailable
        setSessions((prev) => [session, ...prev.filter((s) => s.id !== session.id)]);
      }
    },
    [hydrateFromApi],
  );

  const refreshHealth = useCallback(
    async (overrideUrl?: string, overrideEngine?: InferenceEngineMode) => {
      const seq = ++healthCheckSeqRef.current;
      const targetFastApiUrl = overrideUrl ?? settings.backendUrl;
      const targetEngine = overrideEngine ?? settings.inferenceEngine;
      setHealth((prev) => ({ ...prev, checking: true, statusText: 'Checking' }));

      // 1. Explicit FastAPI mode
      if (targetEngine === 'fastapi') {
        const fastApiHealth = await checkBackendHealth(targetFastApiUrl);
        if (healthCheckSeqRef.current !== seq) return fastApiHealth;
        setActiveEngine('fastapi');
        setHealth(fastApiHealth);
        if (fastApiHealth.connected) {
          await hydrateFromApi(targetFastApiUrl);
        }
        return fastApiHealth;
      }

      // 2. Auto mode: only probe FastAPI if not blocked by HTTPS mixed-content policy
      if (
        targetEngine === 'auto' &&
        targetFastApiUrl &&
        !isInsecureCrossOriginFromHttps(targetFastApiUrl)
      ) {
        const fastApiHealth = await checkBackendHealth(targetFastApiUrl);
        if (healthCheckSeqRef.current !== seq) return fastApiHealth;
        if (fastApiHealth.connected) {
          setActiveEngine('fastapi');
          setHealth(fastApiHealth);
          await hydrateFromApi(targetFastApiUrl);
          return fastApiHealth;
        }
      }

      // 3. Built-in Real Neural Vision Engine + Same-Origin Express Persistence (zero network errors!)
      if (healthCheckSeqRef.current !== seq) {
        return {
          connected: true,
          checking: false,
          statusText: 'Ready',
        };
      }
      setActiveEngine('builtin');
      const builtinHealth = await checkBackendHealth('');
      if (healthCheckSeqRef.current !== seq) return builtinHealth;
      if (builtinHealth.connected) {
        setHealth(builtinHealth);
        await hydrateFromApi('');
        return builtinHealth;
      }

      const fallbackReady: BackendHealth = {
        connected: true,
        checking: false,
        statusText: 'Ready',
        modelLoaded: 'COCO-SSD Neural + BoT-SORT',
        trackerActive: 'botsort',
        device: 'Browser WebGL TFJS',
        lastCheckedAt: Date.now(),
      };
      setHealth(fallbackReady);
      return fallbackReady;
    },
    [hydrateFromApi, settings.backendUrl, settings.inferenceEngine],
  );

  useEffect(() => {
    void refreshHealth();
  }, [refreshHealth]);

  // Sync runtime inference parameters cleanly outside state updaters
  useEffect(() => {
    if (!health.connected || health.checking) return;
    const base = activeEngine === 'fastapi' ? settings.backendUrl : '';
    const timer = window.setTimeout(() => {
      void syncBackendSettings(base, settings).catch(() => {
        // non-fatal background sync
      });
    }, 180);
    return () => window.clearTimeout(timer);
  }, [
    activeEngine,
    health.checking,
    health.connected,
    settings.backendUrl,
    settings.confidenceThreshold,
    settings.detectionFps,
    settings.trackerAlgorithm,
    settings.yoloModel,
  ]);

  const updateSettings = useCallback((patch: Partial<VisionSettings>) => {
    setSettings((prev) => ({ ...prev, ...patch }));
  }, []);

  const resetSettings = useCallback(() => {
    setSettings(DEFAULT_SETTINGS);
  }, []);

  const removeSession = useCallback(
    async (sessionId: string) => {
      await deleteSessionById(activeApiBase, sessionId);
      setSessions((prev) => prev.filter((s) => s.id !== sessionId));
      if (activeTrackingSessionId === sessionId) {
        setActiveTrackingSessionId(null);
      }
      await refreshAnalytics();
    },
    [activeApiBase, activeTrackingSessionId, refreshAnalytics],
  );

  const wipeSessions = useCallback(async () => {
    await clearAllSessions(activeApiBase);
    setSessions([]);
    setActiveTrackingSessionId(null);
    setAnalytics(EMPTY_ANALYTICS);
  }, [activeApiBase]);

  return (
    <VisionContext.Provider
      value={{
        activePage,
        setActivePage,
        settings,
        updateSettings,
        resetSettings,
        activeEngine,
        activeApiBase,
        health,
        refreshHealth,
        sessions,
        sessionsLoading,
        refreshSessions,
        persistLocalSession,
        removeSession,
        wipeSessions,
        analytics,
        analyticsLoading,
        refreshAnalytics,
        liveTracks,
        setLiveTracks,
        activeTrackingSessionId,
        setActiveTrackingSessionId,
        liveStats,
        setLiveStats,
        setupModalOpen,
        setSetupModalOpen,
      }}
    >
      {children}
    </VisionContext.Provider>
  );
}

export function useVision() {
  const ctx = useContext(VisionContext);
  if (!ctx) {
    throw new Error('useVision must be used inside VisionProvider');
  }
  return ctx;
}
