import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  AlertCircle,
  AlertTriangle,
  ArrowDownUp,
  Bell,
  BellOff,
  Camera,
  CameraOff,
  Download,
  Eye,
  EyeOff,
  Flame,
  Gauge,
  GitCommitHorizontal,
  Info,
  Play,
  Radio,
  RefreshCw,
  RotateCcw,
  Search,
  Server,
  SlidersHorizontal,
  Square,
  SwitchCamera,
  Trash2,
  Video,
  Volume2,
  VolumeX,
} from 'lucide-react';
import { useVision } from '../context/VisionContext';
import {
  detectFrameFormData,
  finalizeLiveSession,
  isInsecureCrossOriginFromHttps,
} from '../services/api';
import {
  LocalMultiObjectTracker,
  detectObjectsSafe,
  ensureLocalNeuralModel,
  getLocalTfBackend,
  isLocalModelReady,
} from '../services/localVisionEngine';
import { drawHeatmapOverlay } from '../services/reportExport';
import type {
  CameraFacingMode,
  DetectionAlert,
  DetectionItem,
  FrameDetectionResponse,
  HeatmapData,
  LineCrossingEvent,
  TrackingCategoryGroup,
  VehicleBreakdown,
} from '../types/vision';
import { getCategoryColor } from '../utils/webgl';

interface CapturedShot {
  id: string;
  dataUrl: string;
  filename: string;
  timestamp: string;
  objectCount: number;
}

let sharedAlertAudioCtx: AudioContext | null = null;

function playAlertBeep(severity: DetectionAlert['severity']) {
  try {
    const AudioCtx =
      window.AudioContext ||
      (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!AudioCtx) return;
    if (!sharedAlertAudioCtx || sharedAlertAudioCtx.state === 'closed') {
      sharedAlertAudioCtx = new AudioCtx();
    }
    const ctx = sharedAlertAudioCtx;
    if (ctx.state === 'suspended') {
      void ctx.resume().catch(() => {});
    }
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = severity === 'critical' ? 'sawtooth' : 'sine';
    osc.frequency.value = severity === 'critical' ? 880 : severity === 'warning' ? 660 : 520;
    gain.gain.setValueAtTime(0.08, ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.18);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start();
    osc.stop(ctx.currentTime + 0.19);
    osc.onended = () => {
      try {
        osc.disconnect();
        gain.disconnect();
      } catch {
        // ignore disconnect errors
      }
    };
  } catch {
    // Audio playback blocked before user gesture
  }
}

type PermissionStateLabel = 'granted' | 'denied' | 'prompt' | 'unknown';
type ModelStatusState = 'idle' | 'loading' | 'ready' | 'error';
type CameraSlotRole = 'front' | 'back' | 'external' | 'unknown';

interface ClassifiedCameraDevice {
  device: MediaDeviceInfo;
  /** Raw hardware hint from capabilities/label */
  hardwareRole: CameraSlotRole;
  /** Assigned logical slot so one physical camera is NEVER both Front and Back */
  assignedSlot: 'front' | 'back' | 'extra';
  displayLabel: string;
}

function classifyCameraLabel(label: string): CameraSlotRole {
  const lower = label.toLowerCase();
  // Explicit mobile / tablet rear-facing lenses
  if (
    /\b(back|rear|environment|world|telephoto|ultra\s*wide|macro)\b/i.test(lower) ||
    /facing\s*back|back[\s_-]?facing|rear[\s_-]?facing/i.test(lower)
  ) {
    return 'back';
  }
  // Explicit external USB webcams & mobile-phone-to-Windows camera bridges
  if (
    /\b(external|logitech|brio|c920|c922|c270|c310|razer|kiyo|elgato|facecam|lifecam|anker|insta360|obsbot|droidcam|iriun|camo|epoccam|ivcam|phone\s*link|cross\s*device|iphone|android|pixel|galaxy)\b/i.test(
      lower,
    )
  ) {
    return 'external';
  }
  // Explicit built-in laptop webcams & mobile front-facing cameras
  if (
    /\b(front|user|selfie|truedepth|facetime|integrated|internal|built[\s-]?in|laptop|truevision|wide\s*vision|easycamera|hd\s*user\s*facing)\b/i.test(
      lower,
    ) ||
    /facing\s*front|front[\s_-]?facing/i.test(lower)
  ) {
    return 'front';
  }
  return 'unknown';
}

function getDeviceFacingCapability(device: MediaDeviceInfo): CameraSlotRole {
  const maybeInput = device as MediaDeviceInfo & {
    getCapabilities?: () => MediaTrackCapabilities;
  };
  try {
    const caps = maybeInput.getCapabilities?.();
    const modes = caps?.facingMode;
    if (Array.isArray(modes)) {
      if (modes.includes('environment')) return 'back';
      if (modes.includes('user')) return 'front';
    }
  } catch {
    // getCapabilities is not supported in all browsers
  }
  return 'unknown';
}

/**
 * Classifies all enumerated videoinput devices dynamically and guarantees that
 * the same physical camera deviceId is NEVER assigned as both Front and Back.
 * - On Windows laptops: built-in webcam -> Front Camera; distinct USB / phone camera -> Back / External Camera.
 * - On mobile phones: front-facing lens -> Front Camera; rear-facing lens -> Back Camera.
 */
function buildClassifiedCameraList(
  videoInputs: MediaDeviceInfo[],
  knownFacings: Map<string, CameraFacingMode>,
): ClassifiedCameraDevice[] {
  if (videoInputs.length === 0) return [];

  const withHints = videoInputs.map((device) => {
    const cached = knownFacings.get(device.deviceId);
    let hardwareRole: CameraSlotRole =
      cached === 'environment'
        ? 'back'
        : cached === 'user'
          ? 'front'
          : getDeviceFacingCapability(device);
    if (hardwareRole === 'unknown') {
      hardwareRole = classifyCameraLabel(device.label || '');
    }
    return { device, hardwareRole };
  });

  // Determine the single Front Camera (built-in laptop webcam or mobile front lens)
  let frontIdx = withHints.findIndex((item) => item.hardwareRole === 'front');
  if (frontIdx === -1) {
    // If no explicit front label, pick the first camera that is NOT explicitly rear/external
    frontIdx = withHints.findIndex(
      (item) => item.hardwareRole !== 'back' && item.hardwareRole !== 'external',
    );
  }
  // If all available non-rear cameras are external/unlabeled, assign the first non-back camera as primary Front
  if (frontIdx === -1) {
    frontIdx = withHints.findIndex((item) => item.hardwareRole !== 'back');
  }

  // Determine the distinct Back / External Camera (NEVER the same index/deviceId as Front!)
  let backIdx = -1;
  if (withHints.length > 1) {
    backIdx = withHints.findIndex(
      (item, idx) => idx !== frontIdx && item.hardwareRole === 'back',
    );
    if (backIdx === -1) {
      backIdx = withHints.findIndex(
        (item, idx) => idx !== frontIdx && item.hardwareRole === 'external',
      );
    }
    if (backIdx === -1) {
      // Any other physically distinct camera (e.g., generic "USB Video Device" connected to a Windows laptop)
      backIdx = withHints.findIndex(
        (item, idx) =>
          idx !== frontIdx &&
          (!withHints[frontIdx]?.device.deviceId ||
            item.device.deviceId !== withHints[frontIdx].device.deviceId),
      );
    }
  } else if (withHints.length === 1 && withHints[0].hardwareRole === 'back') {
    backIdx = 0;
    frontIdx = -1;
  }

  return withHints.map(({ device, hardwareRole }, idx) => {
    const assignedSlot: 'front' | 'back' | 'extra' =
      idx === frontIdx ? 'front' : idx === backIdx ? 'back' : 'extra';
    const rawLabel = device.label?.trim();

    let displayLabel: string;
    if (!rawLabel) {
      displayLabel =
        assignedSlot === 'front'
          ? `Camera ${idx + 1} (Front / Built-in)`
          : assignedSlot === 'back'
            ? `Camera ${idx + 1} (Back / External)`
            : `Camera ${idx + 1}`;
    } else if (assignedSlot === 'front') {
      displayLabel = `Front — ${rawLabel}`;
    } else if (assignedSlot === 'back') {
      displayLabel =
        hardwareRole === 'back'
          ? `Back (Rear) — ${rawLabel}`
          : `Back / External — ${rawLabel}`;
    } else {
      displayLabel = `External — ${rawLabel}`;
    }

    return {
      device,
      hardwareRole,
      assignedSlot,
      displayLabel,
    };
  });
}

function canvasToJpegBlob(canvas: HTMLCanvasElement, quality = 0.8): Promise<Blob> {
  return new Promise((resolve, reject) => {
    canvas.toBlob(
      (blob) => {
        if (blob) resolve(blob);
        else reject(new Error('Failed to encode video frame as JPEG.'));
      },
      'image/jpeg',
      quality,
    );
  });
}

function describeCameraError(err: unknown, facing: CameraFacingMode): string {
  if (err instanceof DOMException) {
    if (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError') {
      return 'Camera permission was denied. Allow camera access in your browser site settings and try again.';
    }
    if (err.name === 'NotFoundError' || err.name === 'DevicesNotFoundError') {
      return facing === 'environment'
        ? 'No rear or external USB camera was found. Connect an external USB webcam or mobile phone camera and click Refresh Cameras.'
        : 'No built-in or front camera was detected on this system.';
    }
    if (err.name === 'NotReadableError' || err.name === 'TrackStartError') {
      return 'Camera hardware is busy or in use by another Windows app or browser tab. Close other camera apps (Teams, Zoom, Camera) and retry.';
    }
    if (err.name === 'OverconstrainedError') {
      return facing === 'environment'
        ? 'Back / external camera is unavailable. Only one camera is available on this laptop — connect an external USB or mobile phone camera and click Refresh Cameras.'
        : 'Front camera constraints are not supported by the attached device.';
    }
  }
  return err instanceof Error
    ? err.message
    : 'Unable to access camera. Check browser permissions and device availability.';
}

export function LiveDetectionPage() {
  const {
    settings,
    updateSettings,
    activeEngine,
    health,
    refreshHealth,
    setLiveTracks,
    setLiveStats,
    setActivePage,
    setActiveTrackingSessionId,
    persistLocalSession,
    refreshSessions,
    refreshAnalytics,
    setSetupModalOpen,
  } = useVision();

  const videoRef = useRef<HTMLVideoElement>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement>(null);
  const captureCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const localTrackerRef = useRef<LocalMultiObjectTracker | null>(null);
  const loopTimerRef = useRef<number | null>(null);
  const inFlightRef = useRef(false);
  const detectingRef = useRef(false);
  const isSwitchingRef = useRef(false);
  const streamGenRef = useRef(0);
  const sessionIdRef = useRef<string | null>(null);
  const latestDetectionsRef = useRef<DetectionItem[]>([]);
  const latestTracksRef = useRef<FrameDetectionResponse['active_tracks']>([]);
  const latestHeatmapRef = useRef<HeatmapData | null>(null);
  const entryExitRef = useRef({ entry: 0, exit: 0 });
  const recordCanvasRef = useRef<HTMLCanvasElement | null>(null);
  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const recordedChunksRef = useRef<Blob[]>([]);
  const recordRafRef = useRef<number | null>(null);
  const knownFacingsRef = useRef<Map<string, CameraFacingMode>>(new Map());
  const lastFrontDeviceIdRef = useRef<string | null>(null);
  const lastBackDeviceIdRef = useRef<string | null>(null);
  const activeDeviceIdRef = useRef<string>('');
  const facingModeRef = useRef<CameraFacingMode>('user');
  const devicesRef = useRef<ClassifiedCameraDevice[]>([]);
  const isMountedRef = useRef(true);

  const [devices, setDevices] = useState<ClassifiedCameraDevice[]>([]);
  const [devicesRefreshing, setDevicesRefreshing] = useState(false);
  const [facingMode, setFacingMode] = useState<CameraFacingMode>('user');
  const [activeDeviceLabel, setActiveDeviceLabel] = useState<string>('');
  const [activeDeviceId, setActiveDeviceId] = useState<string>('');
  const [permissionStatus, setPermissionStatus] = useState<PermissionStateLabel>('unknown');
  const [singleCameraNotice, setSingleCameraNotice] = useState<string | null>(null);

  const [cameraActive, setCameraActive] = useState(false);
  const [cameraLoading, setCameraLoading] = useState(false);
  const [cameraError, setCameraError] = useState<string | null>(null);

  const [detecting, setDetecting] = useState(false);
  const [modelStatus, setModelStatus] = useState<ModelStatusState>(() =>
    activeEngine === 'fastapi'
      ? health.connected
        ? 'ready'
        : 'idle'
      : isLocalModelReady()
        ? 'ready'
        : 'idle',
  );
  const [modelStatusDetail, setModelStatusDetail] = useState<string>('');
  const [detectError, setDetectError] = useState<string | null>(null);
  const [emptyFramesStreak, setEmptyFramesStreak] = useState(0);

  const [detections, setDetections] = useState<DetectionItem[]>([]);
  const [categoryCounts, setCategoryCounts] = useState<Record<string, number>>({});
  const [classCounts, setClassCounts] = useState<Record<string, number>>({});
  const [vehicleBreakdown, setVehicleBreakdown] = useState<VehicleBreakdown>({
    car: 0,
    bike: 0,
    bus: 0,
    truck: 0,
  });
  const [vehicleBreakdownUnique, setVehicleBreakdownUnique] = useState<VehicleBreakdown>({
    car: 0,
    bike: 0,
    bus: 0,
    truck: 0,
  });
  const [liveAlerts, setLiveAlerts] = useState<DetectionAlert[]>([]);
  const [recentCrossings, setRecentCrossings] = useState<LineCrossingEvent[]>([]);
  const [screenshots, setScreenshots] = useState<CapturedShot[]>([]);
  const [isRecording, setIsRecording] = useState(false);
  const [recordingSec, setRecordingSec] = useState(0);
  const [recordedVideoUrl, setRecordedVideoUrl] = useState<string | null>(null);
  const recordedVideoUrlRef = useRef<string | null>(null);
  const [showGateControls, setShowGateControls] = useState(false);

  // Live Object Search & Filter state
  const [filterCategory, setFilterCategory] = useState<TrackingCategoryGroup>('all');
  const [searchQuery, setSearchQuery] = useState('');
  const [filterMinConfidence, setFilterMinConfidence] = useState(0);

  const [metrics, setMetrics] = useState({
    fps: 0,
    inferenceMs: 0,
    frameIndex: 0,
    uniqueTracks: 0,
    peopleCount: 0,
    peopleTotalUnique: 0,
    vehicleCount: 0,
    vehicleTotalUnique: 0,
    entryCount: 0,
    exitCount: 0,
    avgSpeedKmh: 0,
    maxSpeedKmh: 0,
    totalCumulative: 0,
    avgConfidence: 0,
  });

  const settingsRef = useRef(settings);
  settingsRef.current = settings;
  const activeEngineRef = useRef(activeEngine);
  activeEngineRef.current = activeEngine;
  const filterRef = useRef({
    category: filterCategory,
    query: searchQuery,
    minConf: filterMinConfidence,
  });
  filterRef.current = {
    category: filterCategory,
    query: searchQuery,
    minConf: filterMinConfidence,
  };

  // Query browser camera permission status cleanly
  useEffect(() => {
    let mounted = true;
    if (navigator.permissions?.query) {
      navigator.permissions
        .query({ name: 'camera' as PermissionName })
        .then((status) => {
          if (!mounted) return;
          setPermissionStatus(status.state as PermissionStateLabel);
          status.onchange = () => {
            if (mounted) setPermissionStatus(status.state as PermissionStateLabel);
          };
        })
        .catch(() => {
          // Safari / Firefox may not expose camera permission query
        });
    }
    return () => {
      mounted = false;
    };
  }, []);

  const loadCameraDevices = useCallback(async (): Promise<ClassifiedCameraDevice[]> => {
    if (!navigator.mediaDevices?.enumerateDevices) return [];
    try {
      const list = await navigator.mediaDevices.enumerateDevices();
      const videoInputs = list.filter((d) => d.kind === 'videoinput');

      // Prune stale device references if an external USB or mobile camera was unplugged
      const activeIds = new Set(videoInputs.map((d) => d.deviceId).filter(Boolean));
      if (activeIds.size > 0) {
        if (lastFrontDeviceIdRef.current && !activeIds.has(lastFrontDeviceIdRef.current)) {
          lastFrontDeviceIdRef.current = null;
        }
        if (lastBackDeviceIdRef.current && !activeIds.has(lastBackDeviceIdRef.current)) {
          lastBackDeviceIdRef.current = null;
        }
        if (
          settingsRef.current.selectedCameraId &&
          !activeIds.has(settingsRef.current.selectedCameraId)
        ) {
          updateSettings({ selectedCameraId: '' });
        }
      }

      const classified = buildClassifiedCameraList(videoInputs, knownFacingsRef.current);
      devicesRef.current = classified;
      setDevices(classified);

      // Show a clear single-camera notice whenever only 1 camera is available
      if (videoInputs.length === 0) {
        setSingleCameraNotice(
          'No cameras detected. Connect a webcam or allow browser camera permissions, then click Refresh Cameras.',
        );
      } else if (videoInputs.length === 1) {
        const camName = videoInputs[0].label?.trim();
        setSingleCameraNotice(
          camName
            ? `Only 1 camera is available (${camName}). Connect an external USB webcam or mobile phone camera and click Refresh Cameras to use Back / External Camera.`
            : 'Only 1 camera is available on this device. Connect an external USB webcam or mobile phone camera and click Refresh Cameras to enable dual-camera switching.',
        );
      } else {
        setSingleCameraNotice(null);
      }
      return classified;
    } catch {
      return [];
    }
  }, [updateSettings]);

  const handleRefreshCameras = useCallback(async () => {
    setDevicesRefreshing(true);
    try {
      await loadCameraDevices();
    } finally {
      window.setTimeout(() => setDevicesRefreshing(false), 300);
    }
  }, [loadCameraDevices]);

  useEffect(() => {
    void loadCameraDevices();
    const handleDeviceChange = () => {
      void loadCameraDevices();
    };
    navigator.mediaDevices?.addEventListener?.('devicechange', handleDeviceChange);
    return () => {
      navigator.mediaDevices?.removeEventListener?.('devicechange', handleDeviceChange);
    };
  }, [loadCameraDevices]);

  // Keep modelStatus synced when engine or health changes
  useEffect(() => {
    if (activeEngine === 'fastapi') {
      if (health.connected) {
        setModelStatus('ready');
        setModelStatusDetail(settings.yoloModel);
      } else {
        setModelStatus('idle');
        setModelStatusDetail('FastAPI Offline');
      }
    } else if (isLocalModelReady()) {
      setModelStatus('ready');
      setModelStatusDetail(`COCO-SSD (${getLocalTfBackend()})`);
    }
  }, [activeEngine, health.connected, settings.yoloModel]);

  const matchesLiveFilter = useCallback(
    (item: { category: string; class_name: string; track_id: number | null; confidence: number }) => {
      const f = filterRef.current;
      if (f.category !== 'all' && item.category !== f.category) return false;
      if (f.minConf > 0 && item.confidence < f.minConf) return false;
      const q = f.query.trim().toLowerCase().replace(/^#/, '');
      if (q) {
        const idStr = item.track_id !== null ? String(item.track_id) : '';
        const clsStr = item.class_name.toLowerCase();
        const catStr = item.category.toLowerCase();
        if (!idStr.includes(q) && !clsStr.includes(q) && !catStr.includes(q)) {
          return false;
        }
      }
      return true;
    },
    [],
  );

  /**
   * Pixel-accurate bounding box, track ID, confidence, speed, virtual counting line,
   * heatmap, and movement trajectory overlay matching the exact video viewport rectangle.
   */
  const drawOverlay = useCallback(
    (items: DetectionItem[], tracks: FrameDetectionResponse['active_tracks']) => {
      const video = videoRef.current;
      const canvas = overlayCanvasRef.current;
      if (!video || !canvas) return;

      const containerW = video.clientWidth;
      const containerH = video.clientHeight;
      if (!containerW || !containerH) return;

      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const targetW = Math.round(containerW * dpr);
      const targetH = Math.round(containerH * dpr);
      if (canvas.width !== targetW || canvas.height !== targetH) {
        canvas.width = targetW;
        canvas.height = targetH;
      }

      const ctx = canvas.getContext('2d');
      if (!ctx) return;
      ctx.save();
      ctx.scale(dpr, dpr);
      ctx.clearRect(0, 0, containerW, containerH);

      // Compute exact rendered video rect inside object-contain container
      const vidW = video.videoWidth || containerW;
      const vidH = video.videoHeight || containerH;
      const vidAspect = vidW / Math.max(1, vidH);
      const boxAspect = containerW / Math.max(1, containerH);

      let drawW = containerW;
      let drawH = containerH;
      let offsetX = 0;
      let offsetY = 0;

      if (vidAspect > boxAspect) {
        drawW = containerW;
        drawH = containerW / vidAspect;
        offsetY = (containerH - drawH) / 2;
      } else {
        drawH = containerH;
        drawW = containerH * vidAspect;
        offsetX = (containerW - drawW) / 2;
      }

      const currentSettings = settingsRef.current;

      // 1. Spatial Movement Heatmap overlay
      if (currentSettings.showHeatmap && latestHeatmapRef.current) {
        drawHeatmapOverlay(ctx, latestHeatmapRef.current, offsetX, offsetY, drawW, drawH, 0.52);
      }

      // 2. Virtual Entry / Exit Counting Line
      if (currentSettings.countingLine.enabled) {
        const line = currentSettings.countingLine;
        const pos = Math.min(0.85, Math.max(0.15, line.position));
        const inLabel = line.invertDirection ? 'OUT' : 'IN';
        const outLabel = line.invertDirection ? 'IN' : 'OUT';

        ctx.save();
        ctx.strokeStyle = 'rgba(34, 211, 238, 0.92)';
        ctx.lineWidth = 2.5;
        ctx.setLineDash([9, 6]);
        ctx.beginPath();
        if (line.orientation === 'horizontal') {
          const ly = offsetY + pos * drawH;
          ctx.moveTo(offsetX, ly);
          ctx.lineTo(offsetX + drawW, ly);
          ctx.stroke();
          ctx.setLineDash([]);

          // Gate IN/OUT HUD badge
          const badge = `GATE  IN ${entryExitRef.current.entry}  ·  OUT ${entryExitRef.current.exit}`;
          ctx.font = '700 11px "JetBrains Mono", monospace';
          const tw = ctx.measureText(badge).width;
          ctx.fillStyle = 'rgba(3, 7, 18, 0.88)';
          ctx.fillRect(offsetX + 10, ly - 26, tw + 16, 20);
          ctx.strokeStyle = 'rgba(34, 211, 238, 0.65)';
          ctx.lineWidth = 1;
          ctx.strokeRect(offsetX + 10, ly - 26, tw + 16, 20);
          ctx.fillStyle = '#67e8f9';
          ctx.fillText(badge, offsetX + 18, ly - 12);

          // Directional markers
          ctx.fillStyle = '#34d399';
          ctx.fillText(`↓ ${inLabel}`, offsetX + drawW - 56, ly + 15);
          ctx.fillStyle = '#fb7185';
          ctx.fillText(`↑ ${outLabel}`, offsetX + drawW - 56, ly - 8);
        } else {
          const lx = offsetX + pos * drawW;
          ctx.moveTo(lx, offsetY);
          ctx.lineTo(lx, offsetY + drawH);
          ctx.stroke();
          ctx.setLineDash([]);

          const badge = `GATE  IN ${entryExitRef.current.entry}  ·  OUT ${entryExitRef.current.exit}`;
          ctx.font = '700 11px "JetBrains Mono", monospace';
          const tw = ctx.measureText(badge).width;
          const bx = Math.min(offsetX + drawW - tw - 22, Math.max(offsetX + 8, lx - tw / 2));
          ctx.fillStyle = 'rgba(3, 7, 18, 0.88)';
          ctx.fillRect(bx, offsetY + 10, tw + 16, 20);
          ctx.strokeStyle = 'rgba(34, 211, 238, 0.65)';
          ctx.lineWidth = 1;
          ctx.strokeRect(bx, offsetY + 10, tw + 16, 20);
          ctx.fillStyle = '#67e8f9';
          ctx.fillText(badge, bx + 8, offsetY + 24);

          ctx.fillStyle = '#34d399';
          ctx.fillText(`→ ${inLabel}`, lx + 8, offsetY + drawH - 14);
          ctx.fillStyle = '#fb7185';
          ctx.fillText(`← ${outLabel}`, Math.max(offsetX + 6, lx - 50), offsetY + drawH - 14);
        }
        ctx.restore();
      }

      const filteredItems = items.filter((d) => matchesLiveFilter(d));
      const allowedTrackIds = new Set(
        filteredItems.map((d) => d.track_id).filter((id): id is number => id !== null),
      );

      // 3. Fading Object Movement Trails with unique ID anchors
      if (currentSettings.showTrajectories && tracks.length > 0) {
        tracks.forEach((tr) => {
          if (tr.status !== 'active' || tr.trajectory.length < 2) return;
          if (
            (filterRef.current.category !== 'all' ||
              filterRef.current.query.trim() !== '' ||
              filterRef.current.minConf > 0) &&
            !allowedTrackIds.has(tr.track_id)
          ) {
            return;
          }
          const color = getCategoryColor(tr.category);
          const pts = tr.trajectory.slice(-36);
          for (let i = 1; i < pts.length; i += 1) {
            const alpha = (i / pts.length) * 0.85;
            ctx.beginPath();
            ctx.moveTo(offsetX + pts[i - 1].x * drawW, offsetY + pts[i - 1].y * drawH);
            ctx.lineTo(offsetX + pts[i].x * drawW, offsetY + pts[i].y * drawH);
            ctx.strokeStyle = color;
            ctx.lineWidth = 1.5 + (i / pts.length) * 1.5;
            ctx.globalAlpha = alpha;
            ctx.stroke();
          }
          // Current trail head dot
          const lastPt = pts[pts.length - 1];
          ctx.globalAlpha = 1;
          ctx.fillStyle = color;
          ctx.beginPath();
          ctx.arc(offsetX + lastPt.x * drawW, offsetY + lastPt.y * drawH, 3.5, 0, Math.PI * 2);
          ctx.fill();
        });
      }

      if (!currentSettings.showBoundingBoxes) {
        ctx.restore();
        return;
      }

      // 4. Bounding boxes + Tracking ID + Object Class + Confidence % + Speed (with approx flag)
      filteredItems.forEach((det) => {
        const x = offsetX + det.bbox_norm.x1 * drawW;
        const y = offsetY + det.bbox_norm.y1 * drawH;
        const w = (det.bbox_norm.x2 - det.bbox_norm.x1) * drawW;
        const h = (det.bbox_norm.y2 - det.bbox_norm.y1) * drawH;
        const color = getCategoryColor(det.category);

        ctx.fillStyle = `${color}1c`;
        ctx.fillRect(x, y, w, h);

        ctx.strokeStyle = color;
        ctx.lineWidth = 2;
        ctx.strokeRect(x, y, w, h);

        // Corner calibration brackets
        const corner = Math.min(14, Math.max(6, Math.min(w, h) * 0.2));
        ctx.lineWidth = 3;
        ctx.beginPath();
        ctx.moveTo(x, y + corner);
        ctx.lineTo(x, y);
        ctx.lineTo(x + corner, y);
        ctx.moveTo(x + w - corner, y);
        ctx.lineTo(x + w, y);
        ctx.lineTo(x + w, y + corner);
        ctx.moveTo(x + w, y + h - corner);
        ctx.lineTo(x + w, y + h);
        ctx.lineTo(x + w - corner, y + h);
        ctx.moveTo(x + corner, y + h);
        ctx.lineTo(x, y + h);
        ctx.lineTo(x, y + h - corner);
        ctx.stroke();

        // Tracking ID + Object Name + Confidence % + Speed above bounding box
        if (currentSettings.showLabels || currentSettings.showTrackIds) {
          const parts: string[] = [];
          if (currentSettings.showTrackIds && det.track_id !== null) {
            parts.push(`ID #${det.track_id}`);
          }
          if (currentSettings.showLabels) {
            parts.push(`${det.class_name} ${(det.confidence * 100).toFixed(0)}%`);
          }
          if (
            currentSettings.speedCalibration.enabled &&
            typeof det.speed_kmh === 'number' &&
            det.speed_kmh > 0.2
          ) {
            const useMps = currentSettings.speedCalibration.unit === 'm/s';
            const speedVal = useMps
              ? `${(det.speed_mps ?? det.speed_kmh / 3.6).toFixed(1)} m/s`
              : `${det.speed_kmh.toFixed(1)} km/h`;
            const isCal = det.speed_calibrated ?? currentSettings.speedCalibration.calibrated;
            parts.push(isCal ? speedVal : `~${speedVal} approx`);
          }
          const label = parts.join(' · ');
          ctx.font = '600 12px "JetBrains Mono", monospace';
          const textWidth = ctx.measureText(label).width;
          const padX = 7;
          const bannerH = 22;
          const bannerY = y > bannerH + 4 ? y - bannerH - 2 : y + 2;

          ctx.fillStyle = 'rgba(3, 7, 18, 0.92)';
          ctx.fillRect(x, bannerY, textWidth + padX * 2, bannerH);
          ctx.strokeStyle = color;
          ctx.lineWidth = 1;
          ctx.strokeRect(x, bannerY, textWidth + padX * 2, bannerH);

          ctx.fillStyle = '#f8fafc';
          ctx.fillText(label, x + padX, bannerY + 15);
        }
      });

      ctx.restore();
    },
    [matchesLiveFilter],
  );

  // Immediately redraw overlay when overlay toggle settings, filters, or viewport size change
  useEffect(() => {
    if (detecting || cameraActive) {
      drawOverlay(latestDetectionsRef.current, latestTracksRef.current);
    }
  }, [
    cameraActive,
    detecting,
    drawOverlay,
    filterCategory,
    filterMinConfidence,
    searchQuery,
    settings.countingLine,
    settings.showBoundingBoxes,
    settings.showHeatmap,
    settings.showLabels,
    settings.showTrackIds,
    settings.showTrajectories,
    settings.speedCalibration,
  ]);

  useEffect(() => {
    const onResize = () => {
      if (
        latestDetectionsRef.current.length > 0 ||
        latestTracksRef.current.length > 0 ||
        settingsRef.current.countingLine.enabled
      ) {
        drawOverlay(latestDetectionsRef.current, latestTracksRef.current);
      }
    };
    window.addEventListener('resize', onResize);
    return () => window.removeEventListener('resize', onResize);
  }, [drawOverlay]);

  const applyFrameResponse = useCallback(
    (payload: FrameDetectionResponse) => {
      const dets = Array.isArray(payload.detections) ? payload.detections : [];
      const tracks = Array.isArray(payload.active_tracks) ? payload.active_tracks : [];
      const safeNum = (v: unknown, fallback = 0): number => {
        const n = Number(v);
        return Number.isFinite(n) ? n : fallback;
      };

      sessionIdRef.current = payload.session_id || sessionIdRef.current;
      latestDetectionsRef.current = dets;
      latestTracksRef.current = tracks;
      if (payload.heatmap) {
        latestHeatmapRef.current = payload.heatmap;
      }

      setDetections(dets);
      setCategoryCounts(payload.category_counts || {});

      const derivedClassCounts: Record<string, number> = payload.class_counts
        ? { ...payload.class_counts }
        : {};
      if (!payload.class_counts) {
        dets.forEach((d) => {
          derivedClassCounts[d.class_name] = (derivedClassCounts[d.class_name] || 0) + 1;
        });
      }
      setClassCounts(derivedClassCounts);

      const peopleCount = safeNum(payload.people_count ?? payload.category_counts?.person, 0);
      const liveVehicles: VehicleBreakdown = payload.vehicle_breakdown
        ? {
            car: safeNum(payload.vehicle_breakdown.car),
            bike: safeNum(payload.vehicle_breakdown.bike),
            bus: safeNum(payload.vehicle_breakdown.bus),
            truck: safeNum(payload.vehicle_breakdown.truck),
          }
        : {
            car: safeNum(payload.category_counts?.car),
            bike: safeNum(payload.category_counts?.bike),
            bus: safeNum(payload.category_counts?.bus),
            truck: safeNum(payload.category_counts?.truck),
          };
      setVehicleBreakdown(liveVehicles);
      if (payload.vehicle_breakdown_unique) {
        setVehicleBreakdownUnique({
          car: safeNum(payload.vehicle_breakdown_unique.car),
          bike: safeNum(payload.vehicle_breakdown_unique.bike),
          bus: safeNum(payload.vehicle_breakdown_unique.bus),
          truck: safeNum(payload.vehicle_breakdown_unique.truck),
        });
      }

      const vehicleCount = safeNum(
        payload.vehicle_count,
        liveVehicles.car + liveVehicles.bike + liveVehicles.bus + liveVehicles.truck,
      );

      const avgConf = safeNum(
        payload.average_confidence,
        dets.length > 0
          ? dets.reduce((sum, d) => sum + safeNum(d.confidence), 0) / dets.length
          : 0,
      );

      const speeds = dets
        .map((d) => d.speed_kmh)
        .filter((s): s is number => typeof s === 'number' && Number.isFinite(s) && s > 0);
      const frameAvgSpeed =
        speeds.length > 0 ? speeds.reduce((a, b) => a + b, 0) / speeds.length : 0;
      const frameMaxSpeed = speeds.length > 0 ? Math.max(...speeds) : 0;

      const nextEntry = safeNum(payload.entry_count, entryExitRef.current.entry);
      const nextExit = safeNum(payload.exit_count, entryExitRef.current.exit);
      entryExitRef.current = { entry: nextEntry, exit: nextExit };

      if (Array.isArray(payload.recent_crossings) && payload.recent_crossings.length > 0) {
        setRecentCrossings(payload.recent_crossings.slice(0, 12));
      }

      if (Array.isArray(payload.new_alerts) && payload.new_alerts.length > 0) {
        setLiveAlerts((prev) => [...payload.new_alerts!, ...prev].slice(0, 30));
        if (settingsRef.current.alertSettings.soundEnabled) {
          playAlertBeep(payload.new_alerts[0].severity);
        }
      }

      const fps = safeNum(payload.fps);
      const inferenceMs = safeNum(payload.inference_ms);
      const frameIndex = safeNum(payload.frame_index);
      const uniqueTrackCount = safeNum(payload.unique_track_count, tracks.length);

      setMetrics((prev) => ({
        fps,
        inferenceMs,
        frameIndex,
        uniqueTracks: uniqueTrackCount,
        peopleCount,
        peopleTotalUnique: safeNum(
          payload.people_total_unique,
          Math.max(prev.peopleTotalUnique, peopleCount),
        ),
        vehicleCount,
        vehicleTotalUnique: safeNum(
          payload.vehicle_total_unique,
          Math.max(prev.vehicleTotalUnique, vehicleCount),
        ),
        entryCount: nextEntry,
        exitCount: nextExit,
        avgSpeedKmh: frameAvgSpeed,
        maxSpeedKmh: Math.max(prev.maxSpeedKmh, frameMaxSpeed),
        totalCumulative: safeNum(
          payload.total_detections_cumulative,
          prev.totalCumulative + dets.length,
        ),
        avgConfidence: avgConf,
      }));

      setEmptyFramesStreak((prev) => (dets.length === 0 ? prev + 1 : 0));

      setLiveTracks(tracks);
      setActiveTrackingSessionId(null);
      setLiveStats({
        fps,
        inferenceMs,
        activeCount: dets.length,
        uniqueTracks: uniqueTrackCount,
        isStreaming: true,
      });

      drawOverlay(dets, tracks);
    },
    [drawOverlay, setActiveTrackingSessionId, setLiveStats, setLiveTracks],
  );

  const clearOverlayCanvas = useCallback(() => {
    const canvas = overlayCanvasRef.current;
    if (canvas) {
      const ctx = canvas.getContext('2d');
      ctx?.clearRect(0, 0, canvas.width, canvas.height);
    }
  }, []);

  /**
   * Stops ALL active media tracks (from both streamRef and video.srcObject)
   * and waits briefly so mobile/desktop camera hardware fully releases the sensor
   * before opening another physical lens.
   */
  const releaseCameraStream = useCallback(
    async (waitForHardwareRelease = true) => {
      let hadActiveStream = false;

      if (streamRef.current) {
        hadActiveStream = true;
        streamRef.current.getTracks().forEach((track) => {
          try {
            track.stop();
          } catch {
            // ignore already-ended track
          }
        });
        streamRef.current = null;
      }

      const vid = videoRef.current;
      if (vid) {
        const attached = vid.srcObject as MediaStream | null;
        if (attached && typeof attached.getTracks === 'function') {
          hadActiveStream = true;
          attached.getTracks().forEach((track) => {
            try {
              track.stop();
            } catch {
              // ignore already-ended track
            }
          });
        }
        try {
          vid.pause();
        } catch {
          // ignore
        }
        vid.srcObject = null;
      }

      clearOverlayCanvas();

      // Give mobile Android/iOS camera HAL time to completely release the lens
      if (hadActiveStream && waitForHardwareRelease) {
        await new Promise<void>((resolve) => window.setTimeout(resolve, 150));
      }
    },
    [clearOverlayCanvas],
  );

  const pauseDetectionLoop = useCallback(() => {
    detectingRef.current = false;
    if (loopTimerRef.current !== null) {
      window.clearTimeout(loopTimerRef.current);
      loopTimerRef.current = null;
    }
    inFlightRef.current = false;
    clearOverlayCanvas();
  }, [clearOverlayCanvas]);

  /**
   * Continuous frame capture loop:
   * - Captures live video frame onto HTML Canvas
   * - In FastAPI mode: converts canvas -> JPEG Blob -> FormData -> POST /detect (YOLO11n + BoT-SORT)
   * - In Built-in mode: runs real TensorFlow.js neural detection on the exact HTML Canvas + BoT-SORT/ByteTrack tracker
   */
  const runSingleDetectionStep = useCallback(async () => {
    if (!detectingRef.current || isSwitchingRef.current) return;

    const vid = videoRef.current;
    if (!vid || vid.readyState < 2 || vid.videoWidth === 0 || vid.videoHeight === 0) {
      loopTimerRef.current = window.setTimeout(() => {
        void runSingleDetectionStep();
      }, 120);
      return;
    }

    if (inFlightRef.current) return;
    inFlightRef.current = true;

    const activeGen = streamGenRef.current;
    const stepStart = performance.now();
    const currentFacing = facingModeRef.current;
    let stepHadError = false;

    try {
      if (!captureCanvasRef.current) {
        captureCanvasRef.current = document.createElement('canvas');
      }
      const cap = captureCanvasRef.current;
      const targetW = Math.min(640, vid.videoWidth);
      const scale = targetW / vid.videoWidth;
      const targetH = Math.max(1, Math.round(vid.videoHeight * scale));
      if (cap.width !== targetW || cap.height !== targetH) {
        cap.width = targetW;
        cap.height = targetH;
      }

      const capCtx = cap.getContext('2d', { willReadFrequently: false });
      if (!capCtx) {
        throw new Error('Could not acquire 2D canvas context for frame capture.');
      }
      capCtx.drawImage(vid, 0, 0, targetW, targetH);

      if (activeEngineRef.current === 'fastapi') {
        if (isInsecureCrossOriginFromHttps(settingsRef.current.backendUrl)) {
          throw new Error(
            'HTTPS page cannot post FormData to http://localhost:8000 directly (Mixed Content). Use Built-in Neural Engine or expose FastAPI over HTTPS.',
          );
        }

        const jpegBlob = await canvasToJpegBlob(cap, 0.8);
        const res = await detectFrameFormData(settingsRef.current.backendUrl, jpegBlob, {
          sessionId: sessionIdRef.current ?? undefined,
          model: settingsRef.current.yoloModel,
          tracker: settingsRef.current.trackerAlgorithm,
          confidence: settingsRef.current.confidenceThreshold,
          sourceName: `Live Camera (${currentFacing === 'environment' ? 'Back' : 'Front'})`,
          countingLine: settingsRef.current.countingLine,
          speedCalibration: settingsRef.current.speedCalibration,
          alertSettings: settingsRef.current.alertSettings,
        });

        // Discard stale response if user switched or closed the camera mid-request
        if (!detectingRef.current || streamGenRef.current !== activeGen) return;

        setDetectError(null);
        setModelStatus('ready');
        setModelStatusDetail(res.model_name || settingsRef.current.yoloModel);
        applyFrameResponse(res);
      } else {
        // Real TensorFlow.js neural inference on properly sized HTML Canvas (with auto WebGL -> CPU recovery)
        if (!localTrackerRef.current) {
          localTrackerRef.current = new LocalMultiObjectTracker({
            sourceType: 'webcam',
            sourceName: `Live Camera (${currentFacing === 'environment' ? 'Back' : 'Front'})`,
            modelName: `COCO-SSD (${settingsRef.current.yoloModel})`,
            trackerName: settingsRef.current.trackerAlgorithm,
          });
        }
        const t0 = performance.now();
        const lowFloor = Math.max(0.15, settingsRef.current.confidenceThreshold * 0.55);
        const preds = await detectObjectsSafe(cap, 25, lowFloor);
        const t1 = performance.now();

        if (!detectingRef.current || streamGenRef.current !== activeGen) return;

        const res = localTrackerRef.current.update(
          preds,
          targetW,
          targetH,
          settingsRef.current.confidenceThreshold,
          t1 - t0,
          undefined,
          {
            countingLine: settingsRef.current.countingLine,
            speedCalibration: settingsRef.current.speedCalibration,
            alertSettings: settingsRef.current.alertSettings,
          },
        );
        setDetectError(null);
        setModelStatus('ready');
        setModelStatusDetail(`COCO-SSD (${getLocalTfBackend()})`);
        applyFrameResponse(res);
      }
    } catch (err) {
      stepHadError = true;
      if (!detectingRef.current || streamGenRef.current !== activeGen) return;
      const message =
        err instanceof Error
          ? err.message
          : 'Frame transmission or object detection error.';
      setDetectError(message);
      if (/model|load|weight/i.test(message)) {
        setModelStatus('error');
      }
    } finally {
      inFlightRef.current = false;
      if (detectingRef.current && streamGenRef.current === activeGen && !isSwitchingRef.current) {
        const targetInterval = stepHadError
          ? 2000
          : Math.max(55, Math.round(1000 / Math.max(1, settingsRef.current.detectionFps)));
        const elapsed = performance.now() - stepStart;
        const nextDelay = stepHadError ? 2000 : Math.max(15, targetInterval - elapsed);
        loopTimerRef.current = window.setTimeout(() => {
          void runSingleDetectionStep();
        }, nextDelay);
      }
    }
  }, [applyFrameResponse]);

  /**
   * Strictly opens the requested physical camera:
   * - Front Camera: facingMode: { exact: "user" } (falls back only to a verified non-rear front deviceId on desktop webcams without facingMode metadata)
   * - Back Camera: facingMode: { exact: "environment" } (falls back only to an explicitly identified rear deviceId; NEVER silently opens the front camera!)
   * - Specific deviceId: deviceId: { exact: targetDeviceId }
   * Automatically pauses detection during the hardware switch and restarts it seamlessly afterward.
   */
  const openCamera = useCallback(
    async (opts?: {
      facing?: CameraFacingMode;
      deviceId?: string;
      preserveDetection?: boolean;
    }): Promise<boolean> => {
      if (isSwitchingRef.current) return false;
      isSwitchingRef.current = true;

      const targetFacing = opts?.facing ?? facingModeRef.current;
      const targetDeviceId =
        opts?.deviceId !== undefined ? opts.deviceId : settingsRef.current.selectedCameraId;
      const shouldResumeDetection = opts?.preserveDetection ?? detectingRef.current;
      const myGen = ++streamGenRef.current;

      setCameraError(null);
      setCameraLoading(true);

      // Pause active detection loop cleanly while switching sensors so no stale frames paint
      if (shouldResumeDetection) {
        pauseDetectionLoop();
      }

      // Stop all existing tracks and wait for hardware release to prevent dual streams / busy sensor errors
      await releaseCameraStream(true);

      try {
        if (!navigator.mediaDevices?.getUserMedia) {
          throw new Error(
            'Camera API (getUserMedia) is unavailable. Open this app over HTTPS or localhost.',
          );
        }

        let stream: MediaStream | null = null;

        if (targetDeviceId) {
          // Exact physical device selection from enumerated devices dropdown
          stream = await navigator.mediaDevices.getUserMedia({
            video: {
              deviceId: { exact: targetDeviceId },
              width: { ideal: 1280 },
              height: { ideal: 720 },
            },
            audio: false,
          });
        } else if (targetFacing === 'environment') {
          // BACK / EXTERNAL CAMERA:
          // - On Windows laptops: opens a physically distinct external USB camera or mobile phone camera (NEVER the built-in laptop webcam).
          // - On mobile browsers: opens the actual rear-facing lens via facingMode: { exact: "environment" }.
          // - NEVER reuses the same physical front webcam or simulates a rear camera!
          let currentDevices = await loadCameraDevices();
          const hasHiddenIds =
            currentDevices.length > 1 && currentDevices.every((c) => !c.device.deviceId);

          // On Windows laptops before permission is granted, browsers hide USB/mobile deviceIds.
          // Briefly unlock device labels without ever rendering the front webcam, then open the distinct Back/External camera.
          if (hasHiddenIds) {
            const probeStream = await navigator.mediaDevices.getUserMedia({
              video: true,
              audio: false,
            });
            probeStream.getTracks().forEach((t) => t.stop());
            await new Promise<void>((resolve) => window.setTimeout(resolve, 120));
            currentDevices = await loadCameraDevices();
          }

          const frontAssigned = currentDevices.find((c) => c.assignedSlot === 'front');
          const backAssigned = currentDevices.find(
            (c) =>
              c.assignedSlot === 'back' &&
              c.device.deviceId &&
              c.device.deviceId !== frontAssigned?.device.deviceId &&
              c.device.deviceId !== lastFrontDeviceIdRef.current,
          );
          const knownLabelsPresent = currentDevices.some((c) => Boolean(c.device.label));

          if (backAssigned) {
            // Distinct physical rear or external USB / phone camera is already enumerated -> open by exact deviceId
            stream = await navigator.mediaDevices.getUserMedia({
              video: {
                deviceId: { exact: backAssigned.device.deviceId },
                width: { ideal: 1280 },
                height: { ideal: 720 },
              },
              audio: false,
            });
          } else if (knownLabelsPresent && currentDevices.length <= 1) {
            // Only 1 physical camera exists on this laptop -> fail cleanly without reusing the front webcam
            throw new Error(
              'Only 1 camera is available on this device (built-in webcam). Connect an external USB camera or mobile phone camera, then click Refresh Cameras to use Back Camera.',
            );
          } else {
            // Mobile pre-permission path (secondary rear lens may be hidden until permission grant):
            // strictly request exact rear-facing hardware; never fall back to front camera.
            try {
              stream = await navigator.mediaDevices.getUserMedia({
                video: {
                  facingMode: { exact: 'environment' },
                  width: { ideal: 1280 },
                  height: { ideal: 720 },
                },
                audio: false,
              });
            } catch (exactBackErr) {
              if (
                exactBackErr instanceof DOMException &&
                (exactBackErr.name === 'NotAllowedError' ||
                  exactBackErr.name === 'PermissionDeniedError')
              ) {
                throw exactBackErr;
              }
              throw new Error(
                'Back / external camera is unavailable. Only one camera was detected — connect an external USB camera or mobile phone camera and click Refresh Cameras.',
              );
            }
          }

          // Strict verification: reject immediately if the browser returned the same physical front webcam
          const openedTrack = stream.getVideoTracks()[0];
          const openedSettings = openedTrack?.getSettings?.();
          const openedId = openedSettings?.deviceId || '';
          const openedFacing = openedSettings?.facingMode;
          const openedLabelRole = classifyCameraLabel(openedTrack?.label || '');

          if (
            openedFacing === 'user' ||
            (openedId && frontAssigned?.device.deviceId && openedId === frontAssigned.device.deviceId) ||
            (openedId && lastFrontDeviceIdRef.current && openedId === lastFrontDeviceIdRef.current) ||
            (openedLabelRole === 'front' && !backAssigned)
          ) {
            stream.getTracks().forEach((t) => t.stop());
            throw new Error(
              'Back / external camera is unavailable. The browser only exposed the built-in front camera — connect an external USB or mobile phone camera and click Refresh Cameras.',
            );
          }
        } else {
          // FRONT CAMERA (Built-in laptop webcam on Windows, or front-facing lens on mobile)
          const currentDevices = await loadCameraDevices();
          const backAssigned = currentDevices.find((c) => c.assignedSlot === 'back');
          const frontAssigned = currentDevices.find(
            (c) =>
              c.assignedSlot === 'front' &&
              c.device.deviceId &&
              c.device.deviceId !== backAssigned?.device.deviceId &&
              c.device.deviceId !== lastBackDeviceIdRef.current,
          );

          if (frontAssigned) {
            // Built-in laptop webcam / front lens is already identified -> open directly by exact deviceId
            stream = await navigator.mediaDevices.getUserMedia({
              video: {
                deviceId: { exact: frontAssigned.device.deviceId },
                width: { ideal: 1280 },
                height: { ideal: 720 },
              },
              audio: false,
            });
          } else {
            // Try exact mobile front camera first, then pre-permission desktop built-in webcam
            try {
              stream = await navigator.mediaDevices.getUserMedia({
                video: {
                  facingMode: { exact: 'user' },
                  width: { ideal: 1280 },
                  height: { ideal: 720 },
                },
                audio: false,
              });
            } catch (exactFrontErr) {
              if (
                exactFrontErr instanceof DOMException &&
                (exactFrontErr.name === 'NotAllowedError' ||
                  exactFrontErr.name === 'PermissionDeniedError')
              ) {
                throw exactFrontErr;
              }

              const hasOnlyUnlabeledDevices =
                currentDevices.length === 0 || currentDevices.every((c) => !c.device.deviceId);

              if (hasOnlyUnlabeledDevices) {
                // Windows desktop webcams typically omit facingMode metadata before permission is granted
                stream = await navigator.mediaDevices.getUserMedia({
                  video: {
                    width: { ideal: 1280 },
                    height: { ideal: 720 },
                  },
                  audio: false,
                });
              } else {
                throw new Error(
                  'Built-in front camera is unavailable on this device. Select an available camera from the dropdown.',
                );
              }
            }
          }

          // Strict verification: never accept a rear-facing camera when Front Camera was requested
          const openedTrack = stream.getVideoTracks()[0];
          const openedSettings = openedTrack?.getSettings?.();
          const openedId = openedSettings?.deviceId || '';
          const openedFacing = openedSettings?.facingMode;
          const openedLabelRole = classifyCameraLabel(openedTrack?.label || '');

          if (
            openedFacing === 'environment' ||
            openedLabelRole === 'back' ||
            (openedId && lastBackDeviceIdRef.current && openedId === lastBackDeviceIdRef.current)
          ) {
            stream.getTracks().forEach((t) => t.stop());
            throw new Error(
              'Front camera is unavailable on this device. Only a rear-facing camera was detected.',
            );
          }
        }

        // If another switch superseded this one while getUserMedia was pending, stop immediately
        if (streamGenRef.current !== myGen) {
          stream?.getTracks().forEach((t) => t.stop());
          return false;
        }

        if (!stream) {
          throw new Error('Could not initialize camera video stream.');
        }

        streamRef.current = stream;
        setPermissionStatus('granted');

        const activeTrack = stream.getVideoTracks()[0];
        const trackSettings = activeTrack?.getSettings?.();
        const resolvedDeviceId = trackSettings?.deviceId || targetDeviceId || '';
        const resolvedLabel = activeTrack?.label || '';

        let resolvedFacing: CameraFacingMode = targetFacing;
        if (trackSettings?.facingMode === 'user' || trackSettings?.facingMode === 'environment') {
          resolvedFacing = trackSettings.facingMode;
        } else if (targetDeviceId) {
          const matchedInList = devicesRef.current.find(
            (d) => d.device.deviceId === targetDeviceId,
          );
          if (matchedInList?.assignedSlot === 'back' || matchedInList?.assignedSlot === 'extra') {
            resolvedFacing = 'environment';
          } else if (matchedInList?.assignedSlot === 'front') {
            resolvedFacing = 'user';
          } else {
            const labelRole = classifyCameraLabel(resolvedLabel);
            if (labelRole === 'back' || labelRole === 'external') resolvedFacing = 'environment';
            else if (labelRole === 'front') resolvedFacing = 'user';
          }
        }

        if (resolvedDeviceId) {
          if (
            trackSettings?.facingMode === 'user' ||
            trackSettings?.facingMode === 'environment'
          ) {
            knownFacingsRef.current.set(resolvedDeviceId, trackSettings.facingMode);
          }
          if (resolvedFacing === 'environment') {
            lastBackDeviceIdRef.current = resolvedDeviceId;
          } else {
            lastFrontDeviceIdRef.current = resolvedDeviceId;
          }
        }

        facingModeRef.current = resolvedFacing;
        activeDeviceIdRef.current = resolvedDeviceId;
        setFacingMode(resolvedFacing);
        setActiveDeviceId(resolvedDeviceId);
        setActiveDeviceLabel(resolvedLabel);

        const vid = videoRef.current;
        if (vid) {
          vid.srcObject = stream;
          await new Promise<void>((resolve) => {
            const finish = () => {
              vid.removeEventListener('loadedmetadata', onReady);
              vid.removeEventListener('loadeddata', onReady);
              resolve();
            };
            const onReady = () => {
              if (vid.videoWidth > 0 && vid.videoHeight > 0) {
                finish();
              }
            };
            if (vid.readyState >= 2 && vid.videoWidth > 0 && vid.videoHeight > 0) {
              resolve();
            } else {
              vid.addEventListener('loadedmetadata', onReady);
              vid.addEventListener('loadeddata', onReady);
              window.setTimeout(finish, 2000);
            }
          });
          try {
            await vid.play();
          } catch {
            // Ignore benign autoplay interruption
          }
        }

        setCameraActive(true);
        await loadCameraDevices();

        // Seamlessly restart real-time object detection on the newly opened camera!
        if (shouldResumeDetection && streamGenRef.current === myGen) {
          setEmptyFramesStreak(0);
          setDetectError(null);
          detectingRef.current = true;
          setDetecting(true);
          isSwitchingRef.current = false;
          setCameraLoading(false);
          void runSingleDetectionStep();
          return true;
        }

        return true;
      } catch (err) {
        if (
          err instanceof DOMException &&
          (err.name === 'NotAllowedError' || err.name === 'PermissionDeniedError')
        ) {
          setPermissionStatus('denied');
        }
        setCameraError(describeCameraError(err, targetFacing));
        setCameraActive(false);
        setActiveDeviceLabel('');
        setActiveDeviceId('');
        activeDeviceIdRef.current = '';

        // If detection was running and the target camera is unavailable, cleanly pause detection UI
        if (shouldResumeDetection) {
          detectingRef.current = false;
          setDetecting(false);
          setLiveStats((prev) => ({ ...prev, isStreaming: false }));
        }
        return false;
      } finally {
        isSwitchingRef.current = false;
        setCameraLoading(false);
      }
    },
    [loadCameraDevices, pauseDetectionLoop, releaseCameraStream, runSingleDetectionStep, setLiveStats],
  );

  const stopDetection = useCallback(
    async (finalize = true) => {
      streamGenRef.current += 1;
      pauseDetectionLoop();
      setDetecting(false);
      setLiveStats((prev) => ({ ...prev, isStreaming: false }));

      // Finalize local neural session if active
      const localTracker = localTrackerRef.current;
      localTrackerRef.current = null;
      if (finalize && localTracker && localTracker.getStats().frameIndex > 0) {
        const record = localTracker.toSessionRecord();
        await persistLocalSession(record);
      }

      // Finalize FastAPI session if active
      const currentSid = sessionIdRef.current;
      sessionIdRef.current = null;
      if (finalize && currentSid && activeEngineRef.current === 'fastapi') {
        try {
          await finalizeLiveSession(settingsRef.current.backendUrl, currentSid);
          await Promise.all([refreshSessions(), refreshAnalytics()]);
        } catch {
          // ignore finalize failure if backend disconnected
        }
      }
    },
    [pauseDetectionLoop, persistLocalSession, refreshAnalytics, refreshSessions, setLiveStats],
  );

  const stopLiveRecording = useCallback(() => {
    if (recordRafRef.current !== null) {
      window.cancelAnimationFrame(recordRafRef.current);
      recordRafRef.current = null;
    }
    const rec = mediaRecorderRef.current;
    if (rec && rec.state !== 'inactive') {
      try {
        rec.stop();
      } catch {
        // ignore recorder stop errors
      }
    }
    mediaRecorderRef.current = null;
    setIsRecording(false);
  }, []);

  const stopCamera = useCallback(async () => {
    streamGenRef.current += 1;
    stopLiveRecording();
    await stopDetection(true);
    await releaseCameraStream(false);
    setCameraActive(false);
    setActiveDeviceLabel('');
    setActiveDeviceId('');
    activeDeviceIdRef.current = '';
    setDetectError(null);
    setDetections([]);
    setCategoryCounts({});
    setClassCounts({});
    setEmptyFramesStreak(0);
  }, [releaseCameraStream, stopDetection, stopLiveRecording]);

  const startDetection = useCallback(async () => {
    setDetectError(null);
    setEmptyFramesStreak(0);

    // If camera is not open yet, open the currently selected camera first.
    // If Back Camera was previously selected on a 1-camera laptop, switch cleanly to the available Front Camera so Start Detection succeeds.
    if (!cameraActive || !streamRef.current) {
      const onlySingleFront =
        facingModeRef.current === 'environment' &&
        !settingsRef.current.selectedCameraId &&
        devicesRef.current.length === 1 &&
        devicesRef.current[0].assignedSlot === 'front';
      if (onlySingleFront) {
        facingModeRef.current = 'user';
        setFacingMode('user');
      }
      const opened = await openCamera({
        facing: onlySingleFront ? 'user' : facingModeRef.current,
        preserveDetection: false,
      });
      if (!opened) return;
    }

    const startGen = streamGenRef.current;

    // Prepare model before launching continuous capture loop
    if (activeEngineRef.current === 'builtin') {
      setModelStatus('loading');
      setModelStatusDetail('Loading neural weights...');
      try {
        await ensureLocalNeuralModel();
        if (!isMountedRef.current || !streamRef.current || streamGenRef.current !== startGen) {
          return;
        }
        setModelStatus('ready');
        setModelStatusDetail(`COCO-SSD (${getLocalTfBackend()})`);
      } catch (err) {
        if (!isMountedRef.current) return;
        setModelStatus('error');
        setDetectError(
          err instanceof Error
            ? `Neural model loading failed: ${err.message}`
            : 'Failed to load neural detection weights.',
        );
        return;
      }
      localTrackerRef.current = new LocalMultiObjectTracker({
        sourceType: 'webcam',
        sourceName: `Live Camera (${facingModeRef.current === 'environment' ? 'Back' : 'Front'})`,
        modelName: `COCO-SSD (${settingsRef.current.yoloModel})`,
        trackerName: settingsRef.current.trackerAlgorithm,
      });
    } else {
      sessionIdRef.current = null;
      setModelStatus('ready');
      setModelStatusDetail(settingsRef.current.yoloModel);
    }

    latestHeatmapRef.current = null;
    entryExitRef.current = { entry: 0, exit: 0 };
    setVehicleBreakdown({ car: 0, bike: 0, bus: 0, truck: 0 });
    setVehicleBreakdownUnique({ car: 0, bike: 0, bus: 0, truck: 0 });
    setRecentCrossings([]);
    setMetrics({
      fps: 0,
      inferenceMs: 0,
      frameIndex: 0,
      uniqueTracks: 0,
      peopleCount: 0,
      peopleTotalUnique: 0,
      vehicleCount: 0,
      vehicleTotalUnique: 0,
      entryCount: 0,
      exitCount: 0,
      avgSpeedKmh: 0,
      maxSpeedKmh: 0,
      totalCumulative: 0,
      avgConfidence: 0,
    });

    detectingRef.current = true;
    setDetecting(true);
    void runSingleDetectionStep();
  }, [cameraActive, openCamera, runSingleDetectionStep]);

  // Selecting Front Camera or Back Camera immediately releases any active camera and opens the exact requested lens
  const handleSelectFacing = async (nextFacing: CameraFacingMode) => {
    if (isSwitchingRef.current) return;
    const wasDetecting = detectingRef.current;
    facingModeRef.current = nextFacing;
    setFacingMode(nextFacing);
    updateSettings({ selectedCameraId: '' });
    await openCamera({
      facing: nextFacing,
      deviceId: '',
      preserveDetection: wasDetecting,
    });
  };

  // Switch Camera button toggles cleanly between built-in Front Camera and external USB / rear Back Camera
  const handleSwitchCamera = async () => {
    if (isSwitchingRef.current) return;
    const wasDetecting = detectingRef.current;
    const currentDevices = await loadCameraDevices();

    // If 2+ physical cameras exist, switch to the next distinct hardware camera directly
    if (currentDevices.length > 1) {
      const targetSlot = facingModeRef.current === 'environment' ? 'front' : 'back';
      const preferredOpposite = currentDevices.find(
        (d) =>
          d.assignedSlot === targetSlot &&
          d.device.deviceId &&
          d.device.deviceId !== activeDeviceIdRef.current,
      );
      const currentIdx = currentDevices.findIndex(
        (d) =>
          d.device.deviceId ===
          (activeDeviceIdRef.current || settingsRef.current.selectedCameraId),
      );
      const nextDevice =
        preferredOpposite ||
        currentDevices[(Math.max(0, currentIdx) + 1) % currentDevices.length];

      if (
        nextDevice &&
        nextDevice.device.deviceId &&
        nextDevice.device.deviceId !== activeDeviceIdRef.current
      ) {
        const inferredFacing: CameraFacingMode =
          nextDevice.assignedSlot === 'front' ? 'user' : 'environment';
        facingModeRef.current = inferredFacing;
        setFacingMode(inferredFacing);
        updateSettings({ selectedCameraId: nextDevice.device.deviceId });
        await openCamera({
          facing: inferredFacing,
          deviceId: nextDevice.device.deviceId,
          preserveDetection: wasDetecting,
        });
        return;
      }
    }

    // Standard Front <-> Back toggle (handles mobile pre-permission and clean single-camera error)
    const nextFacing: CameraFacingMode = facingModeRef.current === 'user' ? 'environment' : 'user';
    facingModeRef.current = nextFacing;
    setFacingMode(nextFacing);
    updateSettings({ selectedCameraId: '' });
    await openCamera({
      facing: nextFacing,
      deviceId: '',
      preserveDetection: wasDetecting,
    });
  };

  const handleSelectDeviceDropdown = async (deviceId: string) => {
    if (isSwitchingRef.current) return;
    const wasDetecting = detectingRef.current;
    updateSettings({ selectedCameraId: deviceId });

    if (deviceId) {
      const chosen = devices.find((d) => d.device.deviceId === deviceId);
      const inferredFacing: CameraFacingMode =
        chosen?.assignedSlot === 'front'
          ? 'user'
          : chosen?.assignedSlot === 'back' || chosen?.assignedSlot === 'extra'
            ? 'environment'
            : facingModeRef.current;
      facingModeRef.current = inferredFacing;
      setFacingMode(inferredFacing);
      await openCamera({
        facing: inferredFacing,
        deviceId,
        preserveDetection: wasDetecting,
      });
    } else {
      await openCamera({
        facing: facingModeRef.current,
        deviceId: '',
        preserveDetection: wasDetecting,
      });
    }
  };

  // Recording elapsed timer
  useEffect(() => {
    if (!isRecording) return;
    setRecordingSec(0);
    const id = window.setInterval(() => {
      setRecordingSec((s) => s + 1);
    }, 1000);
    return () => window.clearInterval(id);
  }, [isRecording]);

  // Capture annotated screenshot (live video + full overlay canvas + HUD stamp)
  const handleCaptureScreenshot = useCallback(() => {
    const vid = videoRef.current;
    if (!vid || !cameraActive || vid.videoWidth === 0 || vid.videoHeight === 0) return;

    const outW = vid.videoWidth;
    const outH = vid.videoHeight;
    const canvas = document.createElement('canvas');
    canvas.width = outW;
    canvas.height = outH;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    try {
      ctx.drawImage(vid, 0, 0, outW, outH);
    } catch {
      setDetectError('Video frame was not ready for screenshot capture. Please try again.');
      return;
    }

    // Composite overlay scaled precisely from the rendered video rect inside overlayCanvas
    const ov = overlayCanvasRef.current;
    if (ov && ov.width > 0 && ov.height > 0 && vid.clientWidth > 0 && vid.clientHeight > 0) {
      const containerW = vid.clientWidth;
      const containerH = vid.clientHeight;
      const vidAspect = outW / Math.max(1, outH);
      const boxAspect = containerW / Math.max(1, containerH);
      let drawW = containerW;
      let drawH = containerH;
      let offsetX = 0;
      let offsetY = 0;
      if (vidAspect > boxAspect) {
        drawW = containerW;
        drawH = containerW / vidAspect;
        offsetY = (containerH - drawH) / 2;
      } else {
        drawH = containerH;
        drawW = containerH * vidAspect;
        offsetX = (containerW - drawW) / 2;
      }
      const scaleX = ov.width / containerW;
      const scaleY = ov.height / containerH;
      const srcX = Math.max(0, Math.min(ov.width - 1, offsetX * scaleX));
      const srcY = Math.max(0, Math.min(ov.height - 1, offsetY * scaleY));
      const srcW = Math.max(1, Math.min(ov.width - srcX, drawW * scaleX));
      const srcH = Math.max(1, Math.min(ov.height - srcY, drawH * scaleY));
      ctx.drawImage(ov, srcX, srcY, srcW, srcH, 0, 0, outW, outH);
    }

    // Subtle timestamp & summary stamp
    const ts = new Date().toLocaleString();
    const stamp = `VisionLab 3D · ${ts} · Objects: ${latestDetectionsRef.current.length} · IN ${entryExitRef.current.entry} / OUT ${entryExitRef.current.exit}`;
    ctx.font = '600 13px "JetBrains Mono", monospace';
    const sw = ctx.measureText(stamp).width;
    ctx.fillStyle = 'rgba(3, 7, 18, 0.8)';
    ctx.fillRect(10, outH - 32, sw + 18, 22);
    ctx.fillStyle = '#67e8f9';
    ctx.fillText(stamp, 19, outH - 17);

    let dataUrl: string;
    try {
      dataUrl = canvas.toDataURL('image/png');
    } catch (err) {
      setDetectError(
        err instanceof Error ? err.message : 'Unable to export screenshot from video frame.',
      );
      return;
    }
    const filename = `visionlab-capture-${new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19)}.png`;

    const a = document.createElement('a');
    a.href = dataUrl;
    a.download = filename;
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);

    setScreenshots((prev) =>
      [
        {
          id: `${Date.now()}`,
          dataUrl,
          filename,
          timestamp: new Date().toLocaleTimeString(),
          objectCount: latestDetectionsRef.current.length,
        },
        ...prev,
      ].slice(0, 8),
    );
  }, [cameraActive]);

  // Record & Export live annotated video with bounding boxes, trails, heatmap, and tracking IDs
  const handleToggleRecording = useCallback(() => {
    if (isRecording) {
      stopLiveRecording();
      return;
    }
    const vid = videoRef.current;
    if (!vid || !cameraActive || vid.videoWidth === 0 || vid.videoHeight === 0) return;

    if (typeof MediaRecorder === 'undefined') {
      setDetectError('Video recording (MediaRecorder) is not supported in this browser.');
      return;
    }

    const outW = Math.min(1280, vid.videoWidth);
    const outH = Math.round((vid.videoHeight / vid.videoWidth) * outW);
    if (!recordCanvasRef.current) {
      recordCanvasRef.current = document.createElement('canvas');
    }
    const recCanvas = recordCanvasRef.current;
    recCanvas.width = outW;
    recCanvas.height = outH;
    const recCtx = recCanvas.getContext('2d');
    if (!recCtx) return;

    const mimeCandidates = ['video/webm;codecs=vp9', 'video/webm;codecs=vp8', 'video/webm'];
    const mimeType =
      typeof MediaRecorder.isTypeSupported === 'function'
        ? mimeCandidates.find((m) => MediaRecorder.isTypeSupported(m)) || ''
        : '';

    let stream: MediaStream;
    let recorder: MediaRecorder;
    try {
      if (typeof recCanvas.captureStream !== 'function') {
        throw new Error('Canvas stream capture is not supported in this browser.');
      }
      stream = recCanvas.captureStream(15);
      recorder = mimeType
        ? new MediaRecorder(stream, { mimeType, videoBitsPerSecond: 2_200_000 })
        : new MediaRecorder(stream);

      recordedChunksRef.current = [];
      recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) recordedChunksRef.current.push(ev.data);
      };
      recorder.onstop = () => {
        stream.getTracks().forEach((t) => t.stop());
        if (!isMountedRef.current) return;
        const blob = new Blob(recordedChunksRef.current, { type: mimeType || 'video/webm' });
        if (blob.size > 0) {
          if (recordedVideoUrlRef.current) URL.revokeObjectURL(recordedVideoUrlRef.current);
          const url = URL.createObjectURL(blob);
          recordedVideoUrlRef.current = url;
          setRecordedVideoUrl(url);

          const a = document.createElement('a');
          a.href = url;
          a.download = `visionlab-live-tracked-${new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19)}.webm`;
          document.body.appendChild(a);
          a.click();
          document.body.removeChild(a);
        }
      };

      mediaRecorderRef.current = recorder;
      recorder.start(400);
      setIsRecording(true);
    } catch (err) {
      setDetectError(
        err instanceof Error
          ? `Unable to start video recording: ${err.message}`
          : 'Unable to start video recording in this browser.',
      );
      setIsRecording(false);
      return;
    }

    const paintComposite = () => {
      const v = videoRef.current;
      const ov = overlayCanvasRef.current;
      if (v && v.readyState >= 2 && v.videoWidth > 0 && v.videoHeight > 0) {
        try {
          recCtx.drawImage(v, 0, 0, outW, outH);
          if (ov && ov.width > 0 && ov.height > 0 && v.clientWidth > 0 && v.clientHeight > 0) {
            const cw = v.clientWidth;
            const ch = v.clientHeight;
            const va = v.videoWidth / Math.max(1, v.videoHeight);
            const ba = cw / Math.max(1, ch);
            let dw = cw;
            let dh = ch;
            let ox = 0;
            let oy = 0;
            if (va > ba) {
              dh = cw / va;
              oy = (ch - dh) / 2;
            } else {
              dw = ch * va;
              ox = (cw - dw) / 2;
            }
            const sx = ov.width / cw;
            const sy = ov.height / ch;
            const srcX = Math.max(0, Math.min(ov.width - 1, ox * sx));
            const srcY = Math.max(0, Math.min(ov.height - 1, oy * sy));
            const srcW = Math.max(1, Math.min(ov.width - srcX, dw * sx));
            const srcH = Math.max(1, Math.min(ov.height - srcY, dh * sy));
            recCtx.drawImage(ov, srcX, srcY, srcW, srcH, 0, 0, outW, outH);
          }
        } catch {
          // Ignore transient draw error if stream track ended mid-frame
        }
      }
      if (mediaRecorderRef.current && mediaRecorderRef.current.state === 'recording') {
        recordRafRef.current = window.requestAnimationFrame(paintComposite);
      }
    };
    recordRafRef.current = window.requestAnimationFrame(paintComposite);
  }, [cameraActive, isRecording, stopLiveRecording]);

  const handleResetHeatmap = () => {
    localTrackerRef.current?.resetHeatmap();
    latestHeatmapRef.current = null;
    drawOverlay(latestDetectionsRef.current, latestTracksRef.current);
  };

  const handleResetLineCounts = () => {
    localTrackerRef.current?.resetLineCounts();
    entryExitRef.current = { entry: 0, exit: 0 };
    setRecentCrossings([]);
    setMetrics((prev) => ({ ...prev, entryCount: 0, exitCount: 0 }));
    drawOverlay(latestDetectionsRef.current, latestTracksRef.current);
  };

  // Cleanup everything on unmount
  useEffect(() => {
    isMountedRef.current = true;
    return () => {
      isMountedRef.current = false;
      streamGenRef.current += 1;
      detectingRef.current = false;
      if (loopTimerRef.current !== null) window.clearTimeout(loopTimerRef.current);
      if (recordRafRef.current !== null) window.cancelAnimationFrame(recordRafRef.current);
      if (mediaRecorderRef.current && mediaRecorderRef.current.state !== 'inactive') {
        try {
          mediaRecorderRef.current.stop();
        } catch {
          // ignore
        }
      }
      if (recordedVideoUrlRef.current) URL.revokeObjectURL(recordedVideoUrlRef.current);
      streamRef.current?.getTracks().forEach((t) => t.stop());
      streamRef.current = null;
      const vid = videoRef.current;
      if (vid && vid.srcObject instanceof MediaStream) {
        vid.srcObject.getTracks().forEach((t) => t.stop());
        vid.srcObject = null;
      }
      setLiveStats((prev) => ({ ...prev, isStreaming: false }));
    };
  }, [setLiveStats]);

  const filteredDetections = useMemo(
    () => detections.filter((d) => matchesLiveFilter(d)),
    [detections, filterCategory, filterMinConfidence, matchesLiveFilter, searchQuery],
  );

  const hasActiveFilter =
    filterCategory !== 'all' || searchQuery.trim() !== '' || filterMinConfidence > 0;

  const totalLiveDetected = detections.length;

  const detectionStatusLabel = detecting
    ? detectError
      ? 'Error'
      : emptyFramesStreak >= 3
        ? 'Scanning (No Objects)'
        : `Detecting (${totalLiveDetected})`
    : 'Standby';

  return (
    <div className="space-y-6 pb-10">
      {/* Page Header & Primary Camera/Detection Controls */}
      <header className="flex flex-col justify-between gap-4 lg:flex-row lg:items-end">
        <div>
          <h1 className="font-display text-2xl font-bold text-white sm:text-3xl">
            Live Camera Detection
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Dual-camera real-time object detection &amp;{' '}
            {settings.trackerAlgorithm === 'botsort' ? 'BoT-SORT' : 'ByteTrack'} multi-object tracking.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          {!cameraActive ? (
            <button
              type="button"
              onClick={() => void openCamera()}
              disabled={cameraLoading}
              className="inline-flex cursor-pointer items-center gap-2 rounded-xl border border-cyan-400/40 bg-cyan-500/15 px-4 py-2.5 text-xs font-semibold text-cyan-200 transition-colors hover:bg-cyan-500/25 disabled:opacity-60 whitespace-nowrap"
            >
              <Camera className="h-4 w-4" />
              <span>{cameraLoading ? 'Opening Camera...' : 'Open Camera'}</span>
            </button>
          ) : (
            <button
              type="button"
              onClick={() => void stopCamera()}
              className="inline-flex cursor-pointer items-center gap-2 rounded-xl border border-rose-500/40 bg-rose-500/15 px-4 py-2.5 text-xs font-semibold text-rose-200 transition-colors hover:bg-rose-500/25 whitespace-nowrap"
            >
              <CameraOff className="h-4 w-4" />
              <span>Close Camera</span>
            </button>
          )}

          <button
            type="button"
            onClick={() => void handleSwitchCamera()}
            disabled={cameraLoading}
            className="inline-flex cursor-pointer items-center gap-2 rounded-xl border border-blue-400/40 bg-blue-500/15 px-4 py-2.5 text-xs font-semibold text-blue-200 transition-colors hover:bg-blue-500/25 disabled:opacity-50 whitespace-nowrap"
          >
            <SwitchCamera className="h-4 w-4" />
            <span>Switch Camera</span>
          </button>

          {!detecting ? (
            <button
              type="button"
              onClick={() => void startDetection()}
              disabled={cameraLoading || modelStatus === 'loading'}
              className="inline-flex cursor-pointer items-center gap-2 rounded-xl bg-cyan-400 px-5 py-2.5 text-xs font-bold text-slate-950 transition-colors hover:bg-cyan-300 disabled:opacity-60 whitespace-nowrap"
            >
              <Play className="h-4 w-4" />
              <span>
                {modelStatus === 'loading' ? 'Loading Model...' : 'Start Detection'}
              </span>
            </button>
          ) : (
            <button
              type="button"
              onClick={() => void stopDetection(true)}
              className="inline-flex cursor-pointer items-center gap-2 rounded-xl border border-amber-400/40 bg-amber-500/15 px-5 py-2.5 text-xs font-semibold text-amber-200 transition-colors hover:bg-amber-500/25 whitespace-nowrap"
            >
              <Square className="h-4 w-4" />
              <span>Stop Detection</span>
            </button>
          )}
        </div>
      </header>

      {/* Camera Selection Bar + Real System Status Telemetry */}
      <section className="lab-panel flex flex-col justify-between gap-4 rounded-2xl p-4 xl:flex-row xl:items-center">
        {/* Dual Camera Controls: Front / Back Selector + Enumerated Device Dropdown */}
        <div className="flex flex-wrap items-center gap-3">
          <div
            role="group"
            aria-label="Camera lens facing selector"
            className="flex items-center rounded-xl border border-slate-800 bg-[#030712] p-1 text-xs"
          >
            <button
              type="button"
              onClick={() => void handleSelectFacing('user')}
              disabled={cameraLoading}
              className={`cursor-pointer rounded-lg px-3 py-1.5 font-medium transition-colors whitespace-nowrap ${
                facingMode === 'user'
                  ? 'bg-cyan-500/20 text-cyan-200'
                  : 'text-slate-400 hover:text-white'
              }`}
            >
              Front Camera
            </button>
            <button
              type="button"
              onClick={() => void handleSelectFacing('environment')}
              disabled={cameraLoading}
              className={`cursor-pointer rounded-lg px-3 py-1.5 font-medium transition-colors whitespace-nowrap ${
                facingMode === 'environment'
                  ? 'bg-cyan-500/20 text-cyan-200'
                  : 'text-slate-400 hover:text-white'
              }`}
            >
              Back Camera
            </button>
          </div>

          <select
            aria-label="Select camera hardware device"
            value={settings.selectedCameraId || (cameraActive ? activeDeviceId : '')}
            onChange={(e) => void handleSelectDeviceDropdown(e.target.value)}
            disabled={cameraLoading}
            className="min-w-[210px] rounded-xl border border-slate-700 bg-[#030712] px-3 py-2 text-xs text-slate-200 focus:border-cyan-400 focus:outline-none disabled:opacity-50"
          >
            <option value="">
              Auto ({facingMode === 'environment' ? 'Back / External' : 'Front / Built-in'})
            </option>
            {devices.map((item, idx) => (
              <option
                key={item.device.deviceId || `cam-${idx}`}
                value={item.device.deviceId}
                disabled={!item.device.deviceId}
              >
                {item.displayLabel}
              </option>
            ))}
          </select>

          <button
            type="button"
            onClick={() => void handleRefreshCameras()}
            disabled={devicesRefreshing || cameraLoading}
            title="Scan for newly connected USB or mobile cameras"
            className="inline-flex cursor-pointer items-center gap-1.5 rounded-xl border border-slate-700 bg-[#030712] px-3 py-2 text-xs font-medium text-slate-300 transition-colors hover:border-cyan-400/50 hover:text-white disabled:opacity-50 whitespace-nowrap"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${devicesRefreshing ? 'animate-spin text-cyan-300' : ''}`} />
            <span>Refresh Cameras</span>
          </button>
        </div>

        {/* Clean Unboxed Status Readouts: Permission · Backend · YOLO Model · Detection */}
        <div className="flex flex-wrap items-center gap-x-4 gap-y-2 text-xs">
          <div>
            <span className="text-slate-500">Permission: </span>
            <span
              className={`font-medium capitalize ${
                permissionStatus === 'granted'
                  ? 'text-emerald-400'
                  : permissionStatus === 'denied'
                    ? 'text-rose-400'
                    : 'text-slate-300'
              }`}
            >
              {permissionStatus === 'unknown' ? (cameraActive ? 'Granted' : 'Prompt') : permissionStatus}
            </span>
          </div>
          <span aria-hidden="true" className="text-slate-700">·</span>
          <div>
            <span className="text-slate-500">Backend: </span>
            <span className={health.connected ? 'font-medium text-emerald-400' : 'font-medium text-rose-400'}>
              {activeEngine === 'fastapi'
                ? health.connected
                  ? 'FastAPI Connected'
                  : 'FastAPI Offline'
                : 'Built-in Neural Ready'}
            </span>
          </div>
          <span aria-hidden="true" className="text-slate-700">·</span>
          <div>
            <span className="text-slate-500">Model: </span>
            <span
              className={`font-mono-tabular font-medium ${
                modelStatus === 'ready'
                  ? 'text-cyan-300'
                  : modelStatus === 'error'
                    ? 'text-rose-400'
                    : 'text-amber-300'
              }`}
            >
              {modelStatus === 'loading'
                ? 'Loading...'
                : modelStatusDetail || settings.yoloModel}
            </span>
          </div>
          <span aria-hidden="true" className="text-slate-700">·</span>
          <div>
            <span className="text-slate-500">Detection: </span>
            <span
              className={`font-medium ${
                detectError
                  ? 'text-rose-400'
                  : detecting
                    ? 'text-emerald-400'
                    : 'text-slate-300'
              }`}
            >
              {detectionStatusLabel}
            </span>
          </div>
        </div>
      </section>

      {/* Single Camera Info Notice */}
      {singleCameraNotice && (
        <div className="flex items-center gap-2.5 rounded-xl border border-blue-500/25 bg-blue-950/20 px-4 py-2.5 text-xs text-blue-200">
          <Info className="h-4 w-4 shrink-0 text-blue-400" />
          <span>{singleCameraNotice}</span>
        </div>
      )}

      {/* Main Split: 3D Holographic Scanner Viewport + Live Analytics Sidebar */}
      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        {/* Left: Futuristic Holographic 3D Scanning Frame */}
        <div className="space-y-4 xl:col-span-8">
          <div
            className="relative overflow-hidden rounded-2xl border border-cyan-400/30 bg-[#030712] p-3 shadow-[0_24px_60px_-20px_rgba(6,182,212,0.28)]"
            style={{
              transform: 'perspective(1200px) rotateX(1deg)',
            }}
          >
            <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2 px-1 text-xs text-slate-400">
              <div className="flex flex-wrap items-center gap-2 font-mono-tabular">
                <span className="text-cyan-300">
                  {facingMode === 'environment' ? 'Back / External Camera' : 'Front Camera'}
                </span>
                {activeDeviceLabel && (
                  <>
                    <span aria-hidden="true">·</span>
                    <span className="max-w-[180px] truncate text-slate-300">
                      {activeDeviceLabel}
                    </span>
                  </>
                )}
                <span aria-hidden="true">·</span>
                <span>Conf &ge; {Math.round(settings.confidenceThreshold * 100)}%</span>
              </div>

              <div className="flex flex-wrap items-center gap-2.5">
                <button
                  type="button"
                  onClick={() =>
                    updateSettings({ showBoundingBoxes: !settings.showBoundingBoxes })
                  }
                  className="inline-flex cursor-pointer items-center gap-1 text-xs text-slate-300 hover:text-cyan-300"
                >
                  {settings.showBoundingBoxes ? (
                    <Eye className="h-3.5 w-3.5 text-cyan-400" />
                  ) : (
                    <EyeOff className="h-3.5 w-3.5 text-slate-500" />
                  )}
                  <span>Boxes</span>
                </button>
                <button
                  type="button"
                  onClick={() => updateSettings({ showTrajectories: !settings.showTrajectories })}
                  className={`inline-flex cursor-pointer items-center gap-1 text-xs ${
                    settings.showTrajectories ? 'text-cyan-300' : 'text-slate-500 hover:text-slate-300'
                  }`}
                >
                  <span>Trails</span>
                </button>
                <button
                  type="button"
                  onClick={() => updateSettings({ showHeatmap: !settings.showHeatmap })}
                  className={`inline-flex cursor-pointer items-center gap-1 text-xs ${
                    settings.showHeatmap ? 'text-amber-300' : 'text-slate-500 hover:text-slate-300'
                  }`}
                >
                  <Flame className="h-3.5 w-3.5" />
                  <span>Heatmap</span>
                </button>
                <button
                  type="button"
                  onClick={() =>
                    updateSettings({
                      countingLine: {
                        ...settings.countingLine,
                        enabled: !settings.countingLine.enabled,
                      },
                    })
                  }
                  className={`inline-flex cursor-pointer items-center gap-1 text-xs ${
                    settings.countingLine.enabled
                      ? 'text-emerald-300'
                      : 'text-slate-500 hover:text-slate-300'
                  }`}
                >
                  <GitCommitHorizontal className="h-3.5 w-3.5" />
                  <span>Gate Line</span>
                </button>
                <button
                  type="button"
                  onClick={() =>
                    updateSettings({
                      speedCalibration: {
                        ...settings.speedCalibration,
                        enabled: !settings.speedCalibration.enabled,
                      },
                    })
                  }
                  className={`inline-flex cursor-pointer items-center gap-1 text-xs ${
                    settings.speedCalibration.enabled
                      ? 'text-violet-300'
                      : 'text-slate-500 hover:text-slate-300'
                  }`}
                >
                  <Gauge className="h-3.5 w-3.5" />
                  <span>Speed</span>
                </button>
                <span className="font-mono-tabular text-cyan-300">
                  {detecting ? `${metrics.fps.toFixed(1)} FPS` : 'Standby'}
                </span>
              </div>
            </div>

            {/* Video Preview + Pixel-Locked Canvas Overlay + Holographic Reticles */}
            <div className="relative aspect-video w-full overflow-hidden rounded-xl border border-cyan-500/25 bg-[#02050e]">
              <video
                ref={videoRef}
                playsInline
                muted
                className={`h-full w-full object-contain ${cameraActive ? 'opacity-100' : 'opacity-0'}`}
              />

              <canvas
                ref={overlayCanvasRef}
                className="pointer-events-none absolute inset-0 h-full w-full"
              />

              {/* Recording indicator */}
              {isRecording && (
                <div className="pointer-events-none absolute left-4 top-4 flex items-center gap-2 rounded-lg border border-rose-500/50 bg-rose-950/80 px-2.5 py-1 font-mono-tabular text-[11px] font-semibold text-rose-200">
                  <span className="h-2 w-2 animate-pulse rounded-full bg-rose-500" />
                  <span>REC {String(Math.floor(recordingSec / 60)).padStart(2, '0')}:{String(recordingSec % 60).padStart(2, '0')}</span>
                </div>
              )}

              {/* Holographic corner brackets */}
              <div className="pointer-events-none absolute inset-3">
                <span className="absolute left-0 top-0 h-7 w-7 border-l-2 border-t-2 border-cyan-400/90" />
                <span className="absolute right-0 top-0 h-7 w-7 border-r-2 border-t-2 border-cyan-400/90" />
                <span className="absolute bottom-0 left-0 h-7 w-7 border-b-2 border-l-2 border-cyan-400/90" />
                <span className="absolute bottom-0 right-0 h-7 w-7 border-b-2 border-r-2 border-cyan-400/90" />
              </div>

              {/* Animated scanner sweep when camera is active */}
              {cameraActive && (
                <div
                  aria-hidden="true"
                  className="scanner-beam pointer-events-none absolute inset-x-0 top-0 h-14 bg-gradient-to-b from-transparent via-cyan-400/20 to-cyan-300/60"
                  style={{ borderBottom: '1px solid rgba(34, 211, 238, 0.85)' }}
                />
              )}

              {/* Standby prompt before camera starts */}
              {!cameraActive && (
                <div className="lab-grid-bg absolute inset-0 flex flex-col items-center justify-center p-6 text-center">
                  <div className="flex h-14 w-14 items-center justify-center rounded-2xl border border-cyan-500/30 bg-cyan-500/10 text-cyan-300">
                    <Camera className="h-7 w-7" />
                  </div>
                  <h2 className="mt-4 font-display text-lg font-bold text-white">
                    Optical Scanner Standby
                  </h2>
                  <p className="mt-1.5 max-w-md text-xs leading-relaxed text-slate-400">
                    Click Start Detection to open your camera and begin real-time AI object detection and tracking with bounding boxes, confidence scores, movement trails, and counting analytics.
                  </p>
                  <div className="mt-5 flex flex-wrap items-center justify-center gap-3">
                    <button
                      type="button"
                      onClick={() => void startDetection()}
                      disabled={cameraLoading}
                      className="inline-flex cursor-pointer items-center gap-2 rounded-xl bg-cyan-400 px-5 py-2.5 text-xs font-bold text-slate-950 transition-colors hover:bg-cyan-300"
                    >
                      <Play className="h-4 w-4" />
                      <span>Start Detection</span>
                    </button>
                    <button
                      type="button"
                      onClick={() => void openCamera()}
                      disabled={cameraLoading}
                      className="inline-flex cursor-pointer items-center gap-2 rounded-xl border border-cyan-400/40 px-4 py-2.5 text-xs font-semibold text-cyan-200 hover:bg-cyan-500/15"
                    >
                      <Camera className="h-4 w-4" />
                      <span>Preview Camera Only</span>
                    </button>
                  </div>
                </div>
              )}
            </div>

            {/* Viewport Tools Bar: Screenshot, Annotated Video Recording, Gate Line & Heatmap Reset */}
            <div className="mt-3 flex flex-wrap items-center justify-between gap-2.5 px-1">
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={handleCaptureScreenshot}
                  disabled={!cameraActive}
                  className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-cyan-500/35 bg-cyan-500/10 px-3 py-1.5 text-xs font-medium text-cyan-200 transition-colors hover:bg-cyan-500/20 disabled:opacity-45"
                >
                  <Camera className="h-3.5 w-3.5" />
                  <span>Capture Screenshot</span>
                </button>

                <button
                  type="button"
                  onClick={handleToggleRecording}
                  disabled={!cameraActive}
                  className={`inline-flex cursor-pointer items-center gap-1.5 rounded-lg border px-3 py-1.5 text-xs font-medium transition-colors disabled:opacity-45 ${
                    isRecording
                      ? 'border-rose-500/50 bg-rose-500/20 text-rose-200 hover:bg-rose-500/30'
                      : 'border-violet-400/35 bg-violet-500/10 text-violet-200 hover:bg-violet-500/20'
                  }`}
                >
                  <Video className="h-3.5 w-3.5" />
                  <span>{isRecording ? 'Stop & Save Video' : 'Record Tracked Video'}</span>
                </button>

                {recordedVideoUrl && !isRecording && (
                  <a
                    href={recordedVideoUrl}
                    download={`visionlab-live-tracked.webm`}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-500/35 bg-emerald-500/10 px-3 py-1.5 text-xs font-medium text-emerald-200 hover:bg-emerald-500/20"
                  >
                    <Download className="h-3.5 w-3.5" />
                    <span>Last Clip</span>
                  </a>
                )}
              </div>

              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={() => setShowGateControls((v) => !v)}
                  className={`inline-flex cursor-pointer items-center gap-1.5 rounded-lg border px-2.5 py-1.5 text-xs font-medium transition-colors ${
                    showGateControls
                      ? 'border-cyan-400/50 bg-cyan-500/15 text-cyan-200'
                      : 'border-slate-700 bg-[#050b18] text-slate-300 hover:text-white'
                  }`}
                >
                  <SlidersHorizontal className="h-3.5 w-3.5" />
                  <span>Counting Line</span>
                </button>

                {settings.showHeatmap && (
                  <button
                    type="button"
                    onClick={handleResetHeatmap}
                    className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-amber-500/35 bg-amber-500/10 px-2.5 py-1.5 text-xs font-medium text-amber-200 hover:bg-amber-500/20"
                  >
                    <RotateCcw className="h-3 w-3" />
                    <span>Reset Heatmap</span>
                  </button>
                )}
              </div>
            </div>

            {/* Collapsible Virtual Counting Line Calibration Controls */}
            {showGateControls && (
              <div className="mt-3 flex flex-wrap items-center gap-4 rounded-xl border border-cyan-500/25 bg-[#050d1e] px-3.5 py-3 text-xs">
                <label className="inline-flex cursor-pointer items-center gap-2 text-slate-200">
                  <input
                    type="checkbox"
                    checked={settings.countingLine.enabled}
                    onChange={(e) =>
                      updateSettings({
                        countingLine: { ...settings.countingLine, enabled: e.target.checked },
                      })
                    }
                    className="accent-cyan-400"
                  />
                  <span>Virtual Gate Active</span>
                </label>

                <div className="flex items-center rounded-lg border border-slate-700 bg-[#030712] p-0.5">
                  {(['horizontal', 'vertical'] as const).map((orient) => (
                    <button
                      key={orient}
                      type="button"
                      onClick={() =>
                        updateSettings({
                          countingLine: { ...settings.countingLine, orientation: orient },
                        })
                      }
                      className={`cursor-pointer rounded-md px-2.5 py-1 capitalize ${
                        settings.countingLine.orientation === orient
                          ? 'bg-cyan-500/20 text-cyan-200'
                          : 'text-slate-400 hover:text-white'
                      }`}
                    >
                      {orient}
                    </button>
                  ))}
                </div>

                <div className="flex items-center gap-2">
                  <span className="text-slate-400">Position</span>
                  <input
                    type="range"
                    min={0.15}
                    max={0.85}
                    step={0.02}
                    value={settings.countingLine.position}
                    onChange={(e) =>
                      updateSettings({
                        countingLine: {
                          ...settings.countingLine,
                          position: parseFloat(e.target.value),
                        },
                      })
                    }
                    className="w-24 accent-cyan-400"
                  />
                  <span className="font-mono-tabular text-cyan-300">
                    {Math.round(settings.countingLine.position * 100)}%
                  </span>
                </div>

                <button
                  type="button"
                  onClick={() =>
                    updateSettings({
                      countingLine: {
                        ...settings.countingLine,
                        invertDirection: !settings.countingLine.invertDirection,
                      },
                    })
                  }
                  className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-slate-700 px-2.5 py-1 text-slate-300 hover:border-cyan-400/50 hover:text-white"
                >
                  <ArrowDownUp className="h-3.5 w-3.5" />
                  <span>Flip IN/OUT</span>
                </button>

                <button
                  type="button"
                  onClick={handleResetLineCounts}
                  className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-slate-700 px-2.5 py-1 text-slate-300 hover:border-rose-400/40 hover:text-rose-200"
                >
                  <RotateCcw className="h-3 w-3" />
                  <span>Reset Counts</span>
                </button>
              </div>
            )}

            {/* Empty detection feedback after several frames */}
            {detecting && !detectError && emptyFramesStreak >= 5 && (
              <div className="mt-3 flex items-center justify-between gap-3 rounded-xl border border-slate-700/80 bg-[#050d1e] px-4 py-2.5 text-xs text-slate-300">
                <span>
                  No objects detected above {Math.round(settings.confidenceThreshold * 100)}% confidence in the current view. Aim the camera at a person, vehicle, chair, bottle, or phone, or lower the threshold.
                </span>
                {settings.confidenceThreshold > 0.25 && (
                  <button
                    type="button"
                    onClick={() => updateSettings({ confidenceThreshold: 0.25 })}
                    className="shrink-0 cursor-pointer rounded-lg border border-cyan-500/40 bg-cyan-500/10 px-2.5 py-1 font-medium text-cyan-200 hover:bg-cyan-500/20"
                  >
                    Set 25%
                  </button>
                )}
              </div>
            )}

            {/* Camera Error Banner */}
            {cameraError && (
              <div className="mt-3 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-rose-500/35 bg-rose-950/30 px-4 py-3 text-xs text-rose-200">
                <div className="flex items-start gap-2.5">
                  <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
                  <span>{cameraError}</span>
                </div>
                {facingMode === 'environment' && (
                  <button
                    type="button"
                    onClick={() => void handleSelectFacing('user')}
                    disabled={cameraLoading}
                    className="shrink-0 cursor-pointer rounded-lg border border-rose-400/40 bg-rose-500/15 px-3 py-1.5 text-xs font-semibold text-rose-100 hover:bg-rose-500/25"
                  >
                    Use Front Camera
                  </button>
                )}
              </div>
            )}

            {/* Detection / Backend Error Banner */}
            {(detectError || (!health.connected && activeEngine === 'fastapi')) && (
              <div className="mt-3 flex flex-col justify-between gap-3 rounded-xl border border-amber-500/30 bg-amber-950/20 px-4 py-3 sm:flex-row sm:items-center">
                <div className="flex items-start gap-2.5 text-xs text-amber-100">
                  <Server className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
                  <span>
                    {detectError ||
                      `Python FastAPI backend (${settings.backendUrl}/detect) is unreachable. Start FastAPI or switch to Built-in Neural Engine.`}
                  </span>
                </div>
                <div className="flex shrink-0 items-center gap-2">
                  {activeEngine === 'fastapi' && (
                    <button
                      type="button"
                      onClick={() => {
                        updateSettings({ inferenceEngine: 'builtin' });
                        setDetectError(null);
                      }}
                      className="cursor-pointer rounded-lg bg-cyan-400/20 px-3 py-1.5 text-xs font-semibold text-cyan-200 hover:bg-cyan-400/30"
                    >
                      Use Built-in Engine
                    </button>
                  )}
                  <button
                    type="button"
                    onClick={() => void refreshHealth()}
                    className="inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-amber-400/30 px-3 py-1.5 text-xs text-amber-100 hover:bg-amber-500/15"
                  >
                    <RefreshCw className="h-3.5 w-3.5" />
                    <span>Retry</span>
                  </button>
                  <button
                    type="button"
                    onClick={() => setSetupModalOpen(true)}
                    className="cursor-pointer rounded-lg border border-amber-400/30 px-3 py-1.5 text-xs font-semibold text-amber-100 hover:bg-amber-400/20"
                  >
                    FastAPI Guide
                  </button>
                </div>
              </div>
            )}
          </div>

          {/* Captured Screenshots Strip */}
          {screenshots.length > 0 && (
            <div className="lab-panel rounded-2xl p-4">
              <div className="flex items-center justify-between">
                <h2 className="font-display text-sm font-bold text-white">
                  Captured Detection Screenshots ({screenshots.length})
                </h2>
                <button
                  type="button"
                  onClick={() => setScreenshots([])}
                  className="cursor-pointer text-xs text-slate-400 hover:text-rose-300"
                >
                  Clear Strip
                </button>
              </div>
              <div className="mt-3 grid grid-cols-2 gap-3 sm:grid-cols-4">
                {screenshots.map((shot) => (
                  <a
                    key={shot.id}
                    href={shot.dataUrl}
                    download={shot.filename}
                    className="group overflow-hidden rounded-xl border border-slate-800 bg-[#030712] transition-colors hover:border-cyan-400/50"
                  >
                    <img
                      src={shot.dataUrl}
                      alt={`Detection capture at ${shot.timestamp}`}
                      className="aspect-video w-full object-cover"
                    />
                    <div className="flex items-center justify-between px-2 py-1.5 font-mono-tabular text-[10px] text-slate-400">
                      <span>{shot.timestamp}</span>
                      <span className="text-cyan-300">{shot.objectCount} obj</span>
                    </div>
                  </a>
                ))}
              </div>
            </div>
          )}

          {/* Smart Detection Alerts & Gate Crossing Log */}
          <div className="lab-panel rounded-2xl p-4">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                {settings.alertSettings.enabled ? (
                  <Bell className="h-4 w-4 text-amber-300" />
                ) : (
                  <BellOff className="h-4 w-4 text-slate-500" />
                )}
                <h2 className="font-display text-sm font-bold text-white">
                  Smart Detection Alerts
                </h2>
                <span className="font-mono-tabular text-xs text-slate-400">
                  ({liveAlerts.length})
                </span>
              </div>

              <div className="flex items-center gap-2 text-xs">
                <button
                  type="button"
                  onClick={() =>
                    updateSettings({
                      alertSettings: {
                        ...settings.alertSettings,
                        soundEnabled: !settings.alertSettings.soundEnabled,
                      },
                    })
                  }
                  className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-slate-700 px-2 py-1 text-slate-300 hover:text-white"
                  title="Toggle audio ping on alert"
                >
                  {settings.alertSettings.soundEnabled ? (
                    <Volume2 className="h-3.5 w-3.5 text-cyan-300" />
                  ) : (
                    <VolumeX className="h-3.5 w-3.5 text-slate-500" />
                  )}
                  <span>Sound</span>
                </button>

                <button
                  type="button"
                  onClick={() =>
                    updateSettings({
                      alertSettings: {
                        ...settings.alertSettings,
                        enabled: !settings.alertSettings.enabled,
                      },
                    })
                  }
                  className={`cursor-pointer rounded-lg border px-2 py-1 font-medium ${
                    settings.alertSettings.enabled
                      ? 'border-amber-400/40 bg-amber-500/15 text-amber-200'
                      : 'border-slate-700 text-slate-400'
                  }`}
                >
                  {settings.alertSettings.enabled ? 'Alerts On' : 'Alerts Off'}
                </button>

                <button
                  type="button"
                  onClick={() => setActivePage('settings')}
                  className="cursor-pointer rounded-lg border border-slate-700 px-2 py-1 text-cyan-300 hover:border-cyan-400/40"
                >
                  Rules
                </button>

                {liveAlerts.length > 0 && (
                  <button
                    type="button"
                    onClick={() => setLiveAlerts([])}
                    className="inline-flex cursor-pointer items-center gap-1 rounded-lg border border-slate-700 px-2 py-1 text-slate-400 hover:text-rose-300"
                  >
                    <Trash2 className="h-3 w-3" />
                  </button>
                )}
              </div>
            </div>

            <div className="mt-3 max-h-40 space-y-1.5 overflow-y-auto pr-1">
              {liveAlerts.length === 0 ? (
                <p className="py-3 text-center text-xs text-slate-500">
                  Watching categories:{' '}
                  <span className="capitalize text-slate-300">
                    {settings.alertSettings.watchCategories.join(', ') || 'None'}
                  </span>
                  {settings.alertSettings.triggerOnLineCrossing ? ' + virtual gate crossings' : ''}.
                  Real alerts appear here immediately when matched.
                </p>
              ) : (
                liveAlerts.map((al) => (
                  <div
                    key={al.id}
                    className={`flex items-center justify-between gap-2 rounded-lg border px-3 py-2 text-xs ${
                      al.severity === 'critical'
                        ? 'border-rose-500/40 bg-rose-950/30 text-rose-200'
                        : al.severity === 'warning'
                          ? 'border-amber-500/35 bg-amber-950/25 text-amber-100'
                          : 'border-cyan-500/30 bg-cyan-950/20 text-cyan-100'
                    }`}
                  >
                    <div className="flex min-w-0 items-center gap-2">
                      <AlertTriangle className="h-3.5 w-3.5 shrink-0" />
                      <span className="truncate">{al.message}</span>
                    </div>
                    <span className="shrink-0 font-mono-tabular text-[11px] opacity-75">
                      {new Date(al.timestamp).toLocaleTimeString()}
                    </span>
                  </div>
                ))
              )}
            </div>
          </div>
        </div>

        {/* Right: Auto-Updating Live Analytics, Vehicle Breakdown, Search/Filter & Active Targets */}
        <div className="space-y-4 xl:col-span-4">
          <div className="lab-panel rounded-2xl p-5">
            <div className="flex items-center justify-between">
              <h2 className="font-display text-base font-bold text-white">Live Analytics</h2>
              <button
                type="button"
                onClick={() => setActivePage('tracking')}
                className="inline-flex cursor-pointer items-center gap-1.5 text-xs font-medium text-cyan-300 hover:text-cyan-200"
              >
                <Radio className="h-3.5 w-3.5" />
                <span>3D Arena</span>
              </button>
            </div>

            <div className="mt-4 grid grid-cols-2 gap-3">
              {/* People Counting (Current + Total Unique) */}
              <div className="rounded-xl border border-slate-800 bg-[#030712] p-3">
                <div className="text-xs text-slate-400">People Count</div>
                <div className="mt-1 font-mono-tabular text-2xl font-bold text-cyan-300">
                  {metrics.peopleCount}
                </div>
                <div className="mt-0.5 font-mono-tabular text-[11px] text-slate-500">
                  Total unique: {metrics.peopleTotalUnique}
                </div>
              </div>

              {/* Vehicle Counting (Current + Total Unique) */}
              <div className="rounded-xl border border-slate-800 bg-[#030712] p-3">
                <div className="text-xs text-slate-400">Vehicles Count</div>
                <div className="mt-1 font-mono-tabular text-2xl font-bold text-blue-300">
                  {metrics.vehicleCount}
                </div>
                <div className="mt-0.5 font-mono-tabular text-[11px] text-slate-500">
                  Total unique: {metrics.vehicleTotalUnique}
                </div>
              </div>

              {/* Entry / Exit Gate Counting */}
              <div className="rounded-xl border border-slate-800 bg-[#030712] p-3">
                <div className="text-xs text-slate-400">Entry / Exit Line</div>
                <div className="mt-1 font-mono-tabular text-lg font-bold">
                  <span className="text-emerald-400">{metrics.entryCount} IN</span>
                  <span className="mx-1.5 text-slate-600">/</span>
                  <span className="text-rose-400">{metrics.exitCount} OUT</span>
                </div>
                <div className="mt-0.5 font-mono-tabular text-[11px] text-slate-500">
                  {settings.countingLine.enabled ? 'Gate active' : 'Gate paused'}
                </div>
              </div>

              {/* Estimated Speed (explicitly labeled Approx unless calibrated) */}
              <div className="rounded-xl border border-slate-800 bg-[#030712] p-3">
                <div className="text-xs text-slate-400">
                  Speed {settings.speedCalibration.calibrated ? '(Cal.)' : '(Approx)'}
                </div>
                <div className="mt-1 font-mono-tabular text-lg font-bold text-violet-300">
                  {metrics.avgSpeedKmh > 0
                    ? settings.speedCalibration.unit === 'm/s'
                      ? `${(metrics.avgSpeedKmh / 3.6).toFixed(1)} m/s`
                      : `${metrics.avgSpeedKmh.toFixed(1)} km/h`
                    : '0.0'}
                </div>
                <div className="mt-0.5 font-mono-tabular text-[11px] text-slate-500">
                  Peak: {metrics.maxSpeedKmh.toFixed(1)} km/h
                  {!settings.speedCalibration.calibrated ? ' ~approx' : ''}
                </div>
              </div>

              {/* Detected Objects & Tracked IDs */}
              <div className="rounded-xl border border-slate-800 bg-[#030712] p-3">
                <div className="text-xs text-slate-400">Live / Total Det.</div>
                <div className="mt-1 font-mono-tabular text-lg font-bold text-white">
                  {totalLiveDetected}{' '}
                  <span className="text-xs font-normal text-slate-500">
                    / {metrics.totalCumulative}
                  </span>
                </div>
                <div className="mt-0.5 font-mono-tabular text-[11px] text-slate-500">
                  IDs: {metrics.uniqueTracks} ({settings.trackerAlgorithm === 'botsort' ? 'BoT-SORT' : 'ByteTrack'})
                </div>
              </div>

              {/* Confidence & Latency */}
              <div className="rounded-xl border border-slate-800 bg-[#030712] p-3">
                <div className="text-xs text-slate-400">Confidence / ms</div>
                <div className="mt-1 font-mono-tabular text-lg font-bold text-emerald-300">
                  {metrics.avgConfidence > 0
                    ? `${(metrics.avgConfidence * 100).toFixed(1)}%`
                    : '0.0%'}
                </div>
                <div className="mt-0.5 font-mono-tabular text-[11px] text-slate-500">
                  {metrics.inferenceMs > 0 ? `${metrics.inferenceMs.toFixed(0)} ms` : '0 ms'} · F{metrics.frameIndex}
                </div>
              </div>
            </div>

            {/* Category-Wise Vehicle Statistics */}
            <div className="mt-4 border-t border-slate-800/80 pt-3.5">
              <div className="flex items-center justify-between text-xs font-medium text-slate-300">
                <span>Vehicle Breakdown (Live / Unique)</span>
              </div>
              <div className="mt-2 grid grid-cols-4 gap-2 text-center font-mono-tabular">
                {(
                  [
                    { key: 'car', label: 'Cars', color: '#3b82f6' },
                    { key: 'bike', label: 'Bikes', color: '#06b6d4' },
                    { key: 'bus', label: 'Buses', color: '#f59e0b' },
                    { key: 'truck', label: 'Trucks', color: '#8b5cf6' },
                  ] as const
                ).map((v) => (
                  <div
                    key={v.key}
                    className="rounded-lg border border-slate-800 bg-[#030712] px-1.5 py-2"
                  >
                    <div className="text-[10px] text-slate-400">{v.label}</div>
                    <div className="mt-0.5 text-sm font-bold" style={{ color: v.color }}>
                      {vehicleBreakdown[v.key]}
                    </div>
                    <div className="text-[10px] text-slate-500">
                      tot {vehicleBreakdownUnique[v.key]}
                    </div>
                  </div>
                ))}
              </div>
            </div>

            {/* Object Class Counts */}
            <div className="mt-4 border-t border-slate-800/80 pt-3.5">
              <div className="text-xs font-medium text-slate-300">Object Class Counts</div>
              {Object.keys(classCounts).length === 0 ? (
                <p className="mt-2 text-xs text-slate-500">
                  No active predictions yet. Click Start Detection to identify people, vehicles, animals, chairs, bottles, phones, and more.
                </p>
              ) : (
                <div className="mt-2 space-y-1.5">
                  {Object.entries(classCounts).map(([cls, count]) => (
                    <div key={cls} className="flex items-center justify-between text-xs">
                      <span className="capitalize text-slate-300">{cls}</span>
                      <span className="font-mono-tabular font-semibold text-cyan-300">
                        {count}
                      </span>
                    </div>
                  ))}
                </div>
              )}

              {Object.keys(categoryCounts).length > 0 && (
                <div className="mt-2.5 flex flex-wrap gap-x-3 gap-y-1 border-t border-slate-800/60 pt-2 text-[11px] text-slate-400">
                  {Object.entries(categoryCounts).map(([cat, cnt]) => (
                    <span key={cat}>
                      <span className="capitalize">{cat}:</span>{' '}
                      <strong
                        className="font-mono-tabular"
                        style={{ color: getCategoryColor(cat) }}
                      >
                        {cnt}
                      </strong>
                    </span>
                  ))}
                </div>
              )}
            </div>
          </div>

          {/* Object Search & Filter + Live Tracked Targets Feed */}
          <div className="lab-panel rounded-2xl p-5">
            <div className="flex items-center justify-between">
              <h2 className="font-display text-base font-bold text-white">
                Currently Tracked Objects
              </h2>
              {hasActiveFilter && (
                <button
                  type="button"
                  onClick={() => {
                    setFilterCategory('all');
                    setSearchQuery('');
                    setFilterMinConfidence(0);
                  }}
                  className="cursor-pointer text-[11px] text-cyan-300 hover:underline"
                >
                  Reset Filter
                </button>
              )}
            </div>

            {/* Object Search & Filter Bar */}
            <div className="mt-3 space-y-2 rounded-xl border border-slate-800 bg-[#030712] p-2.5">
              <div className="flex items-center gap-2">
                <div className="relative flex-1">
                  <Search className="pointer-events-none absolute left-2.5 top-2 h-3.5 w-3.5 text-slate-500" />
                  <input
                    type="text"
                    value={searchQuery}
                    onChange={(e) => setSearchQuery(e.target.value)}
                    placeholder="Search ID (#3) or class..."
                    className="w-full rounded-lg border border-slate-800 bg-[#060d1f] py-1.5 pl-8 pr-2 text-xs text-slate-200 placeholder-slate-500 focus:border-cyan-400 focus:outline-none"
                  />
                </div>
                <select
                  aria-label="Filter detections by category"
                  value={filterCategory}
                  onChange={(e) => setFilterCategory(e.target.value as TrackingCategoryGroup)}
                  className="rounded-lg border border-slate-800 bg-[#060d1f] px-2 py-1.5 text-xs text-slate-200 focus:border-cyan-400 focus:outline-none"
                >
                  <option value="all">All Types</option>
                  <option value="person">People</option>
                  <option value="car">Cars</option>
                  <option value="bike">Bikes</option>
                  <option value="bus">Buses</option>
                  <option value="truck">Trucks</option>
                  <option value="animal">Animals</option>
                  <option value="other">Other</option>
                </select>
              </div>
              <div className="flex items-center justify-between gap-2 text-[11px] text-slate-400">
                <span>Min Conf: {Math.round(filterMinConfidence * 100)}%</span>
                <input
                  type="range"
                  min={0}
                  max={0.95}
                  step={0.05}
                  value={filterMinConfidence}
                  onChange={(e) => setFilterMinConfidence(parseFloat(e.target.value))}
                  className="w-32 accent-cyan-400"
                />
              </div>
            </div>

            <div className="mt-3 max-h-56 space-y-2 overflow-y-auto pr-1">
              {filteredDetections.length === 0 ? (
                <p className="py-5 text-center text-xs text-slate-500">
                  {detections.length === 0
                    ? 'Awaiting live AI object detections.'
                    : 'No objects match the current search/filter criteria.'}
                </p>
              ) : (
                filteredDetections.map((det, idx) => (
                  <div
                    key={`${det.track_id ?? 'na'}-${det.class_name}-${idx}`}
                    className="flex items-center justify-between gap-2 rounded-lg border border-slate-800/90 bg-[#030712]/90 px-3 py-2 text-xs"
                  >
                    <div className="flex min-w-0 items-center gap-2">
                      <span
                        className="font-mono-tabular font-semibold"
                        style={{ color: getCategoryColor(det.category) }}
                      >
                        {det.track_id !== null ? `#${det.track_id}` : '—'}
                      </span>
                      <span className="truncate capitalize text-slate-200">{det.class_name}</span>
                      {det.crossing_state && (
                        <span
                          className={`rounded px-1.5 py-0.5 font-mono-tabular text-[10px] font-semibold uppercase ${
                            det.crossing_state === 'entry'
                              ? 'bg-emerald-500/15 text-emerald-300'
                              : 'bg-rose-500/15 text-rose-300'
                          }`}
                        >
                          {det.crossing_state === 'entry' ? 'IN' : 'OUT'}
                        </span>
                      )}
                    </div>
                    <div className="flex shrink-0 items-center gap-2 font-mono-tabular">
                      {typeof det.speed_kmh === 'number' && det.speed_kmh > 0.2 && (
                        <span className="text-[11px] text-violet-300">
                          {det.speed_calibrated ? '' : '~'}
                          {det.speed_kmh.toFixed(1)} km/h
                        </span>
                      )}
                      <span className="text-slate-300">{(det.confidence * 100).toFixed(1)}%</span>
                    </div>
                  </div>
                ))
              )}
            </div>

            {recentCrossings.length > 0 && (
              <div className="mt-3 border-t border-slate-800/70 pt-2.5">
                <div className="text-[11px] font-medium text-slate-400">Recent Line Crossings</div>
                <div className="mt-1.5 space-y-1">
                  {recentCrossings.slice(0, 4).map((ev) => (
                    <div
                      key={ev.id}
                      className="flex items-center justify-between font-mono-tabular text-[11px]"
                    >
                      <span className="text-slate-300">
                        #{ev.track_id} {ev.class_name}
                      </span>
                      <span
                        className={
                          ev.direction === 'entry' ? 'text-emerald-400' : 'text-rose-400'
                        }
                      >
                        {ev.direction.toUpperCase()}
                      </span>
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
