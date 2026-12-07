import React, { useCallback, useEffect, useState } from 'react';
import {
  Bell,
  Camera,
  Check,
  Gauge,
  GitCommitHorizontal,
  RefreshCw,
  RotateCcw,
  Server,
  Sliders,
} from 'lucide-react';
import { useVision } from '../context/VisionContext';
import type {
  AccentTheme,
  InferenceEngineMode,
  ObjectCategory,
  TrackerAlgorithm,
  YoloModelOption,
} from '../types/vision';

const ALERT_CATEGORIES: Array<{ id: ObjectCategory; label: string }> = [
  { id: 'person', label: 'People' },
  { id: 'car', label: 'Cars' },
  { id: 'bike', label: 'Bikes' },
  { id: 'bus', label: 'Buses' },
  { id: 'truck', label: 'Trucks' },
  { id: 'animal', label: 'Animals' },
  { id: 'other', label: 'Other' },
];

const YOLO_MODELS: Array<{ id: YoloModelOption; name: string; note: string }> = [
  { id: 'yolo11n.pt', name: 'YOLO11n (Nano · Default)', note: 'Pretrained YOLO11 nano — ultra-fast real-time detection & tracking' },
  { id: 'yolo11s.pt', name: 'YOLO11s (Small)', note: 'High-efficiency accuracy and low-latency inference' },
  { id: 'yolo11m.pt', name: 'YOLO11m (Medium)', note: 'Strong multi-class precision for complex urban & indoor scenes' },
  { id: 'yolo11l.pt', name: 'YOLO11l (Large)', note: 'High-density crowd and small-object detection' },
  { id: 'yolo11x.pt', name: 'YOLO11x (Extra Large)', note: 'Maximum YOLO11 accuracy (GPU recommended)' },
  { id: 'yolov8n.pt', name: 'YOLOv8n (Nano)', note: 'Fastest legacy YOLOv8 real-time FPS on CPU / edge GPUs' },
  { id: 'yolov8s.pt', name: 'YOLOv8s (Small)', note: 'Balanced accuracy and real-time latency' },
  { id: 'yolov8m.pt', name: 'YOLOv8m (Medium)', note: 'High precision for multi-class urban scenes' },
  { id: 'yolov8l.pt', name: 'YOLOv8l (Large)', note: 'Dense crowd and small object detection' },
  { id: 'yolov8x.pt', name: 'YOLOv8x (Extra Large)', note: 'Maximum YOLOv8 accuracy (GPU recommended)' },
];

const ACCENT_THEMES: Array<{
  id: AccentTheme;
  label: string;
  swatch: string;
  desc: string;
}> = [
  { id: 'cyan', label: 'Cyan Matrix', swatch: '#06b6d4', desc: 'Neon cyan & electric blue optics' },
  { id: 'cobalt', label: 'Electric Cobalt', swatch: '#3b82f6', desc: 'Deep cobalt & precision indigo' },
  { id: 'violet', label: 'Quantum Violet', swatch: '#8b5cf6', desc: 'Ultraviolet & telemetry cyan' },
];

export function SettingsPage() {
  const {
    settings,
    updateSettings,
    resetSettings,
    activeEngine,
    health,
    refreshHealth,
    setSetupModalOpen,
  } = useVision();

  const [backendUrlInput, setBackendUrlInput] = useState(settings.backendUrl);
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([]);
  const [savedNotice, setSavedNotice] = useState(false);

  useEffect(() => {
    setBackendUrlInput(settings.backendUrl);
  }, [settings.backendUrl]);

  const loadCameras = useCallback(async () => {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    try {
      const list = await navigator.mediaDevices.enumerateDevices();
      setDevices(list.filter((d) => d.kind === 'videoinput'));
    } catch {
      // ignore prior to permission
    }
  }, []);

  useEffect(() => {
    void loadCameras();
    const onChange = () => {
      void loadCameras();
    };
    navigator.mediaDevices?.addEventListener?.('devicechange', onChange);
    return () => {
      navigator.mediaDevices?.removeEventListener?.('devicechange', onChange);
    };
  }, [loadCameras]);

  const handleSaveBackendUrl = async (e: React.FormEvent) => {
    e.preventDefault();
    const cleaned = backendUrlInput.trim().replace(/\/+$/, '');
    if (!cleaned) return;
    updateSettings({ backendUrl: cleaned, inferenceEngine: 'fastapi' });
    await refreshHealth(cleaned, 'fastapi');
    setSavedNotice(true);
    window.setTimeout(() => setSavedNotice(false), 1800);
  };

  return (
    <div className="space-y-6 pb-10">
      <header className="flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
        <div>
          <h1 className="font-display text-2xl font-bold text-white sm:text-3xl">
            System Settings
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Configure YOLO11 / YOLOv8 weights, BoT-SORT / ByteTrack tracking parameters, bounding box overlays, frame rate, camera source, and theme.
          </p>
        </div>

        <button
          type="button"
          onClick={() => {
            resetSettings();
            setBackendUrlInput('http://localhost:8000');
          }}
          className="inline-flex cursor-pointer items-center gap-2 self-start rounded-xl border border-slate-700 bg-[#050d1e] px-4 py-2 text-xs font-medium text-slate-300 hover:border-cyan-400/50 hover:text-white sm:self-auto whitespace-nowrap"
        >
          <RotateCcw className="h-3.5 w-3.5" />
          <span>Reset Defaults</span>
        </button>
      </header>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        {/* Left column: Model, Tracker, Thresholds */}
        <div className="space-y-6 xl:col-span-7">
          {/* Backend Connection */}
          <section className="lab-panel rounded-2xl p-6">
            <div className="flex items-center justify-between gap-3">
              <div className="flex items-center gap-2.5">
                <Server className="h-4 w-4 text-cyan-400" />
                <h2 className="font-display text-base font-bold text-white">
                  FastAPI Backend Server
                </h2>
              </div>
              <button
                type="button"
                onClick={() => setSetupModalOpen(true)}
                className="cursor-pointer text-xs font-medium text-cyan-300 hover:text-cyan-200"
              >
                Installation Instructions
              </button>
            </div>

            {/* Inference Engine Mode Selector */}
            <div className="mt-4">
              <div className="text-xs font-medium text-slate-300">Inference Engine Mode</div>
              <div className="mt-2 grid grid-cols-3 gap-2">
                {(
                  [
                    { id: 'auto', label: 'Auto (Recommended)' },
                    { id: 'builtin', label: 'Built-in Neural' },
                    { id: 'fastapi', label: 'FastAPI YOLO11' },
                  ] as Array<{ id: InferenceEngineMode; label: string }>
                ).map((mode) => (
                  <button
                    key={mode.id}
                    type="button"
                    onClick={() => updateSettings({ inferenceEngine: mode.id })}
                    className={`cursor-pointer rounded-lg border px-3 py-2 text-xs font-semibold transition-colors ${
                      settings.inferenceEngine === mode.id
                        ? 'border-cyan-400/55 bg-cyan-500/15 text-cyan-200'
                        : 'border-slate-800 bg-[#030712] text-slate-400 hover:text-white'
                    }`}
                  >
                    {mode.label}
                  </button>
                ))}
              </div>
            </div>

            <form onSubmit={handleSaveBackendUrl} className="mt-4 flex flex-col gap-2.5 sm:flex-row">
              <input
                type="url"
                aria-label="FastAPI backend URL"
                value={backendUrlInput}
                onChange={(e) => setBackendUrlInput(e.target.value)}
                placeholder="http://localhost:8000"
                className="flex-1 rounded-xl border border-slate-700 bg-[#030712] px-3.5 py-2.5 font-mono text-xs text-slate-100 focus:border-cyan-400 focus:outline-none"
              />
              <button
                type="submit"
                disabled={health.checking}
                className="inline-flex cursor-pointer items-center justify-center gap-2 rounded-xl bg-cyan-400 px-4 py-2.5 text-xs font-bold text-slate-950 hover:bg-cyan-300 disabled:opacity-50 whitespace-nowrap"
              >
                {savedNotice ? (
                  <Check className="h-4 w-4" />
                ) : (
                  <RefreshCw className={`h-4 w-4 ${health.checking ? 'animate-spin' : ''}`} />
                )}
                <span>{savedNotice ? 'Saved' : 'Connect FastAPI'}</span>
              </button>
            </form>

            <p className="mt-2.5 text-xs text-slate-400">
              Active engine:{' '}
              <span className="font-medium text-cyan-300">
                {activeEngine === 'fastapi' ? 'Python FastAPI YOLO11' : 'Built-in Neural Engine'}
              </span>{' '}
              · Status:{' '}
              <span className={health.connected ? 'text-emerald-400 font-medium' : 'text-rose-400 font-medium'}>
                {health.connected
                  ? `Ready (${health.modelLoaded ?? settings.yoloModel})`
                  : `Offline (${health.errorMessage ?? 'Server unreachable'})`}
              </span>
            </p>
          </section>

          {/* YOLO Model Selection */}
          <section className="lab-panel rounded-2xl p-6">
            <div className="flex items-center gap-2.5">
              <Sliders className="h-4 w-4 text-cyan-400" />
              <h2 className="font-display text-base font-bold text-white">
                YOLO Model &amp; Tracker Algorithm
              </h2>
            </div>

            <div className="mt-4 space-y-2.5">
              {YOLO_MODELS.map((m) => {
                const selected = settings.yoloModel === m.id;
                return (
                  <button
                    key={m.id}
                    type="button"
                    onClick={() => updateSettings({ yoloModel: m.id })}
                    className={`flex w-full cursor-pointer items-center justify-between rounded-xl border px-4 py-3 text-left transition-colors ${
                      selected
                        ? 'border-cyan-400/55 bg-cyan-500/12 text-white'
                        : 'border-slate-800 bg-[#030712]/80 text-slate-300 hover:border-slate-600'
                    }`}
                  >
                    <div>
                      <div className="font-mono text-xs font-semibold text-white">{m.name}</div>
                      <div className="mt-0.5 text-xs text-slate-400">{m.note}</div>
                    </div>
                    <span className="font-mono text-xs text-cyan-300">
                      {selected ? 'Active' : ''}
                    </span>
                  </button>
                );
              })}
            </div>

            <div className="mt-5 border-t border-slate-800 pt-5">
              <div className="text-xs font-medium text-slate-300">Tracking Algorithm</div>
              <div className="mt-2 grid grid-cols-1 gap-3 sm:grid-cols-2">
                {(
                  [
                    {
                      id: 'botsort' as TrackerAlgorithm,
                      title: 'BoT-SORT (Default)',
                      desc: 'Camera motion compensation with robust re-identification across occlusions.',
                    },
                    {
                      id: 'bytetrack' as TrackerAlgorithm,
                      title: 'ByteTrack',
                      desc: 'High-FPS Kalman filter association matching high & low confidence boxes.',
                    },
                  ] as const
                ).map((t) => {
                  const active = settings.trackerAlgorithm === t.id;
                  return (
                    <button
                      key={t.id}
                      type="button"
                      onClick={() => updateSettings({ trackerAlgorithm: t.id })}
                      className={`cursor-pointer rounded-xl border p-3.5 text-left transition-colors ${
                        active
                          ? 'border-cyan-400/55 bg-cyan-500/12'
                          : 'border-slate-800 bg-[#030712]/80 hover:border-slate-600'
                      }`}
                    >
                      <div className="font-display text-sm font-bold text-white">{t.title}</div>
                      <div className="mt-1 text-xs leading-relaxed text-slate-400">{t.desc}</div>
                    </button>
                  );
                })}
              </div>
            </div>
          </section>

          {/* Smart Detection Alerts Configuration */}
          <section className="lab-panel rounded-2xl p-6 space-y-4">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2.5">
                <Bell className="h-4 w-4 text-amber-400" />
                <h2 className="font-display text-base font-bold text-white">
                  Smart Detection Alerts
                </h2>
              </div>
              <label className="inline-flex cursor-pointer items-center gap-2 text-xs text-slate-300">
                <span>Enabled</span>
                <input
                  type="checkbox"
                  checked={settings.alertSettings.enabled}
                  onChange={(e) =>
                    updateSettings({
                      alertSettings: { ...settings.alertSettings, enabled: e.target.checked },
                    })
                  }
                  className="h-4 w-4 accent-cyan-400"
                />
              </label>
            </div>

            <div>
              <div className="text-xs font-medium text-slate-300">
                Trigger Alerts for Object Categories
              </div>
              <div className="mt-2 flex flex-wrap gap-2">
                {ALERT_CATEGORIES.map((cat) => {
                  const selected = settings.alertSettings.watchCategories.includes(cat.id);
                  return (
                    <button
                      key={cat.id}
                      type="button"
                      onClick={() => {
                        const next = selected
                          ? settings.alertSettings.watchCategories.filter((c) => c !== cat.id)
                          : [...settings.alertSettings.watchCategories, cat.id];
                        updateSettings({
                          alertSettings: { ...settings.alertSettings, watchCategories: next },
                        });
                      }}
                      className={`cursor-pointer rounded-lg border px-3 py-1.5 text-xs font-medium transition-colors ${
                        selected
                          ? 'border-amber-400/55 bg-amber-500/15 text-amber-200'
                          : 'border-slate-800 bg-[#030712] text-slate-400 hover:text-white'
                      }`}
                    >
                      {cat.label}
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
              <div>
                <div className="flex items-center justify-between text-xs">
                  <span className="text-slate-300">Min Alert Confidence</span>
                  <span className="font-mono-tabular text-cyan-300">
                    {Math.round(settings.alertSettings.minConfidence * 100)}%
                  </span>
                </div>
                <input
                  type="range"
                  min={0.2}
                  max={0.95}
                  step={0.05}
                  value={settings.alertSettings.minConfidence}
                  onChange={(e) =>
                    updateSettings({
                      alertSettings: {
                        ...settings.alertSettings,
                        minConfidence: parseFloat(e.target.value),
                      },
                    })
                  }
                  className="mt-2 w-full accent-cyan-400"
                />
              </div>

              <div>
                <div className="flex items-center justify-between text-xs">
                  <span className="text-slate-300">Alert Cooldown</span>
                  <span className="font-mono-tabular text-cyan-300">
                    {settings.alertSettings.cooldownSec}s
                  </span>
                </div>
                <input
                  type="range"
                  min={2}
                  max={30}
                  step={1}
                  value={settings.alertSettings.cooldownSec}
                  onChange={(e) =>
                    updateSettings({
                      alertSettings: {
                        ...settings.alertSettings,
                        cooldownSec: parseInt(e.target.value, 10),
                      },
                    })
                  }
                  className="mt-2 w-full accent-cyan-400"
                />
              </div>
            </div>

            <div className="grid grid-cols-1 gap-3 border-t border-slate-800 pt-3.5 sm:grid-cols-2">
              <label className="flex cursor-pointer items-center justify-between text-xs text-slate-300">
                <span>Alert on Counting Line Crossings</span>
                <input
                  type="checkbox"
                  checked={settings.alertSettings.triggerOnLineCrossing}
                  onChange={(e) =>
                    updateSettings({
                      alertSettings: {
                        ...settings.alertSettings,
                        triggerOnLineCrossing: e.target.checked,
                      },
                    })
                  }
                  className="h-4 w-4 accent-cyan-400"
                />
              </label>

              <label className="flex cursor-pointer items-center justify-between text-xs text-slate-300">
                <span>Audio Ping on New Alert</span>
                <input
                  type="checkbox"
                  checked={settings.alertSettings.soundEnabled}
                  onChange={(e) =>
                    updateSettings({
                      alertSettings: {
                        ...settings.alertSettings,
                        soundEnabled: e.target.checked,
                      },
                    })
                  }
                  className="h-4 w-4 accent-cyan-400"
                />
              </label>
            </div>

            <div className="flex flex-wrap items-center justify-between gap-2 border-t border-slate-800 pt-3.5 text-xs">
              <label htmlFor="speed-limit-alert" className="text-slate-300">
                Speed Alert Threshold (km/h · 0 disables)
              </label>
              <input
                id="speed-limit-alert"
                type="number"
                min={0}
                max={200}
                step={5}
                value={settings.alertSettings.speedLimitKmh}
                onChange={(e) =>
                  updateSettings({
                    alertSettings: {
                      ...settings.alertSettings,
                      speedLimitKmh: Math.max(0, Number(e.target.value) || 0),
                    },
                  })
                }
                className="w-24 rounded-lg border border-slate-700 bg-[#030712] px-2.5 py-1.5 font-mono-tabular text-xs text-slate-100 focus:border-cyan-400 focus:outline-none"
              />
            </div>
          </section>
        </div>

        {/* Right column: Thresholds, Overlays, Camera, Theme */}
        <div className="space-y-6 xl:col-span-5">
          {/* Thresholds & Frame Rate */}
          <section className="lab-panel rounded-2xl p-6 space-y-5">
            <h2 className="font-display text-base font-bold text-white">
              Detection Thresholds &amp; Frame Rate
            </h2>

            <div>
              <div className="flex items-center justify-between text-xs">
                <label htmlFor="settings-conf" className="font-medium text-slate-300">
                  Confidence Threshold
                </label>
                <span className="font-mono-tabular font-semibold text-cyan-300">
                  {Math.round(settings.confidenceThreshold * 100)}%
                </span>
              </div>
              <input
                id="settings-conf"
                type="range"
                min={0.1}
                max={0.95}
                step={0.05}
                value={settings.confidenceThreshold}
                onChange={(e) =>
                  updateSettings({ confidenceThreshold: parseFloat(e.target.value) })
                }
                className="mt-2 w-full accent-cyan-400"
              />
            </div>

            <div>
              <div className="flex items-center justify-between text-xs">
                <label htmlFor="settings-fps" className="font-medium text-slate-300">
                  Live Detection Frame Rate
                </label>
                <span className="font-mono-tabular font-semibold text-cyan-300">
                  {settings.detectionFps} FPS
                </span>
              </div>
              <input
                id="settings-fps"
                type="range"
                min={1}
                max={30}
                step={1}
                value={settings.detectionFps}
                onChange={(e) => updateSettings({ detectionFps: parseInt(e.target.value, 10) })}
                className="mt-2 w-full accent-cyan-400"
              />
            </div>

            {/* Bounding box visibility toggles */}
            <div className="border-t border-slate-800 pt-4 space-y-3">
              <div className="text-xs font-medium text-slate-300">Overlay Visibility</div>
              {(
                [
                  { key: 'showBoundingBoxes', label: 'Show Bounding Boxes' },
                  { key: 'showLabels', label: 'Show Class Names & Confidence' },
                  { key: 'showTrackIds', label: 'Show Unique Tracking IDs' },
                  { key: 'showTrajectories', label: 'Show Movement Trajectories' },
                  { key: 'showHeatmap', label: 'Show Movement Heatmap Overlay' },
                ] as const
              ).map((item) => (
                <label
                  key={item.key}
                  className="flex cursor-pointer items-center justify-between text-xs text-slate-300"
                >
                  <span>{item.label}</span>
                  <input
                    type="checkbox"
                    checked={settings[item.key]}
                    onChange={(e) => updateSettings({ [item.key]: e.target.checked })}
                    className="h-4 w-4 rounded border-slate-600 accent-cyan-400"
                  />
                </label>
              ))}
            </div>
          </section>

          {/* Virtual Counting Line & Speed Calibration */}
          <section className="lab-panel rounded-2xl p-6 space-y-5">
            <div className="flex items-center gap-2">
              <GitCommitHorizontal className="h-4 w-4 text-emerald-400" />
              <h2 className="font-display text-base font-bold text-white">
                Virtual Counting Line (Entry / Exit)
              </h2>
            </div>

            <label className="flex cursor-pointer items-center justify-between text-xs text-slate-300">
              <span>Enable Entry / Exit Counting Line</span>
              <input
                type="checkbox"
                checked={settings.countingLine.enabled}
                onChange={(e) =>
                  updateSettings({
                    countingLine: { ...settings.countingLine, enabled: e.target.checked },
                  })
                }
                className="h-4 w-4 accent-cyan-400"
              />
            </label>

            <div className="grid grid-cols-2 gap-2">
              {(['horizontal', 'vertical'] as const).map((orient) => (
                <button
                  key={orient}
                  type="button"
                  onClick={() =>
                    updateSettings({
                      countingLine: { ...settings.countingLine, orientation: orient },
                    })
                  }
                  className={`cursor-pointer rounded-lg border px-3 py-2 text-xs font-semibold capitalize transition-colors ${
                    settings.countingLine.orientation === orient
                      ? 'border-cyan-400/55 bg-cyan-500/15 text-cyan-200'
                      : 'border-slate-800 bg-[#030712] text-slate-400 hover:text-white'
                  }`}
                >
                  {orient} Line
                </button>
              ))}
            </div>

            <div>
              <div className="flex items-center justify-between text-xs">
                <span className="text-slate-300">Line Position</span>
                <span className="font-mono-tabular text-cyan-300">
                  {Math.round(settings.countingLine.position * 100)}%
                </span>
              </div>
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
                className="mt-2 w-full accent-cyan-400"
              />
            </div>

            <label className="flex cursor-pointer items-center justify-between text-xs text-slate-300">
              <span>Invert Entry / Exit Direction</span>
              <input
                type="checkbox"
                checked={settings.countingLine.invertDirection}
                onChange={(e) =>
                  updateSettings({
                    countingLine: {
                      ...settings.countingLine,
                      invertDirection: e.target.checked,
                    },
                  })
                }
                className="h-4 w-4 accent-cyan-400"
              />
            </label>

            <div className="border-t border-slate-800 pt-4 space-y-3">
              <div className="flex items-center gap-2">
                <Gauge className="h-4 w-4 text-violet-400" />
                <h3 className="font-display text-sm font-bold text-white">
                  Speed Estimation &amp; Calibration
                </h3>
              </div>

              <label className="flex cursor-pointer items-center justify-between text-xs text-slate-300">
                <span>Enable Object Speed Estimation</span>
                <input
                  type="checkbox"
                  checked={settings.speedCalibration.enabled}
                  onChange={(e) =>
                    updateSettings({
                      speedCalibration: {
                        ...settings.speedCalibration,
                        enabled: e.target.checked,
                      },
                    })
                  }
                  className="h-4 w-4 accent-cyan-400"
                />
              </label>

              <div className="flex items-center justify-between text-xs">
                <span className="text-slate-300">Display Unit</span>
                <div className="flex items-center gap-1 rounded-lg border border-slate-800 bg-[#030712] p-0.5">
                  {(['km/h', 'm/s'] as const).map((unit) => (
                    <button
                      key={unit}
                      type="button"
                      onClick={() =>
                        updateSettings({
                          speedCalibration: { ...settings.speedCalibration, unit },
                        })
                      }
                      className={`cursor-pointer rounded-md px-2.5 py-1 font-mono-tabular ${
                        settings.speedCalibration.unit === unit
                          ? 'bg-cyan-500/20 text-cyan-200'
                          : 'text-slate-400 hover:text-white'
                      }`}
                    >
                      {unit}
                    </button>
                  ))}
                </div>
              </div>

              <label className="flex cursor-pointer items-center justify-between text-xs text-slate-300">
                <span>Camera Scale Calibrated</span>
                <input
                  type="checkbox"
                  checked={settings.speedCalibration.calibrated}
                  onChange={(e) =>
                    updateSettings({
                      speedCalibration: {
                        ...settings.speedCalibration,
                        calibrated: e.target.checked,
                      },
                    })
                  }
                  className="h-4 w-4 accent-cyan-400"
                />
              </label>

              <div className="flex items-center justify-between gap-2 text-xs">
                <label htmlFor="ppm-input" className="text-slate-300">
                  Pixels per Meter (px/m)
                </label>
                <input
                  id="ppm-input"
                  type="number"
                  min={5}
                  max={500}
                  step={1}
                  value={settings.speedCalibration.pixelsPerMeter}
                  onChange={(e) =>
                    updateSettings({
                      speedCalibration: {
                        ...settings.speedCalibration,
                        pixelsPerMeter: Math.max(5, Number(e.target.value) || 35),
                      },
                    })
                  }
                  className="w-24 rounded-lg border border-slate-700 bg-[#030712] px-2.5 py-1.5 font-mono-tabular text-xs text-slate-100 focus:border-cyan-400 focus:outline-none"
                />
              </div>

              <p className="text-[11px] leading-relaxed text-slate-400">
                When uncalibrated, speed readings are automatically labeled{' '}
                <span className="font-mono-tabular text-violet-300">~approx</span>. Measure a known reference length in your camera frame to calibrate pixels/meter for accurate velocity estimates.
              </p>
            </div>
          </section>

          {/* Camera Selection */}
          <section className="lab-panel rounded-2xl p-6">
            <div className="flex items-center justify-between">
              <div className="flex items-center gap-2">
                <Camera className="h-4 w-4 text-cyan-400" />
                <h2 className="font-display text-base font-bold text-white">Camera Device</h2>
              </div>
              <button
                type="button"
                onClick={() => void loadCameras()}
                className="cursor-pointer text-xs text-cyan-300 hover:text-cyan-200"
              >
                Refresh Devices
              </button>
            </div>
            <select
              aria-label="Default camera input"
              value={settings.selectedCameraId}
              onChange={(e) => updateSettings({ selectedCameraId: e.target.value })}
              className="mt-3 w-full rounded-xl border border-slate-700 bg-[#030712] px-3 py-2.5 text-xs text-slate-100 focus:border-cyan-400 focus:outline-none"
            >
              <option value="">System Default Camera</option>
              {devices.map((d, idx) => (
                <option
                  key={d.deviceId || `settings-cam-${idx}`}
                  value={d.deviceId}
                  disabled={!d.deviceId}
                >
                  {d.label || `Camera Input ${idx + 1} (Allow camera permission to reveal name)`}
                </option>
              ))}
            </select>
            {devices.length === 1 && (
              <p className="mt-2 text-[11px] text-slate-400">
                Only 1 camera is currently detected. Connect an external USB webcam or mobile phone camera and click Refresh Devices.
              </p>
            )}
          </section>

          {/* Theme Accent Selection */}
          <section className="lab-panel rounded-2xl p-6">
            <h2 className="font-display text-base font-bold text-white">
              3D Laboratory Lighting Theme
            </h2>
            <div className="mt-3 space-y-2.5">
              {ACCENT_THEMES.map((t) => {
                const active = settings.accentTheme === t.id;
                return (
                  <button
                    key={t.id}
                    type="button"
                    onClick={() => updateSettings({ accentTheme: t.id })}
                    className={`flex w-full cursor-pointer items-center justify-between rounded-xl border px-3.5 py-2.5 text-left transition-colors ${
                      active
                        ? 'border-cyan-400/55 bg-cyan-500/12'
                        : 'border-slate-800 bg-[#030712]/80 hover:border-slate-600'
                    }`}
                  >
                    <div className="flex items-center gap-3">
                      <span
                        className="h-4 w-4 rounded-full"
                        style={{ backgroundColor: t.swatch }}
                      />
                      <div>
                        <div className="text-xs font-semibold text-white">{t.label}</div>
                        <div className="text-[11px] text-slate-400">{t.desc}</div>
                      </div>
                    </div>
                    {active && <Check className="h-4 w-4 text-cyan-300" />}
                  </button>
                );
              })}
            </div>
          </section>
        </div>
      </div>
    </div>
  );
}
