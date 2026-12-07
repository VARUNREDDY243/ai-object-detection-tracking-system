import React from 'react';
import {
  AlertTriangle,
  ArrowRight,
  BarChart3,
  Camera,
  Film,
  Radio,
  Server,
  Upload,
} from 'lucide-react';
import { useVision } from '../context/VisionContext';
import { HeroVisionScene } from '../components/three/HeroVisionScene';
import { TiltCard3D } from '../components/ui/TiltCard3D';

export function HomeDashboard() {
  const {
    setActivePage,
    settings,
    health,
    analytics,
    liveStats,
    setSetupModalOpen,
  } = useVision();

  const displayedActiveTracks = liveStats.isStreaming
    ? liveStats.uniqueTracks
    : analytics.active_tracking_ids;

  return (
    <div className="space-y-8 pb-10">
      {/* 3D Futuristic Hero Section */}
      <section className="relative min-h-[580px] overflow-hidden rounded-2xl border border-cyan-500/20 bg-[#030712] shadow-[0_24px_80px_-24px_rgba(6,182,212,0.22)] lg:h-[640px]">
        {/* Interactive 3D Three.js Canvas filling full hero */}
        <div className="absolute inset-0">
          <HeroVisionScene accentTheme={settings.accentTheme} />
        </div>

        {/* Contrast scrim on left & bottom so hero copy stays crisp and WCAG AA legible without blocking the 3D core */}
        <div
          className="pointer-events-none absolute inset-0 bg-gradient-to-r from-[#030712]/90 via-[#030712]/48 to-transparent"
          aria-hidden="true"
        />
        <div
          className="pointer-events-none absolute inset-x-0 bottom-0 h-44 bg-gradient-to-t from-[#030712] via-[#030712]/70 to-transparent"
          aria-hidden="true"
        />

        {/* Semantic DOM Hero Overlay */}
        <div className="pointer-events-none relative z-10 flex h-full flex-col justify-between p-6 sm:p-10 lg:p-12">
          {/* Top metadata line (clean unboxed typography, zero pills) */}
          <div className="flex flex-wrap items-center justify-between gap-4">
            <div className="flex flex-wrap items-center gap-2 text-xs font-medium text-cyan-300/90">
              <span>Computer Vision Laboratory</span>
              <span aria-hidden="true" className="text-slate-600">·</span>
              <span className="font-mono-tabular text-slate-300">{settings.yoloModel}</span>
              <span aria-hidden="true" className="text-slate-600">·</span>
              <span className="capitalize text-slate-300">{settings.trackerAlgorithm}</span>
            </div>

            <div className="pointer-events-auto flex items-center gap-2 text-xs text-slate-400">
              <span>Drag to orbit 3D scanner</span>
              <span aria-hidden="true" className="text-slate-600">·</span>
              <span>Scroll to zoom</span>
            </div>
          </div>

          {/* Center-Left Hero Heading & Primary CTAs */}
          <div className="my-8 max-w-xl">
            <h1
              className="font-display text-4xl font-bold leading-[1.08] tracking-tight text-white sm:text-5xl lg:text-[54px]"
              style={{ textWrap: 'balance' }}
            >
              AI OBJECT DETECTION
              <span className="block bg-gradient-to-r from-cyan-300 via-blue-400 to-violet-400 bg-clip-text text-transparent">
                &amp; REAL-TIME TRACKING
              </span>
            </h1>

            <p className="mt-4 max-w-lg text-sm leading-relaxed text-slate-300 sm:text-base">
              Intelligent Computer Vision | Real-Time Detection | AI Object Tracking
            </p>

            <div className="pointer-events-auto mt-7 flex flex-wrap items-center gap-3.5">
              <button
                type="button"
                onClick={() => setActivePage('live')}
                className="inline-flex cursor-pointer items-center gap-2.5 rounded-xl bg-cyan-400 px-6 py-3.5 font-display text-sm font-bold tracking-wide text-slate-950 shadow-[0_0_32px_-4px_rgba(34,211,238,0.6)] transition-all hover:bg-cyan-300 active:scale-[0.99] whitespace-nowrap"
              >
                <Camera className="h-4 w-4 shrink-0" />
                <span>START LIVE DETECTION</span>
              </button>

              <button
                type="button"
                onClick={() => setActivePage('upload')}
                className="inline-flex cursor-pointer items-center gap-2.5 rounded-xl border border-cyan-400/40 bg-[#061126]/90 px-6 py-3.5 font-display text-sm font-bold tracking-wide text-cyan-100 transition-all hover:border-cyan-300 hover:bg-cyan-500/15 active:scale-[0.99] whitespace-nowrap"
              >
                <Upload className="h-4 w-4 shrink-0" />
                <span>UPLOAD VIDEO</span>
              </button>
            </div>
          </div>

          {/* Bottom Floating Holographic Detection Readout Strip (Strictly Real Backend Data) */}
          <div className="pointer-events-auto grid grid-cols-2 gap-3 sm:grid-cols-4">
            <div className="lab-hud-surface rounded-xl px-4 py-3">
              <div className="text-xs text-slate-400">Detected Objects</div>
              <div className="mt-1 font-mono-tabular text-xl font-semibold text-white">
                {(Number.isFinite(analytics.total_detected_objects)
                  ? analytics.total_detected_objects
                  : 0
                ).toLocaleString()}
              </div>
            </div>
            <div className="lab-hud-surface rounded-xl px-4 py-3">
              <div className="text-xs text-slate-400">Tracked IDs</div>
              <div className="mt-1 font-mono-tabular text-xl font-semibold text-cyan-300">
                {(Number.isFinite(displayedActiveTracks)
                  ? displayedActiveTracks
                  : 0
                ).toLocaleString()}
              </div>
            </div>
            <div className="lab-hud-surface rounded-xl px-4 py-3">
              <div className="text-xs text-slate-400">Avg. Confidence</div>
              <div className="mt-1 font-mono-tabular text-xl font-semibold text-blue-300">
                {Number.isFinite(analytics.average_confidence) && analytics.average_confidence > 0
                  ? `${(analytics.average_confidence * 100).toFixed(1)}%`
                  : '0.0%'}
              </div>
            </div>
            <div className="lab-hud-surface rounded-xl px-4 py-3">
              <div className="text-xs text-slate-400">Processed Frames</div>
              <div className="mt-1 font-mono-tabular text-xl font-semibold text-violet-300">
                {(Number.isFinite(analytics.processed_frames)
                  ? analytics.processed_frames
                  : 0
                ).toLocaleString()}
              </div>
            </div>
          </div>
        </div>
      </section>

      {/* Backend connection notice when FastAPI is offline */}
      {!health.connected && !health.checking && (
        <div className="flex flex-col justify-between gap-4 rounded-xl border border-amber-500/30 bg-amber-950/20 px-5 py-4 sm:flex-row sm:items-center">
          <div className="flex items-start gap-3">
            <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-amber-400" />
            <div>
              <h2 className="text-sm font-semibold text-amber-200">
                Python FastAPI Inference Server Not Connected
              </h2>
              <p className="mt-0.5 text-xs leading-relaxed text-slate-300">
                Statistics remain at zero until the YOLOv8 + ByteTrack backend at{' '}
                <code className="font-mono text-amber-200">{settings.backendUrl}</code> is running.
                No simulated or placeholder detection results are shown.
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={() => setSetupModalOpen(true)}
            className="inline-flex cursor-pointer items-center gap-2 self-start rounded-lg border border-amber-400/40 bg-amber-500/15 px-4 py-2 text-xs font-semibold text-amber-100 transition-colors hover:bg-amber-500/25 sm:self-center whitespace-nowrap"
          >
            <Server className="h-4 w-4" />
            <span>Open Backend Setup</span>
          </button>
        </div>
      )}

      {/* Interactive 3D Tilted Module Navigation Grid */}
      <section aria-label="Laboratory Modules">
        <div className="mb-4 flex items-end justify-between">
          <div>
            <h2 className="font-display text-xl font-bold text-white">
              Vision Pipeline Workspaces
            </h2>
            <p className="mt-1 text-sm text-slate-400">
              Select a module to run real-time YOLOv8 inference, batch video tracking, or spatial trajectory analysis.
            </p>
          </div>
        </div>

        <div className="grid grid-cols-1 gap-5 md:grid-cols-2 xl:grid-cols-4">
          <TiltCard3D className="p-5">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl border border-cyan-500/30 bg-cyan-500/10 text-cyan-300">
              <Camera className="h-5 w-5" />
            </div>
            <h3 className="mt-4 font-display text-base font-bold text-white">
              Live Camera Detection
            </h3>
            <p className="mt-2 text-xs leading-relaxed text-slate-400">
              Stream live webcam frames over WebSocket to YOLOv8 and render bounding boxes, confidence scores, and persistent track IDs.
            </p>
            <button
              type="button"
              onClick={() => setActivePage('live')}
              className="mt-5 inline-flex cursor-pointer items-center gap-1.5 text-xs font-semibold text-cyan-300 hover:text-cyan-200"
            >
              <span>Launch Live Scanner</span>
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </TiltCard3D>

          <TiltCard3D className="p-5">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl border border-blue-500/30 bg-blue-500/10 text-blue-300">
              <Film className="h-5 w-5" />
            </div>
            <h3 className="mt-4 font-display text-base font-bold text-white">
              Frame-by-Frame Video Lab
            </h3>
            <p className="mt-2 text-xs leading-relaxed text-slate-400">
              Upload MP4, AVI, or MOV footage for OpenCV + ByteTrack processing and export annotated video with track overlays.
            </p>
            <button
              type="button"
              onClick={() => setActivePage('upload')}
              className="mt-5 inline-flex cursor-pointer items-center gap-1.5 text-xs font-semibold text-blue-300 hover:text-blue-200"
            >
              <span>Upload Footage</span>
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </TiltCard3D>

          <TiltCard3D className="p-5">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl border border-violet-500/30 bg-violet-500/10 text-violet-300">
              <Radio className="h-5 w-5" />
            </div>
            <h3 className="mt-4 font-display text-base font-bold text-white">
              3D Spatial Object Tracking
            </h3>
            <p className="mt-2 text-xs leading-relaxed text-slate-400">
              Inspect backend ByteTrack and BoT-SORT tracking IDs, category models, and movement trajectories in an interactive 3D grid.
            </p>
            <button
              type="button"
              onClick={() => setActivePage('tracking')}
              className="mt-5 inline-flex cursor-pointer items-center gap-1.5 text-xs font-semibold text-violet-300 hover:text-violet-200"
            >
              <span>Open 3D Arena</span>
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </TiltCard3D>

          <TiltCard3D className="p-5">
            <div className="flex h-10 w-10 items-center justify-center rounded-xl border border-emerald-500/30 bg-emerald-500/10 text-emerald-300">
              <BarChart3 className="h-5 w-5" />
            </div>
            <h3 className="mt-4 font-display text-base font-bold text-white">
              Detection Analytics
            </h3>
            <p className="mt-2 text-xs leading-relaxed text-slate-400">
              Explore category distributions, confidence trends, vehicle vs pedestrian counts, and session histories backed by SQLite.
            </p>
            <button
              type="button"
              onClick={() => setActivePage('analytics')}
              className="mt-5 inline-flex cursor-pointer items-center gap-1.5 text-xs font-semibold text-emerald-300 hover:text-emerald-200"
            >
              <span>View Analytics</span>
              <ArrowRight className="h-3.5 w-3.5" />
            </button>
          </TiltCard3D>
        </div>
      </section>
    </div>
  );
}
