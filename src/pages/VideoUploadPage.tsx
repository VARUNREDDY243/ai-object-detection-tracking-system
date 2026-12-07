import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  Camera,
  CheckCircle2,
  Download,
  Film,
  Play,
  Radio,
  Server,
  Upload,
  X,
} from 'lucide-react';
import { useVision } from '../context/VisionContext';
import {
  getProcessedVideoDownloadUrl,
  getVideoJobStatus,
  uploadVideoForProcessing,
} from '../services/api';
import { processVideoInBrowser } from '../services/localVisionEngine';
import type { TrackerAlgorithm, VideoJobStatus, YoloModelOption } from '../types/vision';
import { ProcessingCore3D } from '../components/three/ProcessingCore3D';
import { getCategoryColor } from '../utils/webgl';

const ACCEPTED_EXTENSIONS = ['.mp4', '.avi', '.mov'];

function formatFileSize(bytes: number): string {
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
}

export function VideoUploadPage() {
  const {
    settings,
    updateSettings,
    activeEngine,
    health,
    setActivePage,
    setActiveTrackingSessionId,
    setLiveTracks,
    persistLocalSession,
    refreshSessions,
    refreshAnalytics,
    setSetupModalOpen,
  } = useVision();

  const fileInputRef = useRef<HTMLInputElement>(null);
  const playerVideoRef = useRef<HTMLVideoElement>(null);
  const pollTimerRef = useRef<number | null>(null);
  const abortCtrlRef = useRef<AbortController | null>(null);
  const previewUrlRef = useRef<string | null>(null);
  const processedBlobUrlRef = useRef<string | null>(null);

  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [localProcessedUrl, setLocalProcessedUrl] = useState<string | null>(null);
  const [videoMeta, setVideoMeta] = useState<{
    duration: number;
    width: number;
    height: number;
  } | null>(null);
  const [dragActive, setDragActive] = useState(false);

  const [uploading, setUploading] = useState(false);
  const [job, setJob] = useState<VideoJobStatus | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [viewMode, setViewMode] = useState<'processed' | 'original'>('processed');

  // Clean up object URLs and timers strictly on unmount
  useEffect(() => {
    return () => {
      if (pollTimerRef.current !== null) window.clearInterval(pollTimerRef.current);
      abortCtrlRef.current?.abort();
      if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current);
      if (processedBlobUrlRef.current) URL.revokeObjectURL(processedBlobUrlRef.current);
    };
  }, []);

  const stopPolling = () => {
    if (pollTimerRef.current !== null) {
      window.clearInterval(pollTimerRef.current);
      pollTimerRef.current = null;
    }
    if (abortCtrlRef.current) {
      abortCtrlRef.current.abort();
      abortCtrlRef.current = null;
    }
  };

  const handleFileSelected = useCallback((file: File) => {
    const lower = file.name.toLowerCase();
    const valid = ACCEPTED_EXTENSIONS.some((ext) => lower.endsWith(ext));
    if (!valid) {
      setError('Unsupported file format. Please upload an MP4, AVI, or MOV video file.');
      return;
    }
    setError(null);
    setJob(null);
    setVideoMeta(null);
    if (previewUrlRef.current) URL.revokeObjectURL(previewUrlRef.current);
    if (processedBlobUrlRef.current) {
      URL.revokeObjectURL(processedBlobUrlRef.current);
      processedBlobUrlRef.current = null;
    }
    setLocalProcessedUrl(null);
    const nextUrl = URL.createObjectURL(file);
    previewUrlRef.current = nextUrl;
    setSelectedFile(file);
    setPreviewUrl(nextUrl);
    setViewMode('original');
  }, []);

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    setDragActive(false);
    const file = e.dataTransfer.files?.[0];
    if (file) handleFileSelected(file);
  };

  const startProcessing = async () => {
    if (!selectedFile) return;
    setError(null);
    setUploading(true);
    stopPolling();

    if (activeEngine === 'builtin') {
      const ctrl = new AbortController();
      abortCtrlRef.current = ctrl;
      try {
        const result = await processVideoInBrowser(selectedFile, {
          modelName: settings.yoloModel,
          trackerName: settings.trackerAlgorithm,
          confidence: settings.confidenceThreshold,
          countingLine: settings.countingLine,
          speedCalibration: settings.speedCalibration,
          alertSettings: settings.alertSettings,
          showHeatmap: settings.showHeatmap,
          signal: ctrl.signal,
          onProgress: (status) => {
            setUploading(false);
            setJob(status);
          },
        });
        if (processedBlobUrlRef.current) {
          URL.revokeObjectURL(processedBlobUrlRef.current);
        }
        processedBlobUrlRef.current = result.videoBlobUrl;
        setLocalProcessedUrl(result.videoBlobUrl);
        setViewMode('processed');
        setLiveTracks(result.session.tracks);
        setActiveTrackingSessionId(result.session.id);
        await persistLocalSession(result.session);
      } catch (err) {
        setUploading(false);
        if (ctrl.signal.aborted) return;
        setError(
          err instanceof Error
            ? err.message
            : 'Unable to process video file in browser.',
        );
      }
      return;
    }

    // External Python FastAPI YOLO + OpenCV pipeline
    try {
      const initialJob = await uploadVideoForProcessing(settings.backendUrl, selectedFile, {
        model: settings.yoloModel,
        tracker: settings.trackerAlgorithm,
        confidence: settings.confidenceThreshold,
        countingLine: settings.countingLine,
        speedCalibration: settings.speedCalibration,
        alertSettings: settings.alertSettings,
      });
      setJob(initialJob);
      setUploading(false);

      pollTimerRef.current = window.setInterval(async () => {
        try {
          const status = await getVideoJobStatus(settings.backendUrl, initialJob.job_id);
          setJob(status);
          if (status.status === 'completed') {
            stopPolling();
            setViewMode('processed');
            setLiveTracks(status.active_tracks);
            setActiveTrackingSessionId(status.session_id);
            await Promise.all([refreshSessions(), refreshAnalytics()]);
          } else if (status.status === 'failed') {
            stopPolling();
            setError(status.error || 'Video processing failed on the FastAPI server.');
          }
        } catch (pollErr) {
          stopPolling();
          setError(
            pollErr instanceof Error
              ? pollErr.message
              : 'Lost connection to FastAPI while checking processing progress.',
          );
        }
      }, 900);
    } catch (err) {
      setUploading(false);
      setError(
        err instanceof Error
          ? err.message
          : 'Failed to upload video. Verify that the Python FastAPI backend is running.',
      );
    }
  };

  const clearSelection = () => {
    stopPolling();
    if (previewUrlRef.current) {
      URL.revokeObjectURL(previewUrlRef.current);
      previewUrlRef.current = null;
    }
    if (processedBlobUrlRef.current) {
      URL.revokeObjectURL(processedBlobUrlRef.current);
      processedBlobUrlRef.current = null;
    }
    setSelectedFile(null);
    setPreviewUrl(null);
    setLocalProcessedUrl(null);
    setVideoMeta(null);
    setJob(null);
    setError(null);
  };

  const handleCaptureVideoFrame = () => {
    const vid = playerVideoRef.current;
    if (!vid || vid.videoWidth === 0 || vid.videoHeight === 0) return;
    const canvas = document.createElement('canvas');
    canvas.width = vid.videoWidth;
    canvas.height = vid.videoHeight;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;
    try {
      ctx.drawImage(vid, 0, 0, canvas.width, canvas.height);
      const dataUrl = canvas.toDataURL('image/png');
      const a = document.createElement('a');
      a.href = dataUrl;
      a.download = `visionlab-video-frame-${Math.round(vid.currentTime * 10) / 10}s.png`;
      document.body.appendChild(a);
      a.click();
      document.body.removeChild(a);
    } catch {
      setError('Unable to capture screenshot from cross-origin video playback.');
    }
  };

  const isProcessing =
    uploading || job?.status === 'queued' || job?.status === 'processing';
  const isCompleted = job?.status === 'completed';
  const processedVideoUrl = isCompleted
    ? localProcessedUrl ||
      (job ? getProcessedVideoDownloadUrl(settings.backendUrl, job.job_id) : null)
    : null;
  const downloadExt = localProcessedUrl ? 'webm' : 'mp4';

  return (
    <div className="space-y-6 pb-10">
      <header className="flex flex-col justify-between gap-4 sm:flex-row sm:items-end">
        <div>
          <h1 className="font-display text-2xl font-bold text-white sm:text-3xl">
            Video Upload &amp; Tracking Lab
          </h1>
          <p className="mt-1 text-sm text-slate-400">
            Process MP4, AVI, and MOV footage frame by frame with{' '}
            {activeEngine === 'fastapi'
              ? 'FastAPI YOLO11 + OpenCV'
              : 'Built-in Neural Detection'}{' '}
            and persistent tracking IDs.
          </p>
        </div>

        {!health.connected && activeEngine === 'fastapi' && (
          <button
            type="button"
            onClick={() => setSetupModalOpen(true)}
            className="inline-flex cursor-pointer items-center gap-2 self-start rounded-xl border border-amber-500/35 bg-amber-500/10 px-4 py-2 text-xs font-semibold text-amber-200 hover:bg-amber-500/20 sm:self-auto whitespace-nowrap"
          >
            <Server className="h-4 w-4" />
            <span>Backend Setup Required</span>
          </button>
        )}
      </header>

      <div className="grid grid-cols-1 gap-6 xl:grid-cols-12">
        <div className="space-y-5 xl:col-span-8">
          {!selectedFile ? (
            <div
              onDragOver={(e) => {
                e.preventDefault();
                setDragActive(true);
              }}
              onDragLeave={() => setDragActive(false)}
              onDrop={handleDrop}
              className={`lab-panel lab-grid-bg flex min-h-[380px] flex-col items-center justify-center rounded-2xl border-2 border-dashed p-10 text-center transition-colors ${
                dragActive
                  ? 'border-cyan-400 bg-cyan-500/10'
                  : 'border-cyan-500/25 hover:border-cyan-400/50'
              }`}
            >
              <div className="flex h-16 w-16 items-center justify-center rounded-2xl border border-cyan-500/35 bg-cyan-500/10 text-cyan-300 shadow-[0_0_30px_-6px_var(--lab-glow)]">
                <Upload className="h-7 w-7" />
              </div>
              <h2 className="mt-5 font-display text-xl font-bold text-white">
                Drop Video Footage Here
              </h2>
              <p className="mt-2 max-w-md text-sm text-slate-400">
                Supports MP4, AVI, and MOV formats. Frames are analyzed sequentially with neural object detection and multi-object tracking.
              </p>

              <input
                ref={fileInputRef}
                type="file"
                accept=".mp4,.avi,.mov,video/mp4,video/quicktime,video/x-msvideo"
                className="hidden"
                onChange={(e) => {
                  const file = e.target.files?.[0];
                  if (file) handleFileSelected(file);
                }}
              />

              <button
                type="button"
                onClick={() => fileInputRef.current?.click()}
                className="mt-6 inline-flex cursor-pointer items-center gap-2 rounded-xl bg-cyan-400 px-6 py-3 text-xs font-bold text-slate-950 transition-colors hover:bg-cyan-300"
              >
                <Film className="h-4 w-4" />
                <span>Browse Video File</span>
              </button>
            </div>
          ) : (
            <div className="lab-panel rounded-2xl p-5">
              <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
                <div className="min-w-0">
                  <div className="truncate font-display text-base font-bold text-white">
                    {selectedFile.name}
                  </div>
                  <div className="mt-0.5 flex flex-wrap items-center gap-2 font-mono-tabular text-xs text-slate-400">
                    <span>{formatFileSize(selectedFile.size)}</span>
                    {videoMeta && (
                      <>
                        <span aria-hidden="true">·</span>
                        <span>
                          {videoMeta.width}×{videoMeta.height}
                        </span>
                        <span aria-hidden="true">·</span>
                        <span>{videoMeta.duration.toFixed(1)}s</span>
                      </>
                    )}
                  </div>
                </div>

                <div className="flex items-center gap-2">
                  {isCompleted && processedVideoUrl && (
                    <div className="flex items-center rounded-lg border border-slate-700 bg-[#030712] p-0.5 text-xs">
                      <button
                        type="button"
                        onClick={() => setViewMode('processed')}
                        className={`cursor-pointer rounded-md px-3 py-1 font-medium transition-colors ${
                          viewMode === 'processed'
                            ? 'bg-cyan-500/20 text-cyan-200'
                            : 'text-slate-400 hover:text-white'
                        }`}
                      >
                        Annotated Output
                      </button>
                      <button
                        type="button"
                        onClick={() => setViewMode('original')}
                        className={`cursor-pointer rounded-md px-3 py-1 font-medium transition-colors ${
                          viewMode === 'original'
                            ? 'bg-cyan-500/20 text-cyan-200'
                            : 'text-slate-400 hover:text-white'
                        }`}
                      >
                        Original
                      </button>
                    </div>
                  )}

                  {!isProcessing && (
                    <button
                      type="button"
                      onClick={clearSelection}
                      aria-label="Remove selected video"
                      className="flex h-9 w-9 cursor-pointer items-center justify-center rounded-lg border border-slate-700 text-slate-400 hover:border-rose-400/50 hover:text-rose-300"
                    >
                      <X className="h-4 w-4" />
                    </button>
                  )}
                </div>
              </div>

              <div className="overflow-hidden rounded-xl border border-cyan-500/20 bg-black">
                {viewMode === 'processed' && processedVideoUrl ? (
                  <video
                    ref={playerVideoRef}
                    key={processedVideoUrl}
                    src={processedVideoUrl}
                    crossOrigin={processedVideoUrl.startsWith('blob:') ? undefined : 'anonymous'}
                    controls
                    className="aspect-video w-full"
                  />
                ) : (
                  <video
                    ref={playerVideoRef}
                    key={previewUrl ?? 'preview'}
                    src={previewUrl ?? undefined}
                    controls
                    onLoadedMetadata={(e) => {
                      const v = e.currentTarget;
                      setVideoMeta({
                        duration: v.duration || 0,
                        width: v.videoWidth || 0,
                        height: v.videoHeight || 0,
                      });
                    }}
                    className="aspect-video w-full"
                  />
                )}
              </div>

              <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
                <div className="flex flex-wrap items-center gap-2.5">
                  <button
                    type="button"
                    onClick={() => void startProcessing()}
                    disabled={isProcessing}
                    className="inline-flex cursor-pointer items-center gap-2 rounded-xl bg-cyan-400 px-5 py-2.5 text-xs font-bold text-slate-950 transition-colors hover:bg-cyan-300 disabled:opacity-50 whitespace-nowrap"
                  >
                    <Play className="h-4 w-4" />
                    <span>{isProcessing ? 'Processing Video...' : 'Run AI Detection & Tracking'}</span>
                  </button>

                  <button
                    type="button"
                    onClick={handleCaptureVideoFrame}
                    className="inline-flex cursor-pointer items-center gap-2 rounded-xl border border-cyan-400/35 bg-cyan-500/10 px-4 py-2.5 text-xs font-semibold text-cyan-200 transition-colors hover:bg-cyan-500/20 whitespace-nowrap"
                  >
                    <Camera className="h-4 w-4" />
                    <span>Capture Screenshot</span>
                  </button>

                  {isCompleted && processedVideoUrl && (
                    <>
                      <a
                        href={processedVideoUrl}
                        download={`tracked_${selectedFile.name.replace(/\.[^.]+$/, '')}.${downloadExt}`}
                        className="inline-flex items-center gap-2 rounded-xl border border-emerald-400/40 bg-emerald-500/15 px-4 py-2.5 text-xs font-semibold text-emerald-200 transition-colors hover:bg-emerald-500/25 whitespace-nowrap"
                      >
                        <Download className="h-4 w-4" />
                        <span>Download Processed Video</span>
                      </a>

                      <button
                        type="button"
                        onClick={() => {
                          if (job) {
                            setActiveTrackingSessionId(job.session_id);
                            setLiveTracks(job.active_tracks);
                          }
                          setActivePage('tracking');
                        }}
                        className="inline-flex cursor-pointer items-center gap-2 rounded-xl border border-violet-400/40 bg-violet-500/15 px-4 py-2.5 text-xs font-semibold text-violet-200 transition-colors hover:bg-violet-500/25 whitespace-nowrap"
                      >
                        <Radio className="h-4 w-4" />
                        <span>Inspect in 3D Arena</span>
                      </button>
                    </>
                  )}
                </div>
              </div>
            </div>
          )}

          {error && (
            <div className="flex items-start justify-between gap-4 rounded-xl border border-rose-500/35 bg-rose-950/30 px-4 py-3.5 text-xs text-rose-200">
              <div className="flex items-start gap-2.5">
                <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
                <span>{error}</span>
              </div>
              {activeEngine === 'fastapi' && (
                <button
                  type="button"
                  onClick={() => setSetupModalOpen(true)}
                  className="shrink-0 cursor-pointer rounded-md border border-rose-400/40 px-2.5 py-1 text-xs font-medium text-rose-100 hover:bg-rose-500/20"
                >
                  Setup Guide
                </button>
              )}
            </div>
          )}
        </div>

        <div className="space-y-5 xl:col-span-4">
          {isProcessing && (
            <div className="lab-panel rounded-2xl p-5">
              <div className="flex items-center justify-between">
                <h2 className="font-display text-base font-bold text-white">
                  Frame-by-Frame Inference
                </h2>
                <span className="font-mono-tabular text-sm font-semibold text-cyan-300">
                  {Math.round(job?.progress ?? 0)}%
                </span>
              </div>

              <div className="mt-3">
                <ProcessingCore3D
                  progress={job?.progress ?? 5}
                  accentTheme={settings.accentTheme}
                />
              </div>

              <div className="mt-4">
                <div className="h-2 w-full overflow-hidden rounded-full bg-slate-800">
                  <div
                    className="h-full rounded-full bg-gradient-to-r from-cyan-400 via-blue-500 to-violet-500 transition-all duration-300"
                    style={{ width: `${Math.min(100, Math.max(4, job?.progress ?? 5))}%` }}
                  />
                </div>
                <div className="mt-2.5 flex items-center justify-between font-mono-tabular text-xs text-slate-400">
                  <span>
                    Frame {job?.processed_frames ?? 0} / {job?.total_frames ?? '—'}
                  </span>
                  <span>Tracks: {job?.unique_tracks ?? 0}</span>
                </div>
              </div>
            </div>
          )}

          {isCompleted && job && (
            <div className="lab-panel rounded-2xl p-5">
              <div className="flex items-center gap-2 text-emerald-400">
                <CheckCircle2 className="h-5 w-5" />
                <h2 className="font-display text-base font-bold text-white">
                  Processing Complete
                </h2>
              </div>

              <div className="mt-4 grid grid-cols-2 gap-3">
                <div className="rounded-xl border border-slate-800 bg-[#030712] p-3">
                  <div className="text-xs text-slate-400">Total Detections</div>
                  <div className="mt-1 font-mono-tabular text-xl font-bold text-white">
                    {job.total_detections.toLocaleString()}
                  </div>
                </div>
                <div className="rounded-xl border border-slate-800 bg-[#030712] p-3">
                  <div className="text-xs text-slate-400">Unique Track IDs</div>
                  <div className="mt-1 font-mono-tabular text-xl font-bold text-cyan-300">
                    {job.unique_tracks.toLocaleString()}
                  </div>
                </div>
                <div className="rounded-xl border border-slate-800 bg-[#030712] p-3">
                  <div className="text-xs text-slate-400">Avg. Confidence</div>
                  <div className="mt-1 font-mono-tabular text-lg font-semibold text-blue-300">
                    {(job.average_confidence * 100).toFixed(1)}%
                  </div>
                </div>
                <div className="rounded-xl border border-slate-800 bg-[#030712] p-3">
                  <div className="text-xs text-slate-400">Frames Analyzed</div>
                  <div className="mt-1 font-mono-tabular text-lg font-semibold text-violet-300">
                    {job.processed_frames.toLocaleString()}
                  </div>
                </div>
                <div className="rounded-xl border border-slate-800 bg-[#030712] p-3">
                  <div className="text-xs text-slate-400">Unique People / Veh.</div>
                  <div className="mt-1 font-mono-tabular text-base font-semibold text-cyan-200">
                    {job.people_total_unique ?? 0} / {job.vehicle_total_unique ?? 0}
                  </div>
                </div>
                <div className="rounded-xl border border-slate-800 bg-[#030712] p-3">
                  <div className="text-xs text-slate-400">Line IN / OUT</div>
                  <div className="mt-1 font-mono-tabular text-base font-semibold">
                    <span className="text-emerald-400">{job.entry_count ?? 0}</span>
                    <span className="mx-1 text-slate-600">/</span>
                    <span className="text-rose-400">{job.exit_count ?? 0}</span>
                  </div>
                </div>
              </div>

              {job.vehicle_breakdown_unique && (
                <div className="mt-3 grid grid-cols-4 gap-2 text-center font-mono-tabular text-[11px]">
                  <div className="rounded-lg border border-slate-800 bg-[#030712] py-1.5">
                    <div className="text-slate-400">Cars</div>
                    <div className="font-bold text-blue-400">{job.vehicle_breakdown_unique.car}</div>
                  </div>
                  <div className="rounded-lg border border-slate-800 bg-[#030712] py-1.5">
                    <div className="text-slate-400">Bikes</div>
                    <div className="font-bold text-cyan-400">{job.vehicle_breakdown_unique.bike}</div>
                  </div>
                  <div className="rounded-lg border border-slate-800 bg-[#030712] py-1.5">
                    <div className="text-slate-400">Buses</div>
                    <div className="font-bold text-amber-400">{job.vehicle_breakdown_unique.bus}</div>
                  </div>
                  <div className="rounded-lg border border-slate-800 bg-[#030712] py-1.5">
                    <div className="text-slate-400">Trucks</div>
                    <div className="font-bold text-violet-400">{job.vehicle_breakdown_unique.truck}</div>
                  </div>
                </div>
              )}

              {Object.keys(job.category_counts || {}).length > 0 && (
                <div className="mt-4 border-t border-slate-800 pt-3.5">
                  <div className="text-xs font-medium text-slate-300">Category Breakdown</div>
                  <div className="mt-2 space-y-1.5">
                    {Object.entries(job.category_counts || {}).map(([cat, count]) => (
                      <div key={cat} className="flex items-center justify-between text-xs">
                        <span className="capitalize text-slate-300">{cat}</span>
                        <span
                          className="font-mono-tabular font-semibold"
                          style={{ color: getCategoryColor(cat) }}
                        >
                          {count}
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          )}

          <div className="lab-panel rounded-2xl p-5">
            <h2 className="font-display text-base font-bold text-white">Inference Parameters</h2>
            <div className="mt-4 space-y-4">
              <div>
                <label htmlFor="upload-yolo-model" className="block text-xs font-medium text-slate-300">
                  YOLO Model
                </label>
                <select
                  id="upload-yolo-model"
                  value={settings.yoloModel}
                  onChange={(e) =>
                    updateSettings({ yoloModel: e.target.value as YoloModelOption })
                  }
                  disabled={isProcessing}
                  className="mt-1.5 w-full rounded-lg border border-slate-700 bg-[#030712] px-3 py-2 text-xs text-slate-100 focus:border-cyan-400 focus:outline-none"
                >
                  <option value="yolo11n.pt">YOLO11n (Nano · Recommended Default)</option>
                  <option value="yolo11s.pt">YOLO11s (Small · Balanced)</option>
                  <option value="yolo11m.pt">YOLO11m (Medium · High Accuracy)</option>
                  <option value="yolo11l.pt">YOLO11l (Large)</option>
                  <option value="yolo11x.pt">YOLO11x (Extra Large)</option>
                  <option value="yolov8n.pt">YOLOv8n (Nano · Fastest)</option>
                  <option value="yolov8s.pt">YOLOv8s (Small · Balanced)</option>
                  <option value="yolov8m.pt">YOLOv8m (Medium · High Accuracy)</option>
                  <option value="yolov8l.pt">YOLOv8l (Large)</option>
                  <option value="yolov8x.pt">YOLOv8x (Extra Large)</option>
                </select>
              </div>

              <div>
                <label className="block text-xs font-medium text-slate-300">
                  Multi-Object Tracker
                </label>
                <div className="mt-1.5 grid grid-cols-2 gap-2">
                  {(['botsort', 'bytetrack'] as TrackerAlgorithm[]).map((algo) => (
                    <button
                      key={algo}
                      type="button"
                      disabled={isProcessing}
                      onClick={() => updateSettings({ trackerAlgorithm: algo })}
                      className={`cursor-pointer rounded-lg border px-3 py-2 text-xs font-semibold transition-colors ${
                        settings.trackerAlgorithm === algo
                          ? 'border-cyan-400/50 bg-cyan-500/15 text-cyan-200'
                          : 'border-slate-800 bg-[#030712] text-slate-400 hover:text-white'
                      }`}
                    >
                      {algo === 'botsort' ? 'BoT-SORT' : 'ByteTrack'}
                    </button>
                  ))}
                </div>
              </div>

              <div>
                <div className="flex items-center justify-between text-xs">
                  <label htmlFor="upload-conf-slider" className="font-medium text-slate-300">
                    Confidence Threshold
                  </label>
                  <span className="font-mono-tabular text-cyan-300">
                    {Math.round(settings.confidenceThreshold * 100)}%
                  </span>
                </div>
                <input
                  id="upload-conf-slider"
                  type="range"
                  min={0.1}
                  max={0.95}
                  step={0.05}
                  disabled={isProcessing}
                  value={settings.confidenceThreshold}
                  onChange={(e) =>
                    updateSettings({ confidenceThreshold: parseFloat(e.target.value) })
                  }
                  className="mt-2 w-full accent-cyan-400"
                />
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
