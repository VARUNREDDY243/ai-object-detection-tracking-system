import React, { useEffect, useState } from 'react';
import { Check, Copy, RefreshCw, Server, Terminal, X } from 'lucide-react';
import { useVision } from '../../context/VisionContext';

const SETUP_COMMANDS = `cd backend
python -m venv venv
# Windows: venv\\Scripts\\activate
# macOS/Linux:
source venv/bin/activate
pip install -r requirements.txt
uvicorn main:app --reload --host 0.0.0.0 --port 8000`;

export function BackendSetupModal() {
  const {
    setupModalOpen,
    setSetupModalOpen,
    settings,
    updateSettings,
    activeEngine,
    health,
    refreshHealth,
  } = useVision();
  const [urlInput, setUrlInput] = useState(settings.backendUrl);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    setUrlInput(settings.backendUrl);
  }, [settings.backendUrl]);

  if (!setupModalOpen) return null;

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(SETUP_COMMANDS);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    } catch {
      // clipboard fallback ignored
    }
  };

  const handleSaveAndTest = async (e: React.FormEvent) => {
    e.preventDefault();
    const trimmed = urlInput.trim().replace(/\/+$/, '');
    if (!trimmed) return;
    updateSettings({ backendUrl: trimmed, inferenceEngine: 'fastapi' });
    await refreshHealth(trimmed, 'fastapi');
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4"
      role="dialog"
      aria-modal="true"
      aria-labelledby="backend-setup-title"
    >
      <div className="lab-panel w-full max-w-2xl rounded-2xl p-6 text-slate-100">
        <div className="flex items-start justify-between gap-4">
          <div className="flex items-center gap-3">
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border border-cyan-500/30 bg-cyan-500/10 text-cyan-300">
              <Server className="h-5 w-5" />
            </div>
            <div>
              <h2 id="backend-setup-title" className="font-display text-lg font-bold text-white">
                Python FastAPI &amp; YOLOv8 Backend Setup
              </h2>
              <p className="text-xs text-slate-400">
                Real object detection, ByteTrack / BoT-SORT tracking, and SQLite session persistence
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={() => setSetupModalOpen(false)}
            aria-label="Close setup modal"
            className="flex h-9 w-9 cursor-pointer items-center justify-center rounded-lg text-slate-400 hover:bg-slate-800 hover:text-white"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        {/* Connection URL & test */}
        <form onSubmit={handleSaveAndTest} className="mt-5">
          <label htmlFor="backend-url-input" className="block text-xs font-medium text-slate-300">
            FastAPI Server Endpoint URL
          </label>
          <div className="mt-1.5 flex flex-col gap-2 sm:flex-row">
            <input
              id="backend-url-input"
              type="url"
              value={urlInput}
              onChange={(e) => setUrlInput(e.target.value)}
              placeholder="http://localhost:8000"
              className="flex-1 rounded-lg border border-slate-700 bg-[#030712] px-3.5 py-2 font-mono text-sm text-slate-100 placeholder-slate-500 focus:border-cyan-400 focus:outline-none"
            />
            <button
              type="submit"
              disabled={health.checking}
              className="flex cursor-pointer items-center justify-center gap-2 rounded-lg bg-cyan-500 px-4 py-2 text-sm font-semibold text-slate-950 transition-colors hover:bg-cyan-400 disabled:opacity-60 whitespace-nowrap"
            >
              <RefreshCw className={`h-4 w-4 ${health.checking ? 'animate-spin' : ''}`} />
              <span>Test Connection</span>
            </button>
          </div>
          <div className="mt-2 flex flex-wrap items-center gap-2 text-xs">
            <span className="text-slate-400">Status:</span>
            <span
              className={
                health.connected
                  ? 'font-medium text-emerald-400'
                  : 'font-medium text-rose-400'
              }
            >
              {health.connected
                ? `Connected (${health.modelLoaded ?? 'YOLOv8'} on ${health.device ?? 'CPU'})`
                : `Disconnected${health.errorMessage ? ` — ${health.errorMessage}` : ''}`}
            </span>
          </div>
        </form>

        {/* Terminal commands */}
        <div className="mt-5">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2 text-xs font-medium text-slate-300">
              <Terminal className="h-4 w-4 text-cyan-400" />
              <span>Start the Backend Locally</span>
            </div>
            <button
              type="button"
              onClick={handleCopy}
              className="flex cursor-pointer items-center gap-1.5 rounded-md border border-slate-700 px-2.5 py-1 text-xs text-slate-300 hover:border-cyan-400/50 hover:text-white"
            >
              {copied ? <Check className="h-3.5 w-3.5 text-emerald-400" /> : <Copy className="h-3.5 w-3.5" />}
              <span>{copied ? 'Copied' : 'Copy Commands'}</span>
            </button>
          </div>
          <pre className="mt-2 overflow-x-auto rounded-xl border border-slate-800 bg-[#02050d] p-4 font-mono text-xs leading-relaxed text-cyan-200">
            {SETUP_COMMANDS}
          </pre>
        </div>

        <div className="mt-4 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
          <span>
            Active engine:{' '}
            <strong className="text-cyan-300">
              {activeEngine === 'fastapi' ? 'Python FastAPI YOLOv8' : 'Built-in Neural Engine'}
            </strong>{' '}
            · Swagger docs at{' '}
            <code className="font-mono text-cyan-300">{settings.backendUrl}/docs</code>
          </span>
          <div className="flex items-center gap-2">
            {activeEngine === 'fastapi' && (
              <button
                type="button"
                onClick={() => {
                  updateSettings({ inferenceEngine: 'builtin' });
                  setSetupModalOpen(false);
                }}
                className="cursor-pointer rounded-lg border border-cyan-500/40 bg-cyan-500/15 px-3 py-2 text-xs font-medium text-cyan-200 hover:bg-cyan-500/25"
              >
                Use Built-in Engine
              </button>
            )}
            <button
              type="button"
              onClick={() => setSetupModalOpen(false)}
              className="cursor-pointer rounded-lg border border-slate-700 px-4 py-2 text-xs font-medium text-slate-200 hover:border-slate-500 hover:text-white"
            >
              Done
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
