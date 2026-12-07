import React from 'react';
import {
  Activity,
  BarChart3,
  Camera,
  Clock,
  Cpu,
  Film,
  Home,
  Menu,
  Radio,
  RefreshCw,
  Settings,
  X,
} from 'lucide-react';
import { useVision } from '../../context/VisionContext';
import type { NavPage } from '../../types/vision';

const NAV_ITEMS: Array<{
  id: NavPage;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
}> = [
  { id: 'home', label: 'Home Dashboard', icon: Home },
  { id: 'live', label: 'Live Detection', icon: Camera },
  { id: 'upload', label: 'Upload Video', icon: Film },
  { id: 'tracking', label: 'Object Tracking', icon: Radio },
  { id: 'analytics', label: 'Analytics', icon: BarChart3 },
  { id: 'history', label: 'Detection History', icon: Clock },
  { id: 'settings', label: 'Settings', icon: Settings },
];

interface SidebarProps {
  mobileOpen: boolean;
  onCloseMobile: () => void;
  onOpenMobile: () => void;
}

export function Sidebar({ mobileOpen, onCloseMobile, onOpenMobile }: SidebarProps) {
  const { activePage, setActivePage, activeEngine, health, refreshHealth, setSetupModalOpen } =
    useVision();

  const handleSelect = (page: NavPage) => {
    setActivePage(page);
    onCloseMobile();
  };

  const navContent = (
    <div className="flex h-full flex-col justify-between px-4 py-6">
      <div>
        {/* Brand header */}
        <div className="mb-8 flex items-center justify-between px-2">
          <button
            type="button"
            onClick={() => handleSelect('home')}
            className="flex cursor-pointer items-center gap-3 text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400 rounded-lg"
          >
            <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border border-cyan-400/35 bg-cyan-500/10 text-cyan-300 shadow-[0_0_20px_-4px_var(--lab-glow)]">
              <Cpu className="h-5 w-5" />
            </div>
            <div className="min-w-0">
              <div className="font-display text-base font-bold tracking-wide text-white whitespace-nowrap">
                VisionLab 3D
              </div>
              <div className="text-xs text-slate-400 whitespace-nowrap">
                YOLO · ByteTrack Lab
              </div>
            </div>
          </button>

          <button
            type="button"
            onClick={onCloseMobile}
            aria-label="Close navigation"
            className="flex h-9 w-9 items-center justify-center rounded-lg text-slate-400 hover:bg-slate-800/70 hover:text-white lg:hidden"
          >
            <X className="h-5 w-5" />
          </button>
        </div>

        {/* Navigation links */}
        <nav aria-label="Main navigation" className="space-y-1.5">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = activePage === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => handleSelect(item.id)}
                className={`group relative flex w-full cursor-pointer items-center gap-3 rounded-xl px-3.5 py-2.5 text-sm font-medium transition-all duration-150 whitespace-nowrap focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-cyan-400 ${
                  isActive
                    ? 'border border-cyan-400/35 bg-cyan-500/12 text-white shadow-[0_0_24px_-8px_var(--lab-glow)]'
                    : 'border border-transparent text-slate-400 hover:bg-slate-900/70 hover:text-slate-100'
                }`}
              >
                <Icon
                  className={`h-4 w-4 shrink-0 transition-colors ${
                    isActive ? 'text-cyan-300' : 'text-slate-500 group-hover:text-cyan-300'
                  }`}
                />
                <span className="truncate">{item.label}</span>
              </button>
            );
          })}
        </nav>
      </div>

      {/* Real Vision Engine Connection Card */}
      <div className="mt-6 rounded-xl border border-slate-800/90 bg-[#050d1e]/90 p-3.5">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-xs font-medium text-slate-300">
            <Activity
              className={`h-3.5 w-3.5 shrink-0 ${
                health.connected
                  ? 'text-emerald-400'
                  : health.checking
                    ? 'text-amber-400'
                    : 'text-rose-400'
              }`}
            />
            <span className="whitespace-nowrap">
              {activeEngine === 'fastapi' ? 'FastAPI Engine' : 'Neural Engine'}
            </span>
          </div>
          <span
            className={`font-mono-tabular text-xs font-medium ${
              health.connected
                ? 'text-emerald-400'
                : health.checking
                  ? 'text-amber-300'
                  : 'text-rose-400'
            }`}
          >
            {health.connected ? 'Ready' : health.checking ? 'Checking' : 'Offline'}
          </span>
        </div>

        <p className="mt-2 text-xs leading-relaxed text-slate-400">
          {health.connected
            ? `${health.modelLoaded ?? 'Neural Vision'} · ${health.trackerActive ?? 'ByteTrack'}`
            : 'Start the Python FastAPI server or use the Built-in Neural Engine.'}
        </p>

        <div className="mt-3 flex items-center gap-2">
          <button
            type="button"
            onClick={() => void refreshHealth()}
            disabled={health.checking}
            className="flex flex-1 cursor-pointer items-center justify-center gap-1.5 rounded-lg border border-slate-700/80 bg-slate-900/80 px-2.5 py-1.5 text-xs font-medium text-slate-200 transition-colors hover:border-cyan-400/50 hover:text-white disabled:opacity-50 whitespace-nowrap"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${health.checking ? 'animate-spin' : ''}`} />
            <span>Check</span>
          </button>
          <button
            type="button"
            onClick={() => setSetupModalOpen(true)}
            className="flex-1 cursor-pointer rounded-lg border border-cyan-500/35 bg-cyan-500/10 px-2.5 py-1.5 text-xs font-medium text-cyan-200 transition-colors hover:bg-cyan-500/20 whitespace-nowrap"
          >
            FastAPI Guide
          </button>
        </div>
      </div>
    </div>
  );

  return (
    <>
      {/* Mobile top bar toggle (<= 56px height, keeps mobile sticky budget minimal) */}
      <div className="fixed inset-x-0 top-0 z-30 flex h-14 items-center justify-between border-b border-slate-800/80 bg-[#030712]/95 px-4 lg:hidden">
        <button
          type="button"
          onClick={onOpenMobile}
          aria-label="Open navigation"
          className="flex h-10 w-10 items-center justify-center rounded-lg border border-slate-800 text-slate-200 hover:border-cyan-400/50"
        >
          <Menu className="h-5 w-5" />
        </button>
        <span className="font-display text-sm font-bold tracking-wide text-white whitespace-nowrap">
          VisionLab 3D
        </span>
        <button
          type="button"
          onClick={() => setSetupModalOpen(true)}
          className={`rounded-lg border px-2.5 py-1.5 text-xs font-medium whitespace-nowrap ${
            health.connected
              ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-300'
              : 'border-rose-500/30 bg-rose-500/10 text-rose-300'
          }`}
        >
          {health.connected ? 'Connected' : 'Backend Setup'}
        </button>
      </div>

      {/* Mobile slide-over backdrop */}
      {mobileOpen && (
        <div
          className="fixed inset-0 z-40 bg-black/70 lg:hidden"
          onClick={onCloseMobile}
          aria-hidden="true"
        />
      )}

      {/* Mobile slide-over sidebar */}
      <aside
        className={`fixed inset-y-0 left-0 z-50 w-68 border-r border-cyan-500/15 bg-[#040917] transition-transform duration-200 lg:hidden ${
          mobileOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        {navContent}
      </aside>

      {/* Desktop persistent sidebar */}
      <aside className="hidden lg:fixed lg:inset-y-0 lg:left-0 lg:z-30 lg:block lg:w-64 lg:border-r lg:border-cyan-500/15 lg:bg-[#040917]/95">
        {navContent}
      </aside>
    </>
  );
}
