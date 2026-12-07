import type { AccentTheme, TrackingCategoryGroup } from '../types/vision';

let cachedSoftwareGl: boolean | null = null;

export function detectSoftwareWebGL(): boolean {
  if (cachedSoftwareGl !== null) return cachedSoftwareGl;
  if (typeof document === 'undefined') {
    cachedSoftwareGl = false;
    return false;
  }
  try {
    const canvas = document.createElement('canvas');
    const gl = canvas.getContext('webgl2') || canvas.getContext('webgl');
    if (!gl) {
      cachedSoftwareGl = true;
      return true;
    }
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    const param = ext ? ext.UNMASKED_RENDERER_WEBGL : gl.RENDERER;
    const renderer = String(gl.getParameter(param) ?? '');
    gl.getExtension('WEBGL_lose_context')?.loseContext();
    cachedSoftwareGl = /SwiftShader|llvmpipe|softpipe|Software|Basic Render/i.test(renderer);
    return cachedSoftwareGl;
  } catch {
    cachedSoftwareGl = true;
    return true;
  }
}

export function getAccentColors(theme: AccentTheme): {
  primary: string;
  secondary: string;
  tertiary: string;
  glow: string;
} {
  switch (theme) {
    case 'cobalt':
      return {
        primary: '#3b82f6',
        secondary: '#06b6d4',
        tertiary: '#6366f1',
        glow: '#60a5fa',
      };
    case 'violet':
      return {
        primary: '#8b5cf6',
        secondary: '#38bdf8',
        tertiary: '#c084fc',
        glow: '#a78bfa',
      };
    case 'cyan':
    default:
      return {
        primary: '#06b6d4',
        secondary: '#3b82f6',
        tertiary: '#8b5cf6',
        glow: '#22d3ee',
      };
  }
}

export const CATEGORY_COLORS: Record<Exclude<TrackingCategoryGroup, 'all'>, string> = {
  person: '#22d3ee',
  car: '#3b82f6',
  bike: '#10b981',
  bus: '#f59e0b',
  truck: '#a855f7',
  animal: '#f43f5e',
  other: '#94a3b8',
};

export const CATEGORY_LABELS: Record<TrackingCategoryGroup, string> = {
  all: 'All Objects',
  person: 'People',
  car: 'Cars',
  bike: 'Bikes',
  bus: 'Buses',
  truck: 'Trucks',
  animal: 'Animals',
  other: 'Other',
};

export function getCategoryColor(category: string): string {
  return CATEGORY_COLORS[category as Exclude<TrackingCategoryGroup, 'all'>] ?? '#38bdf8';
}
