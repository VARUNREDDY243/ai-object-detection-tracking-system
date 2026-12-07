import React from 'react';
import { AlertTriangle, RefreshCw } from 'lucide-react';

interface SceneErrorBoundaryProps {
  children: React.ReactNode;
  fallbackTitle?: string;
}

interface SceneErrorBoundaryState {
  hasError: boolean;
  message: string;
}

export class SceneErrorBoundary extends React.Component<
  SceneErrorBoundaryProps,
  SceneErrorBoundaryState
> {
  constructor(props: SceneErrorBoundaryProps) {
    super(props);
    this.state = { hasError: false, message: '' };
  }

  static getDerivedStateFromError(error: Error): SceneErrorBoundaryState {
    return {
      hasError: true,
      message: error?.message || 'Unable to initialize WebGL 3D viewport.',
    };
  }

  componentDidCatch() {
    // Error captured cleanly in state for graceful fallback rendering
  }

  handleRetry = () => {
    this.setState({ hasError: false, message: '' });
  };

  render() {
    if (this.state.hasError) {
      return (
        <div className="lab-grid-bg flex h-full min-h-[220px] w-full flex-col items-center justify-center rounded-xl border border-cyan-500/20 bg-[#030712] p-6 text-center">
          <AlertTriangle className="h-7 w-7 text-amber-400" />
          <p className="mt-3 font-display text-sm font-bold text-white">
            {this.props.fallbackTitle || '3D Viewport Fallback'}
          </p>
          <p className="mt-1 max-w-sm text-xs text-slate-400">
            {this.state.message}
          </p>
          <button
            type="button"
            onClick={this.handleRetry}
            className="mt-4 inline-flex cursor-pointer items-center gap-1.5 rounded-lg border border-cyan-500/35 bg-cyan-500/10 px-3.5 py-1.5 text-xs font-medium text-cyan-200 hover:bg-cyan-500/20"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            <span>Reload 3D Scene</span>
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}
