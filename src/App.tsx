import React, { useState } from 'react';
import { AnimatePresence, motion } from 'motion/react';
import { VisionProvider, useVision } from './context/VisionContext';
import { Sidebar } from './components/layout/Sidebar';
import { BackendSetupModal } from './components/ui/BackendSetupModal';
import { SceneErrorBoundary } from './components/three/SceneErrorBoundary';
import { HomeDashboard } from './pages/HomeDashboard';
import { LiveDetectionPage } from './pages/LiveDetectionPage';
import { VideoUploadPage } from './pages/VideoUploadPage';
import { ObjectTrackingPage } from './pages/ObjectTrackingPage';
import { AnalyticsPage } from './pages/AnalyticsPage';
import { DetectionHistoryPage } from './pages/DetectionHistoryPage';
import { SettingsPage } from './pages/SettingsPage';

function WorkspaceShell() {
  const { activePage } = useVision();
  const [mobileOpen, setMobileOpen] = useState(false);

  const renderPage = () => {
    switch (activePage) {
      case 'live':
        return <LiveDetectionPage />;
      case 'upload':
        return <VideoUploadPage />;
      case 'tracking':
        return <ObjectTrackingPage />;
      case 'analytics':
        return <AnalyticsPage />;
      case 'history':
        return <DetectionHistoryPage />;
      case 'settings':
        return <SettingsPage />;
      case 'home':
      default:
        return <HomeDashboard />;
    }
  };

  return (
    <div className="min-h-screen bg-[#030712] text-slate-100">
      <Sidebar
        mobileOpen={mobileOpen}
        onCloseMobile={() => setMobileOpen(false)}
        onOpenMobile={() => setMobileOpen(true)}
      />

      <main className="min-h-screen pt-16 lg:pl-64 lg:pt-0">
        <div className="mx-auto max-w-[1440px] px-4 py-6 sm:px-6 lg:px-8">
          <AnimatePresence mode="wait">
            <motion.div
              key={activePage}
              initial={{ opacity: 0, y: 8 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -6 }}
              transition={{ duration: 0.18, ease: [0.16, 1, 0.3, 1] }}
            >
              {renderPage()}
            </motion.div>
          </AnimatePresence>
        </div>
      </main>

      <BackendSetupModal />
    </div>
  );
}

export default function App() {
  return (
    <SceneErrorBoundary fallbackTitle="VisionLab 3D Workspace Recovery">
      <VisionProvider>
        <WorkspaceShell />
      </VisionProvider>
    </SceneErrorBoundary>
  );
}
