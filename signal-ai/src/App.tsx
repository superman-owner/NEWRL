import React, { useState } from 'react';
import { HeaderNav } from './components/HeaderNav';
import { SignalFeedView } from './components/SignalFeedView';
import { SignalDashboardView } from './components/SignalDashboardView';
import { RLTrainerStudio } from './components/RLTrainerStudio';
import { FloatingAiDock } from './components/FloatingAiDock';
import type { AuthUser } from './components/AuthGate';

interface AppProps {
  user: AuthUser;
  onLogout: () => Promise<void>;
}

export const App: React.FC<AppProps> = ({ user, onLogout }) => {
  const [activeTab, setActiveTab] = useState<'dashboard' | 'signal-feed' | 'rl-studio'>('dashboard');

  return (
    <div className="relative min-h-screen bg-[#070609] text-slate-100 p-3 sm:p-6 lg:p-8 font-sans overflow-x-hidden selection:bg-orange-500 selection:text-white">
      
      {/* 1. Ambient Warm Sunset Lava Glows in Background */}
      <div 
        className="absolute top-0 left-1/4 -translate-x-1/2 w-[650px] h-[450px] pointer-events-none rounded-full"
        style={{
          background: 'radial-gradient(circle, rgba(255, 69, 0, 0.22) 0%, rgba(216, 67, 21, 0.08) 40%, transparent 70%)',
          filter: 'blur(90px)',
        }}
      />
      <div 
        className="absolute top-0 right-10 w-[500px] h-[400px] pointer-events-none rounded-full"
        style={{
          background: 'radial-gradient(circle, rgba(255, 110, 64, 0.16) 0%, rgba(255, 87, 34, 0.05) 45%, transparent 70%)',
          filter: 'blur(90px)',
        }}
      />

      {/* 2. Main Tablet / Monitor Container Frame */}
      <div className="signal-device-frame relative w-full max-w-[1400px] mx-auto p-4 sm:p-8 lg:p-10 overflow-hidden">
        
        {/* Header Navigation */}
        <HeaderNav
          activeTab={activeTab}
          onChangeTab={setActiveTab}
          user={user}
          onLogout={onLogout}
        />

        {/* View Routing */}
        {activeTab === 'signal-feed' && <SignalFeedView />}
        {activeTab === 'rl-studio' && <RLTrainerStudio />}
        {activeTab === 'dashboard' && (
          <SignalDashboardView
            onViewFeed={() => setActiveTab('signal-feed')}
          />
        )}

        {/* Floating AI Assistant Dock */}
        <FloatingAiDock />

      </div>

    </div>
  );
};

export default App;
