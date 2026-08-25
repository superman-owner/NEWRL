import React, { useState, useEffect } from 'react';
import ThreeCanvas from './components/ThreeCanvas';
import TelemetryPanels from './components/TelemetryPanels';
import PlaybackControls from './components/PlaybackControls';
import RecommenderModal from './components/RecommenderModal';
import rawData from './data/simulationData.json';

export default function App() {
  // Modes: 'network' (Phase 4), 'regime' (Phase 1), 'statarb' (Phase 2), 'risk' (Phase 3)
  const [mode, setMode] = useState('network');
  const [isPlaying, setIsPlaying] = useState(true);
  const [currentIndex, setCurrentIndex] = useState(0);
  const [playbackSpeed, setPlaybackSpeed] = useState(2);
  const [liveData, setLiveData] = useState(null);
  
  // Asset Selection & AI Recommender States
  const [activeSymbol, setActiveSymbol] = useState('XAUUSD');
  const [isRecommenderOpen, setIsRecommenderOpen] = useState(false);
  const [symbolsList, setSymbolsList] = useState([
    'XAUUSD', 'EURUSD', 'GBPUSD', 'USDJPY', 'AUDUSD', 'USDCAD', 'USDCHF'
  ]);

  const dataset = rawData || { metadata: {}, topology: {}, bars: [] };
  const bars = dataset.bars || [];
  const totalBars = bars.length;
  const currentBar = bars[currentIndex] || bars[0];

  // Fetch Available Symbols & Live Telemetry
  useEffect(() => {
    const fetchSymbols = async () => {
      try {
        const res = await fetch('/api/symbols');
        if (res.ok) {
          const json = await res.json();
          if (json.symbols && json.symbols.length > 0) {
            setSymbolsList(json.symbols);
          }
        }
      } catch (err) {}
    };

    fetchSymbols();

    const fetchLive = async () => {
      try {
        const res = await fetch('/api/live');
        if (res.ok) {
          const json = await res.json();
          setLiveData(json);
          if (json.active_target_symbol && !activeSymbol) {
            setActiveSymbol(json.active_target_symbol);
          }
        }
      } catch (err) {
        // Silently ignore if offline
      }
    };

    fetchLive();
    const liveInterval = setInterval(fetchLive, 2500);
    return () => clearInterval(liveInterval);
  }, []);

  // Handle Command Center Actions
  const handleSendCommand = async (action, extraData = {}) => {
    try {
      const res = await fetch('/api/command', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ action, ...extraData })
      });
      if (res.ok) {
        const json = await res.json();
        // Refresh live data immediately
        const liveRes = await fetch('/api/live');
        if (liveRes.ok) setLiveData(await liveRes.json());
      }
    } catch (err) {
      console.error('Command failed:', err);
    }
  };

  // Handle Select Symbol
  const handleSelectSymbol = (sym) => {
    setActiveSymbol(sym);
    handleSendCommand('SELECT_ASSET', { symbol: sym });
  };

  // Simulation Playback Timer
  useEffect(() => {
    if (!isPlaying || totalBars === 0) return;

    const intervalMs = Math.max(25, Math.floor(300 / playbackSpeed));

    const timer = setInterval(() => {
      setCurrentIndex((prev) => {
        if (prev >= totalBars - 1) {
          setIsPlaying(false);
          return prev;
        }
        return prev + 1;
      });
    }, intervalMs);

    return () => clearInterval(timer);
  }, [isPlaying, playbackSpeed, totalBars]);

  return (
    <main className="relative w-screen h-screen bg-slate-950 overflow-hidden select-none">
      {/* 3D WebGL Canvas Layer */}
      <ThreeCanvas
        mode={mode}
        currentBar={currentBar}
        metadata={dataset.metadata}
        topology={dataset.topology}
      />

      {/* Cybernetic Telemetry HUD Panels & Live Command Controls */}
      <TelemetryPanels
        mode={mode}
        setMode={setMode}
        currentBar={currentBar}
        metadata={dataset.metadata}
        topology={dataset.topology}
        bars={bars}
        currentIndex={currentIndex}
        liveData={liveData}
        onSendCommand={handleSendCommand}
        onOpenRecommender={() => setIsRecommenderOpen(true)}
        activeSymbol={activeSymbol}
        onSelectSymbol={handleSelectSymbol}
        symbols={symbolsList}
      />

      {/* Simulation Playback Transport Bar */}
      <PlaybackControls
        isPlaying={isPlaying}
        setIsPlaying={setIsPlaying}
        currentIndex={currentIndex}
        setCurrentIndex={setCurrentIndex}
        totalBars={totalBars}
        playbackSpeed={playbackSpeed}
        setPlaybackSpeed={setPlaybackSpeed}
      />

      {/* AI Quant Asset Recommender Modal */}
      <RecommenderModal
        isOpen={isRecommenderOpen}
        onClose={() => setIsRecommenderOpen(false)}
        activeSymbol={activeSymbol}
        onSelectAsset={handleSelectSymbol}
        symbols={symbolsList}
      />
    </main>
  );
}
