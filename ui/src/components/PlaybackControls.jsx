import React from 'react';
import { Play, Pause, SkipBack, SkipForward, RotateCcw, FastForward } from 'lucide-react';

export default function PlaybackControls({
  isPlaying,
  setIsPlaying,
  currentIndex,
  setCurrentIndex,
  totalBars,
  playbackSpeed,
  setPlaybackSpeed
}) {
  const speeds = [1, 2, 5, 10, 20];

  const handleSeek = (e) => {
    const val = parseInt(e.target.value, 10);
    setCurrentIndex(val);
  };

  const handleStepBack = () => {
    setIsPlaying(false);
    setCurrentIndex((prev) => Math.max(0, prev - 1));
  };

  const handleStepForward = () => {
    setIsPlaying(false);
    setCurrentIndex((prev) => Math.min(totalBars - 1, prev + 1));
  };

  const handleReset = () => {
    setIsPlaying(false);
    setCurrentIndex(0);
  };

  return (
    <div className="absolute bottom-4 left-4 right-4 h-20 glass-panel rounded-xl px-6 flex items-center justify-between border border-cyan-500/20 shadow-2xl z-20">
      {/* Left Transport Buttons */}
      <div className="flex items-center gap-3">
        <button
          onClick={handleReset}
          title="Reset Simulation"
          className="p-2.5 rounded-lg bg-slate-900/80 hover:bg-slate-800 text-slate-400 hover:text-white transition-all border border-slate-800"
        >
          <RotateCcw className="w-4 h-4" />
        </button>

        <button
          onClick={handleStepBack}
          title="Step Backward (1 Bar)"
          className="p-2.5 rounded-lg bg-slate-900/80 hover:bg-slate-800 text-slate-400 hover:text-white transition-all border border-slate-800"
        >
          <SkipBack className="w-4 h-4" />
        </button>

        <button
          onClick={() => setIsPlaying(!isPlaying)}
          title={isPlaying ? 'Pause Simulation' : 'Play Simulation'}
          className="px-5 py-2.5 rounded-lg bg-gradient-to-r from-cyan-500 to-indigo-600 hover:from-cyan-400 hover:to-indigo-500 text-slate-950 font-bold font-orbitron text-xs flex items-center gap-2 shadow-lg shadow-cyan-500/30 transition-all active:scale-95"
        >
          {isPlaying ? (
            <>
              <Pause className="w-4 h-4 text-slate-950 fill-current" /> PAUSE
            </>
          ) : (
            <>
              <Play className="w-4 h-4 text-slate-950 fill-current" /> SIMULATE
            </>
          )}
        </button>

        <button
          onClick={handleStepForward}
          title="Step Forward (1 Bar)"
          className="p-2.5 rounded-lg bg-slate-900/80 hover:bg-slate-800 text-slate-400 hover:text-white transition-all border border-slate-800"
        >
          <SkipForward className="w-4 h-4" />
        </button>
      </div>

      {/* Center Timeline Scrubber */}
      <div className="flex-1 max-w-xl mx-8 flex flex-col gap-1.5">
        <div className="flex justify-between text-[11px] font-mono text-slate-400">
          <span>PROGRESS</span>
          <span className="text-cyan-400 font-bold">
            BAR {currentIndex + 1} / {totalBars} ({(((currentIndex + 1) / totalBars) * 100).toFixed(1)}%)
          </span>
        </div>
        <input
          type="range"
          min="0"
          max={totalBars - 1}
          value={currentIndex}
          onChange={handleSeek}
          className="w-full h-1.5 bg-slate-900 rounded-lg appearance-none cursor-pointer accent-cyan-400 hover:accent-cyan-300 transition-all"
        />
      </div>

      {/* Right Speed Multiplier */}
      <div className="flex items-center gap-2 font-mono text-xs">
        <span className="text-slate-500 text-[10px] uppercase flex items-center gap-1">
          <FastForward className="w-3.5 h-3.5 text-cyan-400" /> SPEED:
        </span>
        <div className="flex items-center bg-slate-900/90 rounded-lg p-1 border border-slate-800">
          {speeds.map((s) => (
            <button
              key={s}
              onClick={() => setPlaybackSpeed(s)}
              className={`px-2 py-1 rounded text-[11px] font-bold transition-all ${
                playbackSpeed === s
                  ? 'bg-cyan-500 text-slate-950 shadow-sm'
                  : 'text-slate-400 hover:text-white'
              }`}
            >
              {s}x
            </button>
          ))}
        </div>
      </div>
    </div>
  );
}
