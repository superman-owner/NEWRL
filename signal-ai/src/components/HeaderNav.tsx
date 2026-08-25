import React from 'react';
import { 
  Home, 
  Zap, 
  CreditCard, 
  Calendar, 
  BarChart2, 
  Star, 
  Moon, 
  Wallet,
  LogOut,
} from 'lucide-react';
import type { AuthUser } from './AuthGate';

interface HeaderNavProps {
  activeTab: 'dashboard' | 'signal-feed' | 'rl-studio';
  onChangeTab: (tab: 'dashboard' | 'signal-feed' | 'rl-studio') => void;
  user: AuthUser;
  onLogout: () => Promise<void>;
}

export const HeaderNav: React.FC<HeaderNavProps> = ({
  activeTab,
  onChangeTab,
  user,
  onLogout,
}) => {
  return (
    <header className="relative z-20 flex items-center justify-between pb-6 mb-4 border-b border-white/5">
      
      {/* Brand Logo: PROJECT APEIRON */}
      <div 
        onClick={() => onChangeTab('dashboard')}
        className="flex items-center gap-2.5 cursor-pointer group"
      >
        <div className="w-8 h-8 rounded-xl bg-gradient-to-tr from-orange-600 to-amber-500 flex items-center justify-center text-white shadow-[0_0_15px_rgba(255,87,34,0.4)]">
          <span className="font-black text-xs tracking-tighter">AP</span>
        </div>
        <span className="font-extrabold text-base tracking-wider text-white uppercase font-sans bg-gradient-to-r from-white via-slate-100 to-orange-400 bg-clip-text text-transparent">
          PROJECT APEIRON
        </span>
      </div>

      {/* Center Pill Navigation Bar (Exact Match to Screenshot + RL Studio) */}
      <nav className="flex items-center gap-1.5 p-1 rounded-full bg-[#17131e]/90 border border-white/10 backdrop-blur-xl shadow-lg">
        <button
          onClick={() => onChangeTab('dashboard')}
          className={`flex items-center gap-2 px-4 py-1.5 rounded-full text-xs font-medium transition-all duration-200 cursor-pointer ${
            activeTab === 'dashboard'
              ? 'bg-gradient-to-r from-orange-600 to-amber-600 text-white shadow-[0_0_15px_rgba(255,87,34,0.5)]'
              : 'text-slate-400 hover:text-white'
          }`}
        >
          <Home className="w-3.5 h-3.5" />
          <span>Dashboard</span>
        </button>

        <button
          onClick={() => onChangeTab('signal-feed')}
          className={`flex items-center gap-2 px-4 py-1.5 rounded-full text-xs font-medium transition-all duration-200 cursor-pointer ${
            activeTab === 'signal-feed'
              ? 'bg-gradient-to-r from-orange-600 to-amber-600 text-white shadow-[0_0_15px_rgba(255,87,34,0.5)]'
              : 'text-slate-400 hover:text-white'
          }`}
        >
          <Zap className="w-3.5 h-3.5 fill-current" />
          <span>Signal Feed</span>
        </button>

        <button
          onClick={() => onChangeTab('rl-studio')}
          className={`flex items-center gap-2 px-4 py-1.5 rounded-full text-xs font-medium transition-all duration-200 cursor-pointer ${
            activeTab === 'rl-studio'
              ? 'bg-gradient-to-r from-orange-600 to-amber-600 text-white shadow-[0_0_15px_rgba(255,87,34,0.5)]'
              : 'text-slate-400 hover:text-white'
          }`}
        >
          <BarChart2 className="w-3.5 h-3.5" />
          <span>RL Studio</span>
        </button>

        <button className="p-2 rounded-full text-slate-400 hover:text-white transition-colors cursor-pointer hidden md:block">
          <CreditCard className="w-3.5 h-3.5" />
        </button>
        <button className="p-2 rounded-full text-slate-400 hover:text-white transition-colors cursor-pointer hidden md:block">
          <Calendar className="w-3.5 h-3.5" />
        </button>
        <button className="p-2 rounded-full text-slate-400 hover:text-white transition-colors cursor-pointer hidden md:block">
          <BarChart2 className="w-3.5 h-3.5" />
        </button>
        <button className="p-2 rounded-full text-slate-400 hover:text-white transition-colors cursor-pointer hidden md:block">
          <Star className="w-3.5 h-3.5" />
        </button>
      </nav>

      {/* Right User Controls */}
      <div className="flex items-center gap-3">
        <button className="p-2 rounded-full bg-[#181420] border border-white/10 text-slate-400 hover:text-white transition-colors cursor-pointer">
          <Moon className="w-3.5 h-3.5" />
        </button>
        <button className="p-2 rounded-full bg-[#181420] border border-white/10 text-slate-400 hover:text-white transition-colors cursor-pointer">
          <Wallet className="w-3.5 h-3.5" />
        </button>
        <div className="hidden text-right lg:block">
          <div className="text-xs font-semibold text-white">{user.username}</div>
          <div className="text-[10px] uppercase tracking-wider text-orange-300">{user.role}</div>
        </div>
        <div className="flex items-center gap-2 pl-1">
          <div className="w-8 h-8 rounded-full bg-gradient-to-br from-amber-500 to-orange-600 p-[1.5px]">
            <div className="w-full h-full rounded-full bg-[#181420] flex items-center justify-center text-xs font-bold text-amber-300">
              👨‍💻
            </div>
          </div>
        </div>
        {user.auth_type === 'session' ? (
          <button
            onClick={() => void onLogout()}
            aria-label="Sign out"
            title="Sign out"
            className="p-2 rounded-full bg-[#181420] border border-white/10 text-slate-400 hover:text-white transition-colors cursor-pointer"
          >
            <LogOut className="w-3.5 h-3.5" />
          </button>
        ) : null}
      </div>

    </header>
  );
};
