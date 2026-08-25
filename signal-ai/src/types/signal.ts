export interface SignalItem {
  id: string;
  pair: string;
  name: string;
  strategy: string;
  type: 'BUY' | 'SELL';
  timeframe: string;
  entry: string;
  tp: string;
  sl: string;
  progress: number;
  winProb: string;
  risk: string;
  status: 'RUNNING' | 'WATCHING' | 'PENDING';
  category: 'Crypto' | 'Forex' | 'Commodities';
  iconColor: string;
  iconSymbol: string;
}

export interface MetricCard {
  title: string;
  value: string;
  subtext: string;
  isPositive?: boolean;
  iconType: 'pnl' | 'signals' | 'winrate' | 'balance';
}

export interface EconomicEvent {
  time: string;
  title: string;
  currency: string;
  impact: 'high' | 'medium' | 'low';
}

export interface RecentTrade {
  pair: string;
  type: 'BUY' | 'SELL';
  pnl: string;
  isProfit: boolean;
}

export interface WatchlistItem {
  name: string;
  symbol: string;
  price: string;
  change: string;
  isUp: boolean;
  icon: string;
  color: string;
}
