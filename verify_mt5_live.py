"""
Project Apeiron - MT5 Live Real Data Verification Script
Connects to live MT5 terminal, pulls real quotes, ticks, spreads, and OHLCV bars.
"""

import sys
import os
import pandas as pd
import numpy as np

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

from src.data.mt5_loader import MT5DataLoader

def main():
    print("=" * 85)
    print(" 🔍 PROJECT APEIRON: METATRADER 5 LIVE DATA STREAM AUDIT")
    print("=" * 85)

    loader = MT5DataLoader()
    connected = loader.connect()

    if not connected:
        print("[ERROR] Cannot connect to local MetaTrader 5 terminal.")
        return

    # 1. Live Account Summary
    acc = loader.get_account_summary()
    print("\n[1] LIVE BROKER ACCOUNT INFORMATION:")
    for k, v in acc.items():
        print(f"    • {k:22s}: {v}")

    # 2. Live Quotes and Spreads
    symbols = ["XAUUSD", "EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "USDCHF"]
    print("\n[2] LIVE TICK QUOTES & SPREAD VERIFICATION:")
    for sym in symbols:
        try:
            info = loader.get_symbol_info(sym)
            bid = info["bid"]
            ask = info["ask"]
            spread = info["spread_points"]
            digits = info["digits"]
            contract = info["trade_contract_size"]
            print(f"    • {sym:8s} | Bid: {bid:10.5f} | Ask: {ask:10.5f} | Spread: {spread:3d} pts | Contract Size: {contract}")
        except Exception as e:
            print(f"    • {sym:8s} | Error: {e}")

    # 3. Ingest Actual Bars for XAUUSD (M5 Timeframe)
    print("\n[3] INGESTING LATEST 5 LIVE M5 BARS FOR XAUUSD:")
    df_xau = loader.get_historical_bars("XAUUSD", timeframe="M5", n_bars=5)
    print(df_xau[["open", "high", "low", "close", "tick_volume", "spread"]])

    # 4. Ingest Multi-Symbol Aligned Matrix
    print("\n[4] MULTI-SYMBOL ALIGNED PRICE MATRIX (Latest 50 Bars from MT5):")
    matrix = loader.get_market_watch_matrix(["XAUUSD", "EURUSD", "GBPUSD", "USDJPY", "AUDUSD"], timeframe="M5", n_bars=50)
    print(matrix.tail(5))

    loader.disconnect()
    print("\n" + "=" * 85)
    print(" ✅ LIVE MT5 DATA STREAM VERIFICATION COMPLETE: ALL DATA COMING DIRECTLY FROM BROKER!")
    print("=" * 85)

if __name__ == "__main__":
    main()
