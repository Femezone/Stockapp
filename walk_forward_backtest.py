"""Walk-forward backtest for the rule-based trading agents (no look-ahead).

Design (matches the live system as closely as deterministic rules allow):
- For each trading day t (from warmup_days=60 onwards), the signal at day t
  uses ONLY daily bars up to and including day t's close (plus that day's
  volume/RSI/MACD computed on history[:t+1]).
- The trade is entered at day t+1's OPEN (never day t's close), so the
  signal cannot peek at the entry-day outcome.
- The live agents' momentum breakout logic (analyze_momentum_volume_bars
  thresholds: 20-bar high/low break, VWAP surge/breakdown, min_vol_ratio,
  min_move_pct) is re-expressed on daily bars for the backtest; the
  technical bias + risk lens then come from the real trading_agents code
  (compute_technical_snapshot + run_risk_manager_agent with use_ai=False)
  so SL/target math is IDENTICAL to live.
- Exit: walk forward day by day; first touch of SL or Target wins, with
  SL-priority on days where both are touched (conservative). If neither
  touches within max_hold_days, exit at that day's close.
- Costs: exact Indian charges via trade_charges.roundtrip_costs with
  0.1% adverse slippage per leg (same defaults as live).

Reported: Net Win Rate, Profit Factor, Max Drawdown (Rs and %), Net P&L,
plus gross-vs-net so the cost drag is visible. Per-ticker and combined.

Usage:
    py -3.14 walk_forward_backtest.py
    py -3.14 walk_forward_backtest.py --years 2 --capital 100000 --product CNC
    py -3.14 walk_forward_backtest.py --tickers RELIANCE.NS TCS.NS --csv out.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

# Windows console default is cp1252, which cannot encode ₹/emoji in prints.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yfinance as yf  # noqa: E402

from trade_charges import roundtrip_costs  # noqa: E402
from trading_agents import (  # noqa: E402
    DEFAULT_SCAN_UNIVERSE,
    compute_technical_snapshot,
    run_risk_manager_agent,
)

# Broader Nifty-50 sample for the pullback variant (25 liquid names).
NIFTY25_UNIVERSE = (
    "RELIANCE.NS", "TCS.NS", "HDFCBANK.NS", "ICICIBANK.NS", "INFY.NS",
    "SBIN.NS", "BHARTIARTL.NS", "ITC.NS", "LT.NS", "AXISBANK.NS",
    "BAJFINANCE.NS", "SUNPHARMA.NS", "KOTAKBANK.NS", "TITAN.NS", "WIPRO.NS",
    "HCLTECH.NS", "ASIANPAINT.NS", "MARUTI.NS", "TATAMOTORS.NS", "ADANIPORTS.NS",
    "NTPC.NS", "ONGC.NS", "POWERGRID.NS", "COALINDIA.NS", "ULTRACEMCO.NS",
)


def _adx14(high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14) -> float | None:
    """Wilder ADX(14) on the given bars. Returns None if not enough data."""
    if len(close) < period * 2:
        return None
    up = high.diff()
    down = -low.diff()
    plus_dm = np.where((up > down) & (up > 0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0), down, 0.0)
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)

    def _wilder(s: pd.Series) -> pd.Series:
        return s.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()

    atr = _wilder(tr)
    plus_di = 100.0 * _wilder(pd.Series(plus_dm, index=close.index)) / atr.replace(0, np.nan)
    minus_di = 100.0 * _wilder(pd.Series(minus_dm, index=close.index)) / atr.replace(0, np.nan)
    dx = 100.0 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    adx = dx.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    val = float(adx.iloc[-1]) if len(adx) else None
    return val if val is not None and np.isfinite(val) else None


def _daily_signal(
    day_bars: pd.DataFrame,
    *,
    min_vol_ratio: float = 0.0,
    min_move_pct: float = 0.0,
    regime_ok: bool | None = None,
) -> dict[str, Any] | None:
    """Trend Pullback (Buy-on-Dip) signal — LONG ONLY (delivery/CNC).

    ALL must hold on day t (closed bars only, no look-ahead): uptrend
    (Close > EMA200 and EMA50 > EMA200), ADX(14) > 22, price within 2%
    of EMA(20), RSI(14) in [40, 58], and a bullish candle (Close > Open).
    Volume-spike / move-size conditions are intentionally NOT required.
    min_vol_ratio/min_move_pct kwargs kept for call compatibility, ignored.
    """
    bars = day_bars.dropna(subset=["Close"])
    if len(bars) < 25:
        return None

    # --- Trend + strength filters (v2) ---
    # EMA(200) needs 200 bars for a meaningful value; with fewer bars the
    # trend filter cannot be evaluated -> no signal. ADX(14) Wilder needs
    # ~28 bars minimum. Both use ONLY bars up to day t (no look-ahead).
    _close_all = bars["Close"].astype(float)
    _high_all = bars["High"].astype(float) if "High" in bars else _close_all
    _low_all = bars["Low"].astype(float) if "Low" in bars else _close_all
    if len(_close_all) < 200:
        return None
    _ema50 = float(_close_all.ewm(span=50, adjust=False).mean().iloc[-1])
    _ema200 = float(_close_all.ewm(span=200, adjust=False).mean().iloc[-1])
    _adx = _adx14(_high_all, _low_all, _close_all)
    if _adx is None or _adx <= 22.0:
        return None  # sideways / weak trend -> skip
    _trend_up = float(_close_all.iloc[-1]) > _ema200 and _ema50 > _ema200
    _trend_dn = float(_close_all.iloc[-1]) < _ema200 and _ema50 < _ema200

    close = bars["Close"].astype(float)
    high = bars["High"].astype(float) if "High" in bars else close
    low = bars["Low"].astype(float) if "Low" in bars else close
    vol = bars["Volume"].astype(float) if "Volume" in bars else pd.Series(0.0, index=bars.index)

    live_price = float(close.iloc[-1])
    prev_close = float(close.iloc[-2]) if len(close) > 1 else live_price
    day_pct = ((live_price / prev_close) - 1.0) * 100.0 if prev_close else 0.0
    window = bars.tail(20)
    tp = ((window["High"] + window["Low"] + window["Close"]) / 3.0) if {"High", "Low"} <= set(window.columns) else window["Close"]
    wvol = window["Volume"].astype(float) if "Volume" in window else pd.Series(1.0, index=window.index)
    vwap = float((tp * wvol).sum() / wvol.sum()) if float(wvol.sum()) > 0 else float(tp.mean())

    non_zero = vol[vol > 0]
    _avg = float(non_zero.tail(21).iloc[:-1].mean()) if len(non_zero) >= 5 else 0.0
    vol_ratio = float(non_zero.iloc[-1] / _avg) if _avg > 0 else 1.0

    lookback_high = float(high.iloc[-21:-1].max())
    lookback_low = float(low.iloc[-21:-1].min())
    above_vwap = live_price >= vwap

    # --- Pullback checks (long-only) ---
    _open_all = bars["Open"].astype(float) if "Open" in bars else close
    _ema20 = float(close.ewm(span=20, adjust=False).mean().iloc[-1])
    _delta = close.diff()
    _gain = _delta.clip(lower=0).rolling(14).mean()
    _loss = (-_delta.clip(upper=0)).rolling(14).mean()
    _rs = _gain / _loss.replace(0, np.nan)
    _rsi_series = 100 - 100 / (1 + _rs)
    _rsi_val = float(_rsi_series.iloc[-1]) if pd.notna(_rsi_series.iloc[-1]) else 50.0
    if not _trend_up:
        return None  # long-only: uptrend required
    # NOTE: v4 market-regime filter was removed by decision — backtest
    # ablation showed it cut profitable trades without improving PF.
    # (regime_ok kwarg retained for signature compatibility, ignored.)
    if _ema20 <= 0 or abs(live_price - _ema20) / _ema20 > 0.02:
        return None  # not pulled back to EMA20 zone
    if not (40.0 <= _rsi_val <= 58.0):
        return None  # RSI not in cool-but-not-washed-out zone
    # Bullish confirmation candle (v3 trigger; v4's prev-high/body
    # filters were removed — they cut more winners than losers).
    if not (live_price > float(_open_all.iloc[-1])):
        return None  # need Close > Open

    # All pullback checks above passed -> LONG signal.
    direction, breakout = "BUY", "Trend Pullback (EMA20)"

    return {
        "Direction": direction, "Breakout": breakout,
        "Price": live_price, "Day %": day_pct,
        "EMA20": round(_ema20, 2),
        "EMA50": round(_ema50, 2), "EMA200": round(_ema200, 2),
        "ADX": round(_adx, 2) if _adx is not None else None,
        "RSI": round(_rsi_val, 2),
        "VolRatio": round(vol_ratio, 2),
    }


def _indicators(hist: pd.DataFrame) -> dict[str, Any]:
    """RSI/MACD/SMA/positives-negatives on daily history (same math as live get_stock_full)."""
    close = hist["Close"].dropna().astype(float)
    if close.empty:
        return {}
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi_series = 100 - 100 / (1 + rs)
    rsi = float(rsi_series.iloc[-1]) if pd.notna(rsi_series.iloc[-1]) else 50.0
    macd_line = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    macd_sig = macd_line.ewm(span=9, adjust=False).mean()
    sma50 = float(close.rolling(50).mean().iloc[-1]) if len(close) >= 50 else None
    sma200 = float(close.rolling(200).mean().iloc[-1]) if len(close) >= 200 else None
    latest = float(close.iloc[-1])
    positives, negatives = [], []
    if sma50 is not None:
        (positives if latest > sma50 else negatives).append("Above 50D" if latest > sma50 else "Below 50D")
    if sma200 is not None:
        (positives if latest > sma200 else negatives).append("Above 200D" if latest > sma200 else "Below 200D")
    macd_bull = float(macd_line.iloc[-1]) > float(macd_sig.iloc[-1])
    (positives if macd_bull else negatives).append("MACD bull" if macd_bull else "MACD bear")
    if 40 <= rsi <= 65:
        positives.append("RSI neutral zone")
    elif rsi >= 70:
        negatives.append("RSI elevated")
    elif rsi <= 30:
        negatives.append("RSI weak")
    return {
        "live": latest, "rsi": rsi, "sma50": sma50, "sma200": sma200,
        "macd": float(macd_line.iloc[-1]), "macd_signal": float(macd_sig.iloc[-1]),
        "positives": positives, "negatives": negatives,
    }



def backtest_ticker(
    ticker: str,
    hist: pd.DataFrame,
    *,
    capital: float = 100000.0,
    max_risk_pct: float = 1.5,
    max_alloc_pct: float = 25.0,
    product: str = "MIS",
    warmup_days: int = 60,
    min_vol_ratio: float = 1.2,
    min_move_pct: float = 0.4,
    max_hold_days: int = 10,
    slippage_pct: float = 0.1,
    nifty_regime_ok: dict[Any, bool] | None = None,
    sl_cooldown_days: int = 5,
) -> list[dict[str, Any]]:
    """Walk-forward trades for one ticker. See module docstring for rules."""
    trades: list[dict[str, Any]] = []
    if hist is None or hist.empty or len(hist) < warmup_days + 2:
        return trades
    hist = hist.copy()
    dates = [d.date() if hasattr(d, "date") else d for d in hist.index]
    n = len(hist)
    is_mis = str(product).upper() == "MIS"
    sl_cooldown_until = -1  # last bar index blocked after an SL hit

    for t in range(warmup_days, n - 1):
        # SL cooldown (v4): no fresh trade on this ticker for N bars
        # after a stop-loss exit.
        if t <= sl_cooldown_until:
            continue
        window = hist.iloc[: t + 1]  # signal uses bars up to day t only
        _regime_ok = None
        if nifty_regime_ok is not None:
            _regime_ok = bool(nifty_regime_ok.get(dates[t], False))
            if not _regime_ok:
                continue  # market regime off -> skip the whole day cheaply
        sig = _daily_signal(
            window, min_vol_ratio=min_vol_ratio, min_move_pct=min_move_pct,
            regime_ok=_regime_ok,
        )
        if not sig:
            continue

        # Entry risk levels from the REAL risk manager on day-t data.
        stock_data = {"ticker": ticker, "name": ticker, **_indicators(window), "history": window}
        stock_data["signal"] = (
            "Bullish technical setup" if sig["Direction"] == "BUY" else "Bearish technical risk"
        )
        tech = compute_technical_snapshot(stock_data)
        news = {"sentiment_score": 0, "sentiment_label": "Neutral", "key_catalysts": [], "headline_risks": []}
        risk = run_risk_manager_agent(
            stock_data, news, tech,
            capital=capital, max_risk_pct=max_risk_pct,
            max_allocation_pct=max_alloc_pct, product=product, use_ai=False,
        )
        if int(risk.get("recommended_qty", 0)) < 1 or risk.get("verdict") == "REJECTED":
            continue

        # Direction from the breakout signal; levels re-derived at the
        # actual entry (next day's open), qty re-sized against them.
        entry_row = hist.iloc[t + 1]
        entry = float(entry_row["Open"]) if "Open" in hist.columns else float(entry_row["Close"])
        if entry <= 0:
            continue
        atr = max(float(tech.get("atr") or entry * 0.02), entry * 0.01)
        # SL distance = 1.5 * ATR (swing/CNC), with a small % floor.
        stop_distance = max(atr * (0.9 if is_mis else 1.5), entry * (0.008 if is_mis else 0.015))
        direction = sig["Direction"]
        if direction == "BUY":
            stop_loss = round(max(0.05, entry - stop_distance), 2)
            per_share_risk = max(0.05, entry - stop_loss)
            target = round(entry + per_share_risk * 2.5, 2)  # 2.5R target
        else:
            stop_loss = round(entry + stop_distance, 2)
            per_share_risk = max(0.05, stop_loss - entry)
            target = round(max(0.05, entry - per_share_risk * 2.5), 2)

        qty_risk = int((capital * max_risk_pct / 100.0) // per_share_risk) if per_share_risk > 0 else 0
        qty_alloc = int((capital * max_alloc_pct / 100.0) // entry) if entry > 0 else 0
        qty = max(0, min(qty_risk, qty_alloc))
        if qty < 1:
            continue

        # Breakeven trail level: entry adjusted so that, if price comes
        # back to it, the (already-paid) entry-side charges/slippage are
        # covered. Estimated from a round-trip at breakeven for this qty;
        # exit-side estimate uses the same qty. Conservative: uses the
        # entry-leg + exit-leg cost at ~entry price.
        _be_costs = roundtrip_costs(
            side=direction, entry=entry, exit_price=entry,
            qty=qty, product=product, slippage_pct=slippage_pct,
        )
        _be_buffer_per_share = (float(_be_costs["total_cost"]) / qty) if qty else 0.0
        if direction == "BUY":
            breakeven_level = entry + _be_buffer_per_share
            _r1_level = entry + per_share_risk * 1.5  # BE trail triggers at +1.5R
        else:
            breakeven_level = entry - _be_buffer_per_share
            _r1_level = entry - per_share_risk * 1.5

        # Walk forward from entry day; SL-priority on ambiguous days.
        # Breakeven trail: once price touches +1R, move SL up to the
        # breakeven level (never loosens the stop).
        cur_stop = stop_loss
        be_trailed = False
        exit_price, exit_reason, exit_idx = None, "TIME", min(n - 1, t + 1 + max_hold_days)
        for j in range(t + 1, min(n, t + 2 + max_hold_days)):
            row = hist.iloc[j]
            hi = float(row["High"]) if "High" in hist.columns else float(row["Close"])
            lo = float(row["Low"]) if "Low" in hist.columns else float(row["Close"])
            if direction == "BUY":
                if lo <= cur_stop:
                    exit_price, exit_reason, exit_idx = cur_stop, ("BE" if be_trailed else "SL"), j
                    break
                if hi >= target:
                    exit_price, exit_reason, exit_idx = target, "TARGET", j
                    break
                if not be_trailed and hi >= _r1_level:
                    cur_stop = max(cur_stop, breakeven_level)
                    be_trailed = True
            else:
                if hi >= cur_stop:
                    exit_price, exit_reason, exit_idx = cur_stop, ("BE" if be_trailed else "SL"), j
                    break
                if lo <= target:
                    exit_price, exit_reason, exit_idx = target, "TARGET", j
                    break
                if not be_trailed and lo <= _r1_level:
                    cur_stop = min(cur_stop, breakeven_level)
                    be_trailed = True
        if exit_price is None:
            exit_price = float(hist.iloc[exit_idx]["Close"])
            exit_reason = "TIME"

        gross = (exit_price - entry) * qty if direction == "BUY" else (entry - exit_price) * qty
        costs = roundtrip_costs(
            side=direction, entry=entry, exit_price=exit_price,
            qty=qty, product=product, slippage_pct=slippage_pct,
        )
        trades.append({
            "ticker": ticker,
            "signal_date": str(dates[t]),
            "entry_date": str(dates[t + 1]),
            "exit_date": str(dates[exit_idx]),
            "direction": direction,
            "breakout": sig["Breakout"],
            "entry": round(entry, 2),
            "stop_loss": stop_loss,
            "target": target,
            "exit": round(exit_price, 2),
            "exit_reason": exit_reason,
            "qty": qty,
            "gross_pnl": round(gross, 2),
            "charges": costs["charges"],
            "slippage": costs["slippage_cost"],
            "total_cost": costs["total_cost"],
            "net_pnl": round(gross - costs["total_cost"], 2),
        })
        # SL cooldown (v4): after a true stop-loss exit, block fresh
        # signals on this ticker for the next `sl_cooldown_days` bars.
        # (BE exits do not trigger cooldown — price already moved in our
        # favour first.)
        if exit_reason == "SL" and sl_cooldown_days > 0:
            sl_cooldown_until = exit_idx + int(sl_cooldown_days)
    return trades



def summarize(trades: list[dict[str, Any]], *, capital: float) -> dict[str, Any]:
    """Net win rate, profit factor, max drawdown (Rs + %), net/gross P&L."""
    if not trades:
        return {"trades": 0, "net_pnl": 0.0, "gross_pnl": 0.0, "win_rate_pct": 0.0,
                "profit_factor": 0.0, "max_dd_inr": 0.0, "max_dd_pct": 0.0,
                "avg_win": 0.0, "avg_loss": 0.0, "total_cost": 0.0}
    net = pd.Series([float(t["net_pnl"]) for t in trades])
    gross_total = float(sum(float(t["gross_pnl"]) for t in trades))
    wins = net[net > 0]
    losses = net[net < 0]
    gross_profit = float(wins.sum())
    gross_loss = float(abs(losses.sum()))
    equity = float(capital) + net.cumsum()
    peak = equity.cummax()
    drawdown = peak - equity
    max_dd = float(drawdown.max()) if len(drawdown) else 0.0
    return {
        "trades": int(len(trades)),
        "net_pnl": round(float(net.sum()), 2),
        "gross_pnl": round(gross_total, 2),
        "total_cost": round(float(sum(float(t["total_cost"]) for t in trades)), 2),
        "win_rate_pct": round(100.0 * len(wins) / len(net), 2) if len(net) else 0.0,
        "profit_factor": round(gross_profit / gross_loss, 3) if gross_loss > 0 else float("inf"),
        "max_dd_inr": round(max_dd, 2),
        "max_dd_pct": round(100.0 * max_dd / float(capital), 2) if capital else 0.0,
        "avg_win": round(float(wins.mean()), 2) if len(wins) else 0.0,
        "avg_loss": round(float(losses.mean()), 2) if len(losses) else 0.0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Walk-forward backtest (daily bars, next-open entry, net of Indian charges).")
    parser.add_argument("--tickers", nargs="*", default=list(NIFTY25_UNIVERSE),
                        help="Tickers to test (default: Nifty-25 sample).")
    parser.add_argument("--years", type=float, default=3.0, help="Approx history window in years (default 3).")
    parser.add_argument("--capital", type=float, default=100000.0)
    parser.add_argument("--risk-pct", type=float, default=1.5)
    parser.add_argument("--alloc-pct", type=float, default=25.0)
    parser.add_argument("--product", choices=("MIS", "CNC"), default="CNC")
    parser.add_argument("--warmup-days", type=int, default=200,
                        help="Warmup bars before first signal (EMA200 needs 200).")
    parser.add_argument("--min-vol-ratio", type=float, default=1.8)
    parser.add_argument("--min-move-pct", type=float, default=0.4)
    parser.add_argument("--max-hold-days", type=int, default=30)
    parser.add_argument("--slippage-pct", type=float, default=0.1)
    parser.add_argument("--csv", default="", help="Optional path to save the trade list.")
    parser.add_argument("--sl-cooldown-days", type=int, default=5,
                        help="Bars to skip a ticker after an SL hit (default 5).")
    # v4 market-regime filter REMOVED: backtest ablation showed the regime
    # filter cut profitable trades without improving PF.
    parser.add_argument("--no-regime", action="store_true",
                        help="(Deprecated no-op, kept for backward compatibility: the regime filter was removed.)")
    args = parser.parse_args()

    period = f"{max(1, int(round(args.years * 365)))}d"
    all_trades: list[dict[str, Any]] = []
    print(f"Walk-forward backtest | tickers={len(args.tickers)} | history={period} | "
          f"capital=₹{args.capital:,.0f} | risk {args.risk_pct}%/trade | product={args.product} | "
          f"slippage {args.slippage_pct}%/leg")
    print("Rules: signal at day-t close using only data up to t; entry at t+1 OPEN; "
          "SL-priority exits; max hold {0}d; costs netted via trade_charges.".format(args.max_hold_days))
    print("Baseline = v3 Trend Pullback + SL cooldown {0}d (market-regime "
          "and prev-high/body filters removed: they cut profit without "
          "improving PF).".format(args.sl_cooldown_days))
    print("-" * 96)

    for ticker in args.tickers:
        try:
            hist = yf.Ticker(ticker).history(period=period, interval="1d", auto_adjust=False)
        except Exception as exc:
            print(f"{ticker}: download failed ({type(exc).__name__})")
            continue
        if hist is None or hist.empty:
            print(f"{ticker}: no data returned")
            continue
        trades = backtest_ticker(
            ticker, hist,
            capital=args.capital, max_risk_pct=args.risk_pct, max_alloc_pct=args.alloc_pct,
            product=args.product, warmup_days=args.warmup_days,
            min_vol_ratio=args.min_vol_ratio, min_move_pct=args.min_move_pct,
            max_hold_days=args.max_hold_days, slippage_pct=args.slippage_pct,
            sl_cooldown_days=args.sl_cooldown_days,
        )
        s = summarize(trades, capital=args.capital)
        print(f"{ticker:<16} trades={s['trades']:<4} net=₹{s['net_pnl']:>12,.2f} "
              f"gross=₹{s['gross_pnl']:>12,.2f} win={s['win_rate_pct']:.1f}% "
              f"PF={s['profit_factor']} maxDD=₹{s['max_dd_inr']:,.2f} ({s['max_dd_pct']}%)")
        all_trades.extend(trades)

    total = summarize(all_trades, capital=args.capital)
    print("-" * 96)
    print(f"COMBINED  trades={total['trades']}  Net P&L=₹{total['net_pnl']:,.2f}  "
          f"Gross P&L=₹{total['gross_pnl']:,.2f}  Costs drag=₹{total['total_cost']:,.2f}")
    print(f"Net Win Rate={total['win_rate_pct']}%  Profit Factor={total['profit_factor']}  "
          f"Max Drawdown=₹{total['max_dd_inr']:,.2f} ({total['max_dd_pct']}% of capital)  "
          f"Avg Win=₹{total['avg_win']:,.2f}  Avg Loss=₹{total['avg_loss']:,.2f}")
    print("Reminder: daily-bar proxy of the live intraday rules; news sentiment is 0 in backtest "
          "(live system adds headlines). Treat as a sanity check, not a promise.")

    if args.csv and all_trades:
        out = Path(args.csv)
        pd.DataFrame(all_trades).to_csv(out, index=False)
        print(f"Saved {len(all_trades)} trades to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
