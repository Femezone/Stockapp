"""Standalone 08:30-15:30 IST 3-agent trading autopilot with Telegram & WhatsApp alerts."""

from __future__ import annotations

import argparse
import time
from typing import Any

import numpy as np
import pandas as pd
import yfinance as yf

from alert_notifier import (
    dispatch_alerts,
    format_session_summary,
    format_trade_alert,
    load_alert_config_defaults,
    market_session_status,
    now_ist,
    should_send_alert,
)
from trading_agents import (
    DEFAULT_SCAN_UNIVERSE,
    evaluate_risk_execution_candidates,
    resolve_gemini_api_key,
    run_news_sentiment_batch,
    scan_momentum_and_volume,
)


def fetch_stock_snapshot_headless(ticker: str) -> dict[str, Any]:
    """Fetch price, indicators, and news via yfinance without requiring Streamlit."""
    stock = yf.Ticker(ticker)
    history = stock.history(period="1y", interval="1d", auto_adjust=False)
    if history.empty or history["Close"].dropna().empty:
        return {"error": f"No price history returned for {ticker}."}

    close = history["Close"].dropna().astype(float)
    latest = float(close.iloc[-1])
    intraday = stock.history(period="5d", interval="5m", auto_adjust=False)
    if not intraday.empty and not intraday["Close"].dropna().empty:
        latest = float(intraday["Close"].dropna().iloc[-1])

    prev_close = float(close.iloc[-2]) if len(close) > 1 else latest
    pct = ((latest - prev_close) / prev_close * 100.0) if prev_close else 0.0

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
    macd_v = float(macd_line.iloc[-1])
    macd_s = float(macd_sig.iloc[-1])

    positives: list[str] = []
    negatives: list[str] = []
    if sma50 is not None:
        (positives if latest > sma50 else negatives).append(
            "Price is above the 50-day average" if latest > sma50 else "Price is below the 50-day average"
        )
    if sma200 is not None:
        (positives if latest > sma200 else negatives).append(
            "Price is above the 200-day average" if latest > sma200 else "Price is below the 200-day average"
        )
    (positives if macd_v > macd_s else negatives).append(
        "MACD is above its signal line" if macd_v > macd_s else "MACD is below its signal line"
    )
    if rsi >= 70:
        negatives.append(f"RSI is elevated ({rsi:.1f})")
    elif rsi <= 30:
        negatives.append(f"RSI is weak ({rsi:.1f})")
    elif 40 <= rsi <= 65:
        positives.append(f"RSI is in a non-extreme range ({rsi:.1f})")

    if len(positives) >= 3 and not negatives:
        signal = "Bullish technical setup"
    elif len(negatives) >= 3 and not positives:
        signal = "Bearish technical risk"
    else:
        signal = "Mixed / wait for confirmation"

    info: dict[str, Any] = {}
    news: list[dict[str, Any]] = []
    try:
        info = stock.info or {}
    except Exception:
        pass
    try:
        raw_news = stock.news or []
        for item in raw_news:
            content = item.get("content") if isinstance(item.get("content"), dict) else {}
            title = item.get("title") or content.get("title") or ""
            if title:
                news.append({
                    "Title": title,
                    "Publisher": item.get("publisher") or (content.get("provider") or {}).get("displayName", ""),
                    "Published": item.get("providerPublishTime") or content.get("pubDate", ""),
                })
    except Exception:
        pass

    return {
        "ticker": ticker,
        "name": info.get("longName") or info.get("shortName") or ticker,
        "sector": info.get("sector") or "Not reported",
        "live": latest,
        "pct": pct,
        "history": history,
        "rsi": rsi,
        "macd": macd_v,
        "macd_signal": macd_s,
        "sma50": sma50,
        "sma200": sma200,
        "signal": signal,
        "positives": positives,
        "negatives": negatives,
        "news": news,
    }


def run_autopilot_cycle(
    *,
    tickers: list[str],
    capital: float,
    max_risk_pct: float,
    max_alloc_pct: float,
    product: str,
    interval: str,
    min_vol_ratio: float,
    min_move_pct: float,
    force: bool,
    send_summary: bool,
    alert_log: list[dict[str, Any]],
) -> None:
    """Execute one scheduled cycle across Agent 1, Agent 2, and Agent 3."""
    session = market_session_status()
    print(f"[{session['timestamp_ist']}] Session: {session['phase']}")

    if not session["in_news_window"] and not force:
        print("Outside 08:30-15:30 IST window. Waiting...")
        return

    api_key = resolve_gemini_api_key()
    use_ai = bool(api_key)
    alert_cfg = load_alert_config_defaults()
    send_tg = bool(alert_cfg.get("telegram_bot_token") and alert_cfg.get("telegram_chat_id"))
    send_wa = bool(alert_cfg.get("whatsapp_to")) and (
        bool(alert_cfg.get("twilio_account_sid") and alert_cfg.get("twilio_auth_token"))
        or bool(alert_cfg.get("meta_access_token") and alert_cfg.get("meta_phone_number_id"))
    )

    news_rows, news_reports = run_news_sentiment_batch(
        tickers,
        fetch_stock_snapshot_headless,
        api_key=api_key,
        use_ai=use_ai,
    )
    print(f"Agent 1 (News & Sentiment): scored {len(news_rows)} stocks.")

    mom_rows: list[dict[str, Any]] = []
    if session["in_live_market"] or force:
        mom_rows, _ = scan_momentum_and_volume(
            tickers,
            interval=interval,
            min_vol_ratio=min_vol_ratio,
            min_move_pct=min_move_pct,
            api_key=api_key,
            use_ai=use_ai,
        )
        qual = [r for r in mom_rows if r.get("Qualifies")]
        print(f"Agent 2 (Momentum & Volume): scanned {len(mom_rows)} stocks, {len(qual)} breakouts.")

    eval_input = mom_rows or [
        {
            "Ticker": r["Ticker"],
            "Price": r.get("Price", 0.0),
            "Day %": r.get("Day %", 0.0),
            "Vol Ratio": 1.0,
            "Breakout": "Pre-Market News Setup",
            "Momentum Score": abs(int(r.get("Score", 0))),
            "VWAP": r.get("Price", 0.0),
            "Above VWAP": True,
            "Qualifies": abs(int(r.get("Score", 0))) >= 25,
        }
        for r in news_rows[:3]
    ]

    bundles = evaluate_risk_execution_candidates(
        eval_input,
        news_reports,
        fetch_stock_snapshot_headless,
        capital=capital,
        max_risk_pct=max_risk_pct,
        max_allocation_pct=max_alloc_pct,
        product=product,
        timeframe="Intraday" if product == "MIS" else "Swing (2-10 days)",
        api_key=api_key,
        use_ai=use_ai,
        max_candidates=3,
    )
    print(f"Agent 3 (Risk & Execution): evaluated {len(bundles)} candidates.")

    for bundle in bundles:
        action = bundle["strategist"]["action"]
        verdict = bundle["risk"]["verdict"]
        if action in ("BUY", "SELL") and verdict in ("APPROVED", "CAUTION"):
            if should_send_alert(alert_log, bundle["ticker"], action, cooldown_minutes=30):
                alert_text = format_trade_alert(bundle, execution_status="Autopilot Signal Alert")
                print(alert_text)
                if send_tg or send_wa:
                    res = dispatch_alerts(
                        alert_text,
                        alert_cfg,
                        send_telegram=send_tg,
                        send_whatsapp=send_wa,
                    )
                    print("Alert dispatch:", res)
                alert_log.append({
                    "ticker": bundle["ticker"],
                    "action": action,
                    "timestamp_iso": now_ist().isoformat(),
                })

    if send_summary and (send_tg or send_wa):
        risk_summary_rows = [
            {
                "Action": b["strategist"]["action"],
                "Ticker": b["ticker"],
                "Qty": b["risk"]["recommended_qty"],
                "Stop-Loss": b["strategist"]["stop_loss"],
                "Target": b["strategist"]["target_price"],
                "Verdict": b["risk"]["verdict"],
            }
            for b in bundles
        ]
        summary = format_session_summary(
            session_phase=session["phase"],
            news_scans=news_rows,
            momentum_scans=mom_rows,
            risk_candidates=risk_summary_rows,
            execution_log=[],
        )
        print("Summary dispatch:", dispatch_alerts(summary, alert_cfg, send_telegram=send_tg, send_whatsapp=send_wa))


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 08:30-15:30 IST 3-agent trading autopilot.")
    parser.add_argument("--tickers", nargs="*", default=list(DEFAULT_SCAN_UNIVERSE[:6]))
    parser.add_argument("--capital", type=float, default=100000.0)
    parser.add_argument("--risk-pct", type=float, default=1.5)
    parser.add_argument("--alloc-pct", type=float, default=25.0)
    parser.add_argument("--product", choices=("MIS", "CNC"), default="MIS")
    parser.add_argument("--interval", choices=("5m", "15m", "1d"), default="5m")
    parser.add_argument("--min-vol-ratio", type=float, default=1.2)
    parser.add_argument("--min-move-pct", type=float, default=0.4)
    parser.add_argument("--poll-seconds", type=int, default=300)
    parser.add_argument("--once", action="store_true", help="Run one cycle and exit.")
    parser.add_argument("--force", action="store_true", help="Run even outside 08:30-15:30 IST.")
    parser.add_argument("--summary", action="store_true", help="Send a session summary on cycle.")
    args = parser.parse_args()

    alert_log: list[dict[str, Any]] = []
    if args.once:
        run_autopilot_cycle(
            tickers=args.tickers,
            capital=args.capital,
            max_risk_pct=args.risk_pct,
            max_alloc_pct=args.alloc_pct,
            product=args.product,
            interval=args.interval,
            min_vol_ratio=args.min_vol_ratio,
            min_move_pct=args.min_move_pct,
            force=args.force,
            send_summary=args.summary,
            alert_log=alert_log,
        )
        return

    print("Starting 08:30-15:30 IST 3-Agent Trading Autopilot. Press Ctrl+C to stop.")
    while True:
        try:
            run_autopilot_cycle(
                tickers=args.tickers,
                capital=args.capital,
                max_risk_pct=args.risk_pct,
                max_alloc_pct=args.alloc_pct,
                product=args.product,
                interval=args.interval,
                min_vol_ratio=args.min_vol_ratio,
                min_move_pct=args.min_move_pct,
                force=args.force,
                send_summary=args.summary,
                alert_log=alert_log,
            )
        except KeyboardInterrupt:
            print("Autopilot stopped by user.")
            break
        except Exception as exc:
            print(f"Autopilot cycle error ({type(exc).__name__}): {exc}")
        time.sleep(max(30, args.poll_seconds))


if __name__ == "__main__":
    main()
