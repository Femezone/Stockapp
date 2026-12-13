"""Standalone 08:30-15:30 IST 3-agent trading autopilot with Telegram & WhatsApp alerts.

Runs WITHOUT the browser: Shock Monitor, NewsNow breaking-news alerts and
the 08:30 pre-market briefing all work from this background process, so
alerts keep flowing even when the Streamlit page is closed.
"""

from __future__ import annotations

import argparse
import re
import sys
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pandas as pd
import requests
import yfinance as yf

from alert_notifier import (
    check_market_shock,
    classify_market_news,
    dispatch_alerts,
    filter_alertable_news,
    format_market_shock_alert,
    format_news_alert,
    format_premarket_briefing,
    format_session_summary,
    format_trade_alert,
    get_seen_news_store,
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

# Alert texts contain emojis; the default Windows console encoding (cp1252)
# cannot encode them and crashes headless runs (e.g. NewsNow 🔴 alert).
# Force UTF-8 stdout/stderr so scheduled runs never die on print().
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass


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


# ---------- Headless market alerts (Shock / NewsNow / Pre-Market) ----------
# market_news.py is Streamlit-cached; this background process has no Streamlit
# session, so the same Google News RSS logic is duplicated headless here
# (same queries, same classifier from alert_notifier).

INDEX_TICKERS = {"NIFTY 50": "^NSEI", "SENSEX": "^BSESN", "NIFTY BANK": "^NSEBANK"}

NEWS_QUERIES = [
    "Sensex Nifty market crash today",
    "Federal Reserve rate hike cut Powell",
    "crude oil prices surge fall Brent",
    "India trade deal tariff postponed",
    "RBI repo rate monetary policy",
    "India government policy cabinet budget subsidy announcement",
    "company wins big order deal crore contract stock India",
    "SEBI probe fraud penalty ban company India shares",
    "bulk deal block deal NSE BSE today",
    "Japan Nikkei yen market selloff",
    "war attack missile sanctions market",
]


def fetch_google_news_headless(query: str, limit: int = 15) -> list[dict[str, Any]]:
    """Google News RSS fetch without Streamlit cache (autopilot-safe)."""
    if not query or not str(query).strip():
        return []
    try:
        resp = requests.get(
            "https://news.google.com/rss/search",
            params={"q": str(query).strip(), "hl": "en-IN", "gl": "IN", "ceid": "IN:en"},
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36"},
            timeout=15,
        )
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
    except Exception:
        return []
    articles = []
    for item in root.findall(".//item")[:limit]:
        title = (item.findtext("title") or "").strip()
        pub_date = (item.findtext("pubDate") or "").strip()
        link = (item.findtext("link") or "").strip()
        source_el = item.find("source")
        publisher = (source_el.text or "").strip() if source_el is not None and source_el.text else ""
        if publisher and title.endswith(" - " + publisher):
            title = title[: -(len(publisher) + 3)].strip()
        articles.append({
            "Title": title or "News article",
            "Publisher": publisher,
            "Published": pub_date,
            "Link": link,
        })
    return articles


def fetch_breaking_news_headless(limit_per_query: int = 8) -> list[dict[str, Any]]:
    """Same multi-topic breaking-news scan as market_news.py, headless.

    STRICT gate via alert_notifier.filter_alertable_news: real RSS pubDate
    -> IST <=2h + same IST day (unparseable dropped), rumor filter,
    weekend/outside-hours guardrail, persistent seen_news.json dedupe.
    """
    raw_items: list[dict[str, Any]] = []
    for q in NEWS_QUERIES:
        raw_items.extend(fetch_google_news_headless(q, limit=limit_per_query))
    return filter_alertable_news(raw_items)


def fetch_index_snapshots_headless() -> dict[str, dict[str, Any]]:
    """Live NIFTY/SENSEX/BANK snapshots (parallel) for shock + briefing."""
    def _one(item):
        label, ticker = item
        try:
            hist = yf.Ticker(ticker).history(period="5d", interval="5m", auto_adjust=False)
            if hist.empty or "Close" not in hist:
                return label, None
            close = hist["Close"].dropna()
            if close.empty:
                return label, None
            latest = float(close.iloc[-1])
            prev = float(close.iloc[-2]) if len(close) > 1 else latest
            chg = (latest - prev) / prev * 100 if prev else 0.0
            return label, {"price": latest, "change_pct": chg}
        except Exception:
            return label, None

    snaps: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=3) as pool:
        for label, snap in pool.map(_one, INDEX_TICKERS.items()):
            if snap:
                snaps[label] = snap
    return snaps


def run_market_alerts(
    *,
    alert_cfg: dict[str, str],
    send_tg: bool,
    send_wa: bool,
    alert_log: list[dict[str, Any]],
    seen_titles: list[str],
    state: dict[str, Any],
    cooldown_mins: int = 30,
    crash_pct: float = -1.2,
    spike_pct: float = 1.2,
    enable_shock: bool = True,
    enable_newsnow: bool = True,
    enable_premarket: bool = True,
) -> None:
    """Shock + NewsNow + pre-market briefing checks (background-safe).

    Mutates alert_log / seen_titles / state in place. Prints what it sends.
    """
    if not (send_tg or send_wa):
        print("Market alerts: no channel configured (Telegram/WhatsApp), skipping dispatch.")
        return

    snaps = fetch_index_snapshots_headless()
    breaking: list[dict[str, Any]] = []

    # --- 1) Market Shock (crash/surge) ---
    if enable_shock and snaps:
        shock = check_market_shock(snaps, crash_pct=crash_pct, spike_pct=spike_pct)
        if shock:
            kind = shock["kind"]
            action_key = f"SHOCK_{kind}"
            if should_send_alert(alert_log, "MARKET", action_key, cooldown_mins):
                headlines = []
                try:
                    breaking_for_shock = fetch_breaking_news_headless(limit_per_query=3)
                    headlines = [str(a.get("Title", ""))[:120] for a in breaking_for_shock[:3]]
                except Exception:
                    headlines = []
                text = format_market_shock_alert(shock, headlines)
                print(text)
                res = dispatch_alerts(text, alert_cfg, send_telegram=send_tg, send_whatsapp=send_wa)
                print("Shock alert dispatch:", res)
                alert_log.append({
                    "ticker": "MARKET", "action": action_key,
                    "timestamp_iso": now_ist().isoformat(),
                })
            else:
                print(f"Shock {kind} already alerted within cooldown, skipping.")

    # --- 2) NewsNow breaking news ---
    if enable_newsnow:
        try:
            breaking = fetch_breaking_news_headless()
        except Exception as exc:
            print(f"NewsNow scan failed ({type(exc).__name__}): {exc}")
            breaking = []
        if breaking:
            new_items = [
                it for it in breaking
                if (it.get("Title") or "") not in seen_titles
            ]
            for item in new_items[:2]:
                sentiment = item.get("sentiment", "Neutral")
                if sentiment == "Neutral":
                    continue
                action_key = f"NEWS_{item.get('topic', 'MARKET')}_{sentiment.upper()}"
                if not should_send_alert(alert_log, "MARKET", action_key, cooldown_mins):
                    continue
                classified = {
                    "topic": item.get("topic", "Market News"),
                    "sentiment": sentiment,
                    "impact": item.get("impact", ""),
                    "action": item.get("action", ""),
                    "published_at": item.get("published_at"),
                }
                text = format_news_alert(
                    classified, item.get("Title", ""), item.get("Publisher", ""),
                    item.get("published_at", item.get("Published", "")),
                )
                print(text)
                res = dispatch_alerts(text, alert_cfg, send_telegram=send_tg, send_whatsapp=send_wa)
                print("NewsNow dispatch:", res)
                # Persist dedupe only after a successful send (retry-safe).
                if any(r.get("ok") for r in res):
                    get_seen_news_store().mark_seen(
                        item.get("Title", ""), item.get("Link", ""),
                        item.get("Publisher", ""), item.get("published_at"),
                    )
                alert_log.append({
                    "ticker": "MARKET", "action": action_key,
                    "timestamp_iso": now_ist().isoformat(),
                })
            # remember titles so the same headline never re-alerts
            merged = list(dict.fromkeys(
                [it.get("Title", "") for it in breaking] + list(seen_titles)
            ))[:200]
            seen_titles[:] = merged

    # --- 3) Pre-market briefing (08:30-09:15 IST, once/day) ---
    if enable_premarket:
        now = now_ist()
        today_key = now.strftime("%Y-%m-%d")
        in_premarket = (
            now.weekday() < 5
            and (now.hour, now.minute) >= (8, 30)
            and (now.hour, now.minute) < (9, 15)
        )
        if in_premarket and state.get("premarket_last_sent_date") != today_key:
            if not breaking:
                try:
                    breaking = fetch_breaking_news_headless()
                except Exception:
                    breaking = []
            text = format_premarket_briefing(snaps, breaking)
            print(text)
            res = dispatch_alerts(text, alert_cfg, send_telegram=send_tg, send_whatsapp=send_wa)
            print("Pre-market briefing dispatch:", res)
            alert_log.append({
                "ticker": "MARKET", "action": "PREMARKET_BRIEFING",
                "timestamp_iso": now_ist().isoformat(),
            })
            # Only mark sent on actual delivery, else a failed channel call
            # would silently suppress the briefing for the rest of the day.
            if any(r.get("ok") for r in res):
                state["premarket_last_sent_date"] = today_key
            else:
                print("Pre-market briefing NOT delivered; will retry next cycle.")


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
    seen_titles: list[str] | None = None,
    market_state: dict[str, Any] | None = None,
    cooldown_mins: int = 30,
    crash_pct: float = -1.2,
    spike_pct: float = 1.2,
    enable_shock: bool = True,
    enable_newsnow: bool = True,
    enable_premarket: bool = True,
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

    # --- Market alerts first (Shock / NewsNow / Pre-Market), page-independent ---
    try:
        run_market_alerts(
            alert_cfg=alert_cfg,
            send_tg=send_tg,
            send_wa=send_wa,
            alert_log=alert_log,
            seen_titles=seen_titles if seen_titles is not None else [],
            state=market_state if market_state is not None else {},
            cooldown_mins=cooldown_mins,
            crash_pct=crash_pct,
            spike_pct=spike_pct,
            enable_shock=enable_shock,
            enable_newsnow=enable_newsnow,
            enable_premarket=enable_premarket,
        )
    except Exception as exc:
        print(f"Market alerts error ({type(exc).__name__}): {exc}")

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
    # Market-alert controls (Shock / NewsNow / Pre-Market) — run without the browser
    parser.add_argument("--cooldown-mins", type=int, default=30, help="Alert cooldown minutes (default 30).")
    parser.add_argument("--crash-pct", type=float, default=-1.2, help="Crash alert when worst index day%% <= this (default -1.2).")
    parser.add_argument("--spike-pct", type=float, default=1.2, help="Surge alert when best index day%% >= this (default 1.2).")
    parser.add_argument("--no-shock", action="store_true", help="Disable market shock (crash/surge) alerts.")
    parser.add_argument("--no-newsnow", action="store_true", help="Disable NewsNow breaking-news alerts.")
    parser.add_argument("--no-premarket", action="store_true", help="Disable 08:30 pre-market briefing.")
    parser.add_argument("--exit-at-close", action="store_true", help="Exit after the first cycle at/after 15:30 IST (for Task Scheduler runs).")
    args = parser.parse_args()

    alert_log: list[dict[str, Any]] = []
    seen_titles: list[str] = []
    market_state: dict[str, Any] = {}

    def _cycle_kwargs() -> dict[str, Any]:
        return dict(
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
            seen_titles=seen_titles,
            market_state=market_state,
            cooldown_mins=args.cooldown_mins,
            crash_pct=args.crash_pct,
            spike_pct=args.spike_pct,
            enable_shock=not args.no_shock,
            enable_newsnow=not args.no_newsnow,
            enable_premarket=not args.no_premarket,
        )

    if args.once:
        run_autopilot_cycle(**_cycle_kwargs())
        return

    print("Starting 08:30-15:30 IST 3-Agent Trading Autopilot. Press Ctrl+C to stop.")
    print("Market alerts ON: Shock (crash/surge) + NewsNow + 08:30 Pre-Market — browser not needed.")
    while True:
        try:
            run_autopilot_cycle(**_cycle_kwargs())
        except KeyboardInterrupt:
            print("Autopilot stopped by user.")
            break
        except Exception as exc:
            print(f"Autopilot cycle error ({type(exc).__name__}): {exc}")
        # Scheduled-task mode: stop after market close so the process does
        # not run (and log "outside window") all night until the next start.
        if args.exit_at_close and not args.force:
            _now = now_ist()
            if (_now.hour, _now.minute) >= (15, 30):
                print("Past 15:30 IST close -- autopilot exiting (scheduled run done).")
                break
        time.sleep(max(30, args.poll_seconds))


if __name__ == "__main__":
    main()
