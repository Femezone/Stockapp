"""Standalone 08:30 IST pre-market stock alert (no browser / Streamlit needed).

Why this exists: the 08:30 briefing in ai_desk_ui.py only runs while the
Streamlit tab is open, and trading_autopilot.py only runs if someone started
it manually. Neither fires on its own at 08:30. This script is meant to be
run by Windows Task Scheduler (see install_premarket_task.ps1) Mon-Fri 08:30.

Reliability details:
- Once/day dedupe is persisted on disk (.premarket_sent.json next to this
  file), so restarts / repeated task runs cannot double-send -- and a failed
  delivery is NOT marked sent, so the next run retries.
- Every run appends to logs/premarket_alert.log (also prints to stdout).

Usage:
    py -3.14 premarket_alert.py             # normal 08:30 run (window-checked)
    py -3.14 premarket_alert.py --force     # send now, ignore window + dedupe
    py -3.14 premarket_alert.py --dry-run   # build briefing, send nothing
    py -3.14 premarket_alert.py --test      # tiny test ping to configured channels
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from alert_notifier import (  # noqa: E402
    dispatch_alerts,
    format_premarket_briefing,
    load_alert_config_defaults,
    now_ist,
)

STATE_FILE = HERE / ".premarket_sent.json"
LOG_DIR = HERE / "logs"
LOG_FILE = LOG_DIR / "premarket_alert.log"

PREMARKET_START = (8, 30)
PREMARKET_END = (9, 15)  # exclusive, same window as the UI/autopilot briefing


def log(message: str) -> None:
    line = f"[{now_ist().strftime('%Y-%m-%d %H:%M:%S IST')}] {message}"
    # Briefing text contains emojis; the default Windows console encoding
    # (cp1252) cannot encode them and would crash the 08:30 run. Force UTF-8.
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    print(line, flush=True)
    try:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        with LOG_FILE.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    except OSError:
        pass


def _load_state() -> dict[str, Any]:
    try:
        data = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _save_state(state: dict[str, Any]) -> None:
    tmp = STATE_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(STATE_FILE)


def _channel_flags(cfg: dict[str, str]) -> tuple[bool, bool]:
    send_tg = bool(cfg.get("telegram_bot_token") and cfg.get("telegram_chat_id"))
    send_wa = bool(cfg.get("whatsapp_to")) and (
        bool(cfg.get("twilio_account_sid") and cfg.get("twilio_auth_token"))
        or bool(cfg.get("meta_access_token") and cfg.get("meta_phone_number_id"))
    )
    return send_tg, send_wa


def _masked_config_summary(cfg: dict[str, str], send_tg: bool, send_wa: bool) -> str:
    def present(key: str) -> str:
        return "set" if str(cfg.get(key, "") or "").strip() else "missing"

    return (
        f"telegram={'ready' if send_tg else 'NOT configured'} "
        f"(token={present('telegram_bot_token')}, chat_id={present('telegram_chat_id')}); "
        f"whatsapp={'ready' if send_wa else 'NOT configured'} "
        f"(to={present('whatsapp_to')}, twilio_sid={present('twilio_account_sid')}, "
        f"twilio_token={present('twilio_auth_token')}, meta_token={present('meta_access_token')}, "
        f"meta_phone_id={present('meta_phone_number_id')}, provider={cfg.get('whatsapp_provider', '')})"
    )



def send_briefing(*, force: bool, dry_run: bool) -> int:
    """Build + dispatch the pre-market briefing. Returns a process exit code."""
    now = now_ist()
    today_key = now.strftime("%Y-%m-%d")
    cfg = load_alert_config_defaults()
    send_tg, send_wa = _channel_flags(cfg)
    log("Config: " + _masked_config_summary(cfg, send_tg, send_wa))

    if not (send_tg or send_wa):
        log(
            "ERROR: no delivery channel configured. Telegram needs "
            "telegram_bot_token + telegram_chat_id in stockapp/.streamlit/secrets.toml "
            "[alerts] (or env TELEGRAM_BOT_TOKEN/TELEGRAM_CHAT_ID); WhatsApp additionally "
            "needs whatsapp_to + Twilio/Meta credentials. Not marking as sent."
        )
        return 2

    if not force:
        state = _load_state()
        if state.get("last_sent_date") == today_key:
            log(f"Already sent today ({today_key}); skipping (once/day dedupe).")
            return 0
        in_window = (
            now.weekday() < 5
            and (now.hour, now.minute) >= PREMARKET_START
            and (now.hour, now.minute) < PREMARKET_END
        )
        if not in_window:
            log(
                f"Outside 08:30-09:15 IST weekday window (now "
                f"{now.strftime('%a %H:%M')}); skipping without marking sent. "
                "Use --force to send manually."
            )
            return 0

    # Reuse the headless fetchers the autopilot already uses (no Streamlit cache).
    from trading_autopilot import fetch_breaking_news_headless, fetch_index_snapshots_headless

    snaps: dict[str, Any] = {}
    breaking: list[dict[str, Any]] = []
    try:
        snaps = fetch_index_snapshots_headless()
    except Exception as exc:  # briefing must still go out with whatever we have
        log(f"Index snapshot fetch failed ({type(exc).__name__}: {exc}); continuing without indices.")
    try:
        breaking = fetch_breaking_news_headless()
    except Exception as exc:
        log(f"Breaking-news fetch failed ({type(exc).__name__}: {exc}); continuing without news.")

    text = format_premarket_briefing(snaps, breaking)
    log(f"Briefing built: indices={list(snaps)} headlines={len(breaking)}")

    if dry_run:
        log("DRY RUN -- briefing preview:\n" + text)
        return 0

    results = dispatch_alerts(text, cfg, send_telegram=send_tg, send_whatsapp=send_wa)
    ok_channels = [r.get("channel", "?") for r in results if r.get("ok")]
    for res in results:
        status = "OK" if res.get("ok") else f"FAILED: {res.get('error', 'unknown error')}"
        log(f"Dispatch {res.get('channel', '?')}: {status}")

    if ok_channels:
        state = _load_state()
        state.update(
            {
                "last_sent_date": today_key,
                "last_sent_at": now.isoformat(),
                "channels_ok": ok_channels,
                "forced": force,
            }
        )
        try:
            _save_state(state)
        except OSError as exc:
            log(f"WARNING: delivered but could not persist dedupe state ({type(exc).__name__}: {exc}).")
        log(f"Pre-market briefing delivered via {', '.join(ok_channels)}; recorded sent for {today_key}.")
        return 0

    log("ERROR: all configured channels failed -- NOT marking sent, next run will retry.")
    return 1


def send_test() -> int:
    cfg = load_alert_config_defaults()
    send_tg, send_wa = _channel_flags(cfg)
    log("Config: " + _masked_config_summary(cfg, send_tg, send_wa))
    if not (send_tg or send_wa):
        log("ERROR: no channel configured; nothing to test.")
        return 2
    text = (
        "UniSync AI test alert "
        f"({now_ist().strftime('%d %b %Y, %H:%M IST')}) -- "
        "if this is visible, the 08:30 pre-market alert will arrive on this channel."
    )
    results = dispatch_alerts(text, cfg, send_telegram=send_tg, send_whatsapp=send_wa)
    failed = False
    for res in results:
        if res.get("ok"):
            log(f"Test dispatch {res.get('channel', '?')}: OK")
        else:
            failed = True
            log(f"Test dispatch {res.get('channel', '?')}: FAILED: {res.get('error', 'unknown error')}")
    return 1 if failed else 0


def main() -> int:
    parser = argparse.ArgumentParser(description="08:30 IST pre-market stock alert (Telegram/WhatsApp).")
    parser.add_argument("--force", action="store_true", help="Ignore weekday/window and once/day dedupe; send now.")
    parser.add_argument("--dry-run", action="store_true", help="Build the briefing and print it; send nothing.")
    parser.add_argument("--test", action="store_true", help="Send a short test ping instead of the briefing.")
    args = parser.parse_args()

    if args.test:
        return send_test()

    started = datetime.now()
    code = send_briefing(force=args.force, dry_run=args.dry_run)
    log(f"Done in {(datetime.now() - started).total_seconds():.1f}s exit={code}")
    return code


if __name__ == "__main__":
    raise SystemExit(main())
