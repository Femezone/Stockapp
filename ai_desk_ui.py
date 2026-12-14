"""Streamlit UI for the 3-Agent Live AI Trading Desk (News, Momentum/Volume, Risk & Alerts)."""

from __future__ import annotations

import html
import os
import sqlite3
import tomllib
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import streamlit as st

from alert_notifier import (
    IST,
    check_market_shock,
    dispatch_alerts,
    format_market_shock_alert,
    format_news_alert,
    format_premarket_briefing,
    format_session_summary,
    format_trade_alert,
    get_seen_news_store,
    load_alert_config_defaults,
    market_session_status,
    now_ist,
    save_alert_config_to_toml,
    should_send_alert,
)
from kite_broker import (
    KiteAPIError,
    KiteClient,
    exchange_request_token,
    kite_login_url,
)
from trading_agents import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_SCAN_UNIVERSE,
    GEMINI_MODEL_OPTIONS,
    ask_trading_desk,
    evaluate_risk_execution_candidates,
    resolve_gemini_api_key,
    run_news_sentiment_batch,
    scan_momentum_and_volume,
)


def _read_kite_from_local_toml() -> dict[str, Any]:
    path = Path(__file__).resolve().parent / ".streamlit" / "secrets.toml"
    if not path.is_file():
        return {}
    try:
        with path.open("rb") as handle:
            return tomllib.load(handle).get("kite", {}) or {}
    except (OSError, tomllib.TOMLDecodeError):
        return {}


def _load_kite_secret_defaults() -> dict[str, str]:
    """Read optional [kite] defaults from st.secrets or local secrets.toml."""
    for getter in (lambda: st.secrets.get("kite", {}), _read_kite_from_local_toml):
        try:
            section = getter()
            if isinstance(section, dict) and section:
                return {
                    "api_key": str(section.get("api_key", "") or "").strip(),
                    "api_secret": str(section.get("api_secret", "") or "").strip(),
                    "access_token": str(section.get("access_token", "") or "").strip(),
                }
        except Exception:
            continue
    return {"api_key": "", "api_secret": "", "access_token": ""}


def _ensure_desk_state() -> None:
    """Initialize all session state keys for the 3-agent trading desk."""
    defaults_kite = _load_kite_secret_defaults()
    defaults_alerts = load_alert_config_defaults()

    st.session_state.setdefault("kite_api_key", defaults_kite["api_key"])
    st.session_state.setdefault("kite_api_secret", defaults_kite["api_secret"])
    st.session_state.setdefault("kite_access_token", defaults_kite["access_token"])
    st.session_state.setdefault("kite_profile", None)
    st.session_state.setdefault("kite_margins", None)
    st.session_state.setdefault("kite_orders", None)
    st.session_state.setdefault("kite_holdings", None)
    st.session_state.setdefault("kite_positions", None)

    st.session_state.setdefault("alert_telegram_token", defaults_alerts["telegram_bot_token"])
    st.session_state.setdefault("alert_telegram_chat_id", defaults_alerts["telegram_chat_id"])
    st.session_state.setdefault("alert_whatsapp_provider", defaults_alerts["whatsapp_provider"])
    st.session_state.setdefault("alert_twilio_sid", defaults_alerts["twilio_account_sid"])
    st.session_state.setdefault("alert_twilio_token", defaults_alerts["twilio_auth_token"])
    st.session_state.setdefault("alert_twilio_from", defaults_alerts["twilio_whatsapp_from"])
    st.session_state.setdefault("alert_whatsapp_to", defaults_alerts["whatsapp_to"])
    st.session_state.setdefault("alert_meta_token", defaults_alerts["meta_access_token"])
    st.session_state.setdefault("alert_meta_phone_id", defaults_alerts["meta_phone_number_id"])
    st.session_state.setdefault("alert_enable_telegram", bool(defaults_alerts["telegram_bot_token"]))
    st.session_state.setdefault("alert_enable_whatsapp", bool(defaults_alerts["whatsapp_to"]))
    st.session_state.setdefault("alert_auto_dispatch", False)
    st.session_state.setdefault("alert_cooldown_mins", 30)
    st.session_state.setdefault("alert_dispatch_log", [])
    st.session_state.setdefault("shock_monitor_enabled", True)
    st.session_state.setdefault("shock_crash_pct", -1.2)
    st.session_state.setdefault("shock_spike_pct", 1.2)
    st.session_state.setdefault("shock_cooldown_mins", int(st.session_state.get("alert_cooldown_mins", 30)))
    st.session_state.setdefault("shock_last_alert_at", "")
    st.session_state.setdefault("shock_last_state", {})
    st.session_state.setdefault("premarket_briefing_enabled", True)
    st.session_state.setdefault("premarket_last_sent_date", "")
    st.session_state.setdefault("newsnow_enabled", True)
    st.session_state.setdefault("newsnow_seen_titles", [])
    st.session_state.setdefault("newsnow_latest", [])

    st.session_state.setdefault("ai_desk_gemini_key", "")
    st.session_state.setdefault(
        "ai_desk_model",
        os.environ.get("GEMINI_MODEL", DEFAULT_GEMINI_MODEL),
    )
    st.session_state.setdefault("ai_news_batch_rows", [])
    st.session_state.setdefault("ai_news_reports", {})
    st.session_state.setdefault("ai_momentum_rows", [])
    st.session_state.setdefault("ai_momentum_note", "")
    st.session_state.setdefault("ai_candidate_bundles", [])
    st.session_state.setdefault("shadow_signals", [])
    st.session_state.setdefault("ai_desk_result", None)
    st.session_state.setdefault("ai_desk_qa", [])
    st.session_state.setdefault("ai_execution_log", [])
    st.session_state.setdefault("ai_last_order_banner", None)
    st.session_state.setdefault("ai_last_scan_ist", "")
    st.session_state.setdefault("ai_force_outside_hours", True)
    st.session_state.setdefault("ai_autopilot_enabled", False)


def _current_alert_config() -> dict[str, str]:
    return {
        "telegram_bot_token": st.session_state.get("alert_telegram_token", ""),
        "telegram_chat_id": st.session_state.get("alert_telegram_chat_id", ""),
        "whatsapp_provider": st.session_state.get("alert_whatsapp_provider", "Twilio"),
        "twilio_account_sid": st.session_state.get("alert_twilio_sid", ""),
        "twilio_auth_token": st.session_state.get("alert_twilio_token", ""),
        "twilio_whatsapp_from": st.session_state.get("alert_twilio_from", ""),
        "whatsapp_to": st.session_state.get("alert_whatsapp_to", ""),
        "meta_access_token": st.session_state.get("alert_meta_token", ""),
        "meta_phone_number_id": st.session_state.get("alert_meta_phone_id", ""),
    }


def _active_kite_client() -> KiteClient | None:
    api_key = st.session_state.get("kite_api_key", "").strip()
    token = st.session_state.get("kite_access_token", "").strip()
    if not api_key or not token:
        return None
    try:
        return KiteClient(api_key=api_key, access_token=token)
    except ValueError:
        return None


def _sync_kite_account(client: KiteClient) -> None:
    st.session_state.kite_profile = client.get_profile()
    st.session_state.kite_margins = client.get_margins("equity")
    st.session_state.kite_orders = client.get_orders()
    st.session_state.kite_holdings = client.get_holdings()
    st.session_state.kite_positions = client.get_positions()


def _available_equity_cash(margins: dict[str, Any] | None) -> float | None:
    if not isinstance(margins, dict):
        return None
    available = margins.get("available")
    if isinstance(available, dict):
        for key in ("live_balance", "cash", "opening_balance"):
            val = available.get(key)
            if val is not None:
                try:
                    return float(val)
                except (TypeError, ValueError):
                    continue
    net = margins.get("net")
    if net is not None:
        try:
            return float(net)
        except (TypeError, ValueError):
            pass
    return None


def _prefill_ticket_state(plan: dict[str, Any], live_price: float) -> None:
    st.session_state["desk_ticket_exchange"] = plan.get("exchange", "NSE")
    st.session_state["desk_ticket_symbol"] = plan.get("tradingsymbol", "")
    action = plan.get("action", "BUY")
    st.session_state["desk_ticket_side"] = "SELL" if action == "SELL" else "BUY"
    st.session_state["desk_ticket_product"] = plan.get("product", "MIS")
    otype = plan.get("order_type", "LIMIT")
    st.session_state["desk_ticket_order_type"] = otype if otype in ("MARKET", "LIMIT", "SL") else "LIMIT"
    st.session_state["desk_ticket_qty"] = max(1, int(plan.get("quantity") or 1))
    price_val = float(plan.get("entry_price") or live_price or 1.0)
    st.session_state["desk_ticket_price"] = round(max(0.05, price_val), 2)
    sl_val = float(plan.get("stop_loss") or price_val * 0.98)
    st.session_state["desk_ticket_trigger"] = round(max(0.05, sl_val), 2)


def _record_alert_dispatch(
    *,
    ticker: str,
    action: str,
    kind: str,
    results: list[dict[str, Any]],
) -> None:
    now_str = now_ist().isoformat()
    for res in results:
        st.session_state.alert_dispatch_log.insert(0, {
            "Time (IST)": now_ist().strftime("%Y-%m-%d %H:%M:%S"),
            "timestamp_iso": now_str,
            "Kind": kind,
            "ticker": ticker,
            "action": action,
            "Channel": res.get("channel", ""),
            "Status": "Sent" if res.get("ok") else res.get("error", "Failed"),
        })


def _render_kite_panel() -> KiteClient | None:
    client = _active_kite_client()
    profile = st.session_state.get("kite_profile")
    cash = _available_equity_cash(st.session_state.get("kite_margins"))

    if client and isinstance(profile, dict) and profile.get("user_id"):
        badge = f"Connected: {profile.get('user_name', '')} ({profile.get('user_id')})"
        if cash is not None:
            badge += f" · Cash ₹{cash:,.2f}"
    elif client:
        badge = "Credentials entered (click Sync Kite account)"
    else:
        badge = "Not connected"

    kite_exp = st.expander(
        f"Zerodha Kite Connect — {badge}",
        expanded=False,
        on_change="rerun",
        key="kite_connect_expander",
    )
    if kite_exp.open:
        with kite_exp:
            st.caption(
                "Connect Zerodha Kite Connect v3 to place live NSE/BSE orders directly from AI signals."
            )
            auth_mode = st.segmented_control(
                "Kite connection method",
                ["Direct Access Token", "Generate via Request Token"],
                default="Direct Access Token",
                key="kite_auth_mode_ctrl",
            )
            col_a, col_b = st.columns(2)
            st.session_state.kite_api_key = col_a.text_input(
                "Kite API Key",
                value=st.session_state.kite_api_key,
                type="password",
                key="kite_api_key_input",
            ).strip()

            if auth_mode == "Generate via Request Token":
                st.session_state.kite_api_secret = col_b.text_input(
                    "Kite API Secret",
                    value=st.session_state.kite_api_secret,
                    type="password",
                    key="kite_api_secret_input",
                ).strip()

                step_col1, step_col2 = st.columns([1.2, 2], vertical_alignment="bottom")
                if st.session_state.kite_api_key:
                    step_col1.link_button(
                        "1. Open Kite Login",
                        kite_login_url(st.session_state.kite_api_key),
                        icon=":material/open_in_new:",
                        width="stretch",
                    )
                else:
                    step_col1.caption("Enter API Key first to open Kite login.")

                req_token_in = step_col2.text_input(
                    "2. Paste request_token or redirect URL",
                    placeholder="e.g. https://127.0.0.1/?request_token=...&status=success",
                    key="kite_request_token_input",
                )
                if st.button(
                    "Exchange for Access Token",
                    icon=":material/key:",
                    type="primary",
                    key="kite_exchange_btn",
                ):
                    try:
                        session_data = exchange_request_token(
                            st.session_state.kite_api_key,
                            st.session_state.kite_api_secret,
                            req_token_in,
                        )
                        st.session_state.kite_access_token = session_data["access_token"]
                        new_client = _active_kite_client()
                        if new_client:
                            _sync_kite_account(new_client)
                        st.success("Kite access token generated and account synced.")
                        st.rerun()
                    except (ValueError, KiteAPIError) as exc:
                        st.error(f"Kite login failed: {exc}")
            else:
                st.session_state.kite_access_token = col_b.text_input(
                    "Kite Access Token",
                    value=st.session_state.kite_access_token,
                    type="password",
                    key="kite_access_token_input",
                ).strip()

            btn_row = st.container(horizontal=True)
            if btn_row.button(
                "Sync Kite account",
                icon=":material/sync:",
                disabled=_active_kite_client() is None,
                key="kite_sync_btn",
            ):
                active = _active_kite_client()
                if active:
                    try:
                        with st.spinner("Syncing Zerodha Kite margins, positions, and orders..."):
                            _sync_kite_account(active)
                        st.success("Kite account synced.")
                    except KiteAPIError as exc:
                        st.error(f"Kite sync failed: {exc}")

            if btn_row.button(
                "Disconnect Kite",
                icon=":material/link_off:",
                disabled=not st.session_state.kite_access_token,
                key="kite_disconnect_btn",
            ):
                st.session_state.kite_access_token = ""
                st.session_state.kite_profile = None
                st.session_state.kite_margins = None
                st.session_state.kite_orders = None
                st.session_state.kite_holdings = None
                st.session_state.kite_positions = None
                st.rerun()

            if isinstance(st.session_state.kite_orders, list) and st.session_state.kite_orders:
                with st.expander("Today's Kite orders", expanded=False):
                    orders_df = pd.DataFrame(st.session_state.kite_orders)
                    keep_cols = [
                        c for c in (
                            "order_id", "tradingsymbol", "exchange", "transaction_type",
                            "quantity", "product", "order_type", "price", "status", "status_message",
                        ) if c in orders_df.columns
                    ]
                    st.dataframe(
                        orders_df[keep_cols] if keep_cols else orders_df,
                        width="stretch",
                        hide_index=True,
                        alt="Today's Zerodha Kite orders",
                    )

    return _active_kite_client()


def _render_alerts_panel() -> None:
    tg_ready = bool(st.session_state.alert_telegram_token and st.session_state.alert_telegram_chat_id)
    wa_ready = bool(st.session_state.alert_whatsapp_to and (
        (st.session_state.alert_twilio_sid and st.session_state.alert_twilio_token)
        or (st.session_state.alert_meta_token and st.session_state.alert_meta_phone_id)
    ))
    badge_parts = []
    if tg_ready:
        badge_parts.append("Telegram ready")
    if wa_ready:
        badge_parts.append("WhatsApp ready")
    badge = " · ".join(badge_parts) if badge_parts else "Not configured"

    alert_exp = st.expander(
        f"Telegram & WhatsApp Alerts — {badge}",
        expanded=False,
        on_change="rerun",
        key="alerts_config_expander",
    )
    if alert_exp.open:
        with alert_exp:
            st.caption(
                "Configure Telegram Bot API and WhatsApp (Twilio or Meta Cloud API) for trade alerts and session summaries."
            )
            tg_col, wa_col = st.columns(2)
            with tg_col:
                st.markdown("**Telegram Bot**")
                st.session_state.alert_enable_telegram = st.toggle(
                    "Enable Telegram alerts",
                    value=st.session_state.alert_enable_telegram,
                    key="alert_tg_toggle",
                )
                st.session_state.alert_telegram_token = st.text_input(
                    "Bot Token (@BotFather)",
                    value=st.session_state.alert_telegram_token,
                    type="password",
                    key="alert_tg_token_in",
                ).strip()
                st.session_state.alert_telegram_chat_id = st.text_input(
                    "Chat ID / Channel ID",
                    value=st.session_state.alert_telegram_chat_id,
                    key="alert_tg_chat_in",
                ).strip()

            with wa_col:
                st.markdown("**WhatsApp**")
                st.session_state.alert_enable_whatsapp = st.toggle(
                    "Enable WhatsApp alerts",
                    value=st.session_state.alert_enable_whatsapp,
                    key="alert_wa_toggle",
                )
                wa_prov = st.segmented_control(
                    "WhatsApp API provider",
                    ["Twilio", "Meta Cloud"],
                    default=st.session_state.alert_whatsapp_provider
                    if st.session_state.alert_whatsapp_provider in ("Twilio", "Meta Cloud")
                    else "Twilio",
                    key="alert_wa_provider_ctrl",
                )
                st.session_state.alert_whatsapp_provider = wa_prov or "Twilio"
                st.session_state.alert_whatsapp_to = st.text_input(
                    "Recipient WhatsApp number (with country code)",
                    value=st.session_state.alert_whatsapp_to,
                    placeholder="+9198XXXXXXXX",
                    key="alert_wa_to_in",
                ).strip()

                if st.session_state.alert_whatsapp_provider == "Meta Cloud":
                    st.session_state.alert_meta_token = st.text_input(
                        "Meta Cloud Access Token",
                        value=st.session_state.alert_meta_token,
                        type="password",
                        key="alert_meta_tok_in",
                    ).strip()
                    st.session_state.alert_meta_phone_id = st.text_input(
                        "Meta Phone Number ID",
                        value=st.session_state.alert_meta_phone_id,
                        key="alert_meta_pid_in",
                    ).strip()
                else:
                    st.session_state.alert_twilio_sid = st.text_input(
                        "Twilio Account SID",
                        value=st.session_state.alert_twilio_sid,
                        key="alert_tw_sid_in",
                    ).strip()
                    st.session_state.alert_twilio_token = st.text_input(
                        "Twilio Auth Token",
                        value=st.session_state.alert_twilio_token,
                        type="password",
                        key="alert_tw_tok_in",
                    ).strip()
                    st.session_state.alert_twilio_from = st.text_input(
                        "Twilio From WhatsApp",
                        value=st.session_state.alert_twilio_from,
                        placeholder="whatsapp:+14155238886",
                        key="alert_tw_from_in",
                    ).strip()

            r1, r2, r3 = st.columns([1.4, 1.2, 1.2], vertical_alignment="bottom")
            st.session_state.alert_auto_dispatch = r1.toggle(
                "Auto-send alerts on live BUY/SELL signals",
                value=st.session_state.alert_auto_dispatch,
                key="alert_auto_toggle",
            )
            st.session_state.alert_cooldown_mins = int(
                r2.number_input(
                    "Duplicate cooldown (min)",
                    min_value=5,
                    max_value=240,
                    value=int(st.session_state.alert_cooldown_mins),
                    step=5,
                    key="alert_cooldown_in",
                )
            )
            if r3.button("Send test alert", icon=":material/notifications_active:", width="stretch", key="alert_test_btn"):
                results = dispatch_alerts(
                    f"UniSync AI Trading Desk test alert ({now_ist().strftime('%d %b %Y, %H:%M IST')}).",
                    _current_alert_config(),
                    send_telegram=st.session_state.alert_enable_telegram,
                    send_whatsapp=st.session_state.alert_enable_whatsapp,
                )
                _record_alert_dispatch(ticker="SYSTEM", action="TEST", kind="Test", results=results)
                for res in results:
                    if res.get("ok"):
                        st.success(f"{res['channel']}: delivered.")
                    else:
                        st.error(res.get("error", "Delivery failed."))

            st.markdown("save")
            st.caption("Token/ID auto-load from saved settings in every session — no need to re-enter them.")
            if st.button(
                "Save",
                icon=":material/save:",
                width="stretch",
                key="alert_save_permanent_btn",
            ):
                _is_meta = (st.session_state.get("alert_whatsapp_provider") or "Twilio") == "Meta Cloud"
                _updates = {
                    "telegram_bot_token": st.session_state.get("alert_telegram_token", ""),
                    "telegram_chat_id": st.session_state.get("alert_telegram_chat_id", ""),
                    "whatsapp_provider": st.session_state.get("alert_whatsapp_provider", "Twilio"),
                    "whatsapp_to": st.session_state.get("alert_whatsapp_to", ""),
                }
                if _is_meta:
                    _updates.update({
                        "meta_access_token": st.session_state.get("alert_meta_token", ""),
                        "meta_phone_number_id": st.session_state.get("alert_meta_phone_id", ""),
                    })
                else:
                    _updates.update({
                        "twilio_account_sid": st.session_state.get("alert_twilio_sid", ""),
                        "twilio_auth_token": st.session_state.get("alert_twilio_token", ""),
                        "twilio_whatsapp_from": st.session_state.get("alert_twilio_from", ""),
                    })
                _ok, _msg = save_alert_config_to_toml(_updates)
                if _ok:
                    st.success("✅ Saved permanently.")
                else:
                    st.error(f"Could not save: {_msg}")

            st.markdown("#### 🚨 Market Shock Monitor (crash / surge alerts)")
            st.session_state.shock_monitor_enabled = st.toggle(
                "Enable market shock alerts (NIFTY / SENSEX / BANK)",
                value=bool(st.session_state.shock_monitor_enabled),
                key="shock_monitor_toggle",
                help="Alerts fire on Telegram/WhatsApp (with cooldown) when an index crosses the crash/spike threshold during the day.",
            )
            sh1, sh2 = st.columns(2)
            st.session_state.shock_crash_pct = float(sh1.number_input(
                "Crash alert at (Day % ≤)", min_value=-5.0, max_value=-0.3,
                value=float(st.session_state.shock_crash_pct), step=0.1,
                key="shock_crash_pct_in",
                help="e.g. -1.2 means a CRASH alert when the index falls -1.2% or more in a day.",
            ))
            st.session_state.shock_spike_pct = float(sh2.number_input(
                "Surge alert at (Day % ≥)", min_value=0.3, max_value=5.0,
                value=float(st.session_state.shock_spike_pct), step=0.1,
                key="shock_spike_pct_in",
                help="e.g. +1.2 means a SURGE alert when the index rises +1.2% or more in a day.",
            ))
            st.session_state.shock_cooldown_mins = int(st.number_input(
                "Shock alert cooldown (min)", min_value=5, max_value=240,
                value=int(st.session_state.get("shock_cooldown_mins", st.session_state.alert_cooldown_mins)),
                step=5, key="shock_cooldown_in",
            ))
            st.caption("The monitor runs only while this page/tab stays open.")

            st.markdown("#### 🌅 Pre-Market Briefing")
            st.session_state.premarket_briefing_enabled = st.toggle(
                "Send pre-market briefing at 08:30 IST (once/day)",
                value=bool(st.session_state.get("premarket_briefing_enabled", True)),
                key="premarket_toggle",
                help="Sent once daily at 08:30 IST: overnight headlines, indices and top movers via Telegram / WhatsApp.",
            )


def _record_shadow_signals(bundles, *, timeframe: str, persist_profile_fn) -> int:
    """Save fresh BUY/SELL recommendations to the shadow tracker.

    Accuracy test only: no order is placed and no paper position is created.
    Returns how many *new* records were added (replays/dedupes add 0).
    """
    try:
        from signal_tracker import build_signal_records, merge_records

        now = now_ist()
        horizon = 30 if "Swing" in str(timeframe or "") else 10
        fresh = build_signal_records(
            bundles,
            recorded_at=now.strftime("%Y-%m-%d %H:%M:%S"),
            horizon_days=horizon,
            timeframe=str(timeframe or ""),
        )
        if not fresh:
            return 0
        merged, added = merge_records(st.session_state.get("shadow_signals", []), fresh)
        if added:
            st.session_state["shadow_signals"] = merged[-1000:]
            try:
                persist_profile_fn()
            except Exception as exc:
                print(f"Shadow signal save error: {type(exc).__name__}")
        return added
    except Exception as exc:
        print(f"Shadow signal tracking error: {type(exc).__name__}")
        return 0


def _fetch_daily_bars(ticker: str) -> list[dict[str, Any]]:
    """Last ~45 daily bars as plain dicts for outcome checking."""
    try:
        import yfinance as yf

        hist = yf.Ticker(ticker).history(period="3mo", interval="1d", auto_adjust=False)
        if hist is None or hist.empty or "Close" not in hist:
            return []
        close = hist["Close"].astype(float)
        high = hist["High"].astype(float) if "High" in hist else close
        low = hist["Low"].astype(float) if "Low" in hist else close
        out = []
        for ts, cl, hi, lo in zip(close.index, close, high, low):
            try:
                day = pd.Timestamp(ts).strftime("%Y-%m-%d")
            except Exception:
                day = str(ts)[:10]
            out.append({"date": day, "close": float(cl), "high": float(hi), "low": float(lo)})
        return out
    except Exception:
        return []


def _cycle_cache_key(tickers, interval, min_vol_ratio, min_move_pct, capital,
                     max_risk_pct, max_alloc_pct, product, timeframe, user_notes,
                     use_ai, model) -> str:
    """Stable key for caching one 3-agent cycle result (disk, 15 min).

    Gemini calls are the expensive part: if the user clicks Run again with
    identical inputs within 15 minutes, we replay the stored cycle instead
    of re-burning API quota. Key includes every input that changes output.
    """
    import hashlib, json as _json
    raw = _json.dumps({
        "t": sorted(tickers), "i": interval, "v": min_vol_ratio, "m": min_move_pct,
        "c": capital, "r": max_risk_pct, "a": max_alloc_pct, "p": product,
        "tf": timeframe, "n": user_notes or "", "ai": bool(use_ai), "model": model,
    }, sort_keys=True)
    return "cycle:" + hashlib.sha256(raw.encode()).hexdigest()[:16]


def _execute_three_agent_cycle(
    *,
    tickers: list[str],
    get_stock_full_fn: Callable[[str], dict[str, Any]],
    interval: str,
    min_vol_ratio: float,
    min_move_pct: float,
    capital: float,
    max_risk_pct: float,
    max_alloc_pct: float,
    product: str,
    timeframe: str,
    user_notes: str,
    api_key: str,
    model: str,
    use_ai: bool,
    force_outside_hours: bool,
    show_live_status: bool = True,
    persist_profile_fn: Callable[[], None] | None = None,
) -> None:
    """Run Agent 1 (08:30-15:30 News), Agent 2 (Live Momentum/Volume), and Agent 3 (Risk & Alerts).

    LAZY BY DESIGN: this only runs on an explicit button click (manual scan
    form submit) or when the user opts into the auto-scan loop. Identical
    repeat clicks within 15 min replay the disk-cached cycle (no Gemini
    re-spend); alerts are still re-dispatched through the normal cooldown
    path, which guards against duplicates.
    """
    import disk_cache as _dc

    _ckey = _cycle_cache_key(
        tickers, interval, min_vol_ratio, min_move_pct, capital,
        max_risk_pct, max_alloc_pct, product, timeframe, user_notes, use_ai, model,
    )
    _cached_cycle = _dc.get_value(_ckey, 15 * 60)
    if _cached_cycle and _cached_cycle.get("bundles") is not None:
        st.session_state.ai_news_batch_rows = _cached_cycle.get("news_rows", [])
        st.session_state.ai_news_reports = _cached_cycle.get("news_reports", {})
        st.session_state.ai_momentum_rows = _cached_cycle.get("mom_rows", [])
        st.session_state.ai_momentum_note = _cached_cycle.get("mom_note", "")
        st.session_state.ai_candidate_bundles = _cached_cycle["bundles"]
        st.session_state.ai_last_scan_ist = _cached_cycle.get("scan_at", "")
        if _cached_cycle["bundles"]:
            st.session_state.ai_desk_result = _cached_cycle["bundles"][0]
            st.session_state.ai_desk_qa = []
            _prefill_ticket_state(
                _cached_cycle["bundles"][0]["strategist"],
                _cached_cycle["bundles"][0]["live"],
            )
        # Cached replay par bhi shadow-record karo (same date+levels dedupe
        # hota hai, duplicate record nahi banega).
        if persist_profile_fn is not None:
            _added_shadow = _record_shadow_signals(
                _cached_cycle["bundles"], timeframe=timeframe,
                persist_profile_fn=persist_profile_fn)
            if _added_shadow:
                st.caption(f"Signal Tracker: {_added_shadow} new recommendation(s) recorded for accuracy testing.")
        st.caption("♻️ Same inputs — reusing the previous scan result (Gemini was not re-run). Change parameters for a fresh scan, or wait 15 minutes.")
        return
    session = market_session_status()
    run_news = session["in_news_window"] or force_outside_hours
    run_momentum = session["in_live_market"] or force_outside_hours

    def _run_pipeline() -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], str]:
        news_rows: list[dict[str, Any]] = st.session_state.ai_news_batch_rows
        news_reports: dict[str, dict[str, Any]] = st.session_state.ai_news_reports
        if run_news:
            news_rows, news_reports = run_news_sentiment_batch(
                tickers,
                get_stock_full_fn,
                api_key=api_key,
                model=model,
                user_notes=user_notes,
                use_ai=use_ai,
            )
            st.session_state.ai_news_batch_rows = news_rows
            st.session_state.ai_news_reports = news_reports

        mom_rows: list[dict[str, Any]] = st.session_state.ai_momentum_rows
        mom_note: str = st.session_state.ai_momentum_note
        if run_momentum:
            mom_rows, mom_note = scan_momentum_and_volume(
                tickers,
                interval=interval,
                min_vol_ratio=min_vol_ratio,
                min_move_pct=min_move_pct,
                api_key=api_key,
                model=model,
                use_ai=use_ai,
            )
            st.session_state.ai_momentum_rows = mom_rows
            st.session_state.ai_momentum_note = mom_note

        # Fall back to news-sorted tickers if market hasn't opened yet (08:30-09:15 prep)
        eval_input = mom_rows
        if not eval_input and news_rows:
            eval_input = [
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
            get_stock_full_fn,
            capital=capital,
            max_risk_pct=max_risk_pct,
            max_allocation_pct=max_alloc_pct,
            product=product,
            timeframe=timeframe,
            api_key=api_key,
            model=model,
            use_ai=use_ai,
            max_candidates=3,
        )
        return news_rows, mom_rows, bundles, mom_note

    if show_live_status:
        with st.status(":shimmer[Running 3-agent trading cycle...]", type="compact", expanded=False) as status_box:
            with st.status(
                "Agent 1 · News & Sentiment (08:30–15:30 IST)",
                type="step",
            ) as s1:
                if not run_news:
                    st.write("Skipped: outside 08:30–15:30 IST window (enable Force Run to override).")
                    s1.update(label="Agent 1 · Waiting for 08:30 IST window", state="complete")
                else:
                    news_rows, news_reports = run_news_sentiment_batch(
                        tickers,
                        get_stock_full_fn,
                        api_key=api_key,
                        model=model,
                        user_notes=user_notes,
                        use_ai=use_ai,
                    )
                    st.session_state.ai_news_batch_rows = news_rows
                    st.session_state.ai_news_reports = news_reports
                    st.write(f"Scored headlines for **{len(news_rows)}** stocks.")
                    s1.update(label=f"Agent 1 · News scored ({len(news_rows)} stocks)", state="complete")

            with st.status(
                "Agent 2 · Momentum & Volume Scanner (Live Market)",
                type="step",
            ) as s2:
                if not run_momentum:
                    st.write("Skipped: outside 09:15–15:30 IST live hours (enable Force Run to override).")
                    s2.update(label="Agent 2 · Waiting for 09:15 IST open", state="complete")
                else:
                    mom_rows, mom_note = scan_momentum_and_volume(
                        tickers,
                        interval=interval,
                        min_vol_ratio=min_vol_ratio,
                        min_move_pct=min_move_pct,
                        api_key=api_key,
                        model=model,
                        use_ai=use_ai,
                    )
                    st.session_state.ai_momentum_rows = mom_rows
                    st.session_state.ai_momentum_note = mom_note
                    qual_count = sum(1 for r in mom_rows if r.get("Qualifies"))
                    st.write(f"Scanned **{len(mom_rows)}** symbols · **{qual_count}** volume/momentum breakouts.")
                    s2.update(label=f"Agent 2 · {qual_count} live breakouts found", state="complete")

            with st.status(
                "Agent 3 · Risk & Execution Manager (Sizing + Alerts)",
                type="step",
            ) as s3:
                eval_input = st.session_state.ai_momentum_rows
                if not eval_input and st.session_state.ai_news_batch_rows:
                    eval_input = [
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
                        for r in st.session_state.ai_news_batch_rows[:3]
                    ]
                bundles = evaluate_risk_execution_candidates(
                    eval_input,
                    st.session_state.ai_news_reports,
                    get_stock_full_fn,
                    capital=capital,
                    max_risk_pct=max_risk_pct,
                    max_allocation_pct=max_alloc_pct,
                    product=product,
                    timeframe=timeframe,
                    api_key=api_key,
                    model=model,
                    use_ai=use_ai,
                    max_candidates=3,
                )
                st.write(f"Prepared **{len(bundles)}** risk-checked trade plans.")
                s3.update(label=f"Agent 3 · {len(bundles)} trade plans ready", state="complete")

            status_box.update(
                label=f"3-Agent cycle complete at {now_ist().strftime('%H:%M:%S IST')}",
                state="complete",
            )
    else:
        _, _, bundles, _ = _run_pipeline()

    st.session_state.ai_last_scan_ist = now_ist().strftime("%Y-%m-%d %H:%M:%S IST")
    st.session_state.ai_candidate_bundles = bundles
    _added_shadow = 0
    if persist_profile_fn is not None:
        _added_shadow = _record_shadow_signals(
            bundles, timeframe=timeframe, persist_profile_fn=persist_profile_fn)
    if _added_shadow:
        st.caption(f"Signal Tracker: {_added_shadow} new recommendation(s) recorded for accuracy testing.")
    elif bundles:
        _hold_tickers = ", ".join(
            f"{(b.get('ticker') or '')}:{(b.get('strategist') or {}).get('action', '?')}"
            for b in bundles if isinstance(b, dict)
        )
        st.caption(f"Signal Tracker: 0 new recommendation(s) recorded — scan ke signals: {_hold_tickers}. Sirf BUY/SELL record hote hain.")
    if bundles:
        st.session_state.ai_desk_result = bundles[0]
        st.session_state.ai_desk_qa = []
        _prefill_ticket_state(bundles[0]["strategist"], bundles[0]["live"])

    # Persist this cycle (15-min TTL in the read above) so an identical
    # repeat click replays it instead of re-calling Gemini. Best effort:
    # bundles contain only plain dicts/numbers, so JSON round-trip is safe.
    try:
        _dc.set_value(_ckey, {
            "news_rows": st.session_state.ai_news_batch_rows,
            "news_reports": st.session_state.ai_news_reports,
            "mom_rows": st.session_state.ai_momentum_rows,
            "mom_note": st.session_state.ai_momentum_note,
            "bundles": bundles,
            "scan_at": st.session_state.ai_last_scan_ist,
        })
    except Exception:
        pass

    if st.session_state.alert_auto_dispatch and (
        st.session_state.alert_enable_telegram or st.session_state.alert_enable_whatsapp
    ):
        cfg = _current_alert_config()
        cooldown = int(st.session_state.alert_cooldown_mins)
        for bundle in bundles:
            action = bundle["strategist"]["action"]
            verdict = bundle["risk"]["verdict"]
            if action in ("BUY", "SELL") and verdict in ("APPROVED", "CAUTION"):
                if should_send_alert(st.session_state.alert_dispatch_log, bundle["ticker"], action, cooldown):
                    alert_text = format_trade_alert(bundle, execution_status="Auto-Alert Triggered")
                    res_list = dispatch_alerts(
                        alert_text,
                        cfg,
                        send_telegram=st.session_state.alert_enable_telegram,
                        send_whatsapp=st.session_state.alert_enable_whatsapp,
                    )
                    _record_alert_dispatch(
                        ticker=bundle["ticker"],
                        action=action,
                        kind="Auto Signal",
                        results=res_list,
                    )


def render_ai_trading_desk(
    *,
    selected: dict[str, Any] | None,
    get_stock_full_fn: Callable[[str], dict[str, Any]],
    apply_paper_trade_fn: Callable[..., tuple[Any, float, str]],
    persist_profile_fn: Callable[[], None],
) -> None:
    """Render the 3-Agent Live AI Trading Desk tab inside stockapp.py."""
    _ensure_desk_state()
    session = market_session_status()

    st.subheader("3-Agent Live AI Trading System")

    # IST market window status bar — professional agent cards
    def _agent_card(col, *, icon, name, window, value, note, accent, active=False):
        esc = html.escape
        pill_bg, pill_fg = ("#dcfce7", "#166534") if active else ("#f1f5f9", "#64748b")
        col.markdown(
            f"""
            <div style="border:1px solid #e2e8f0;border-top:3px solid {accent};border-radius:10px;padding:12px 14px;background:#ffffff;height:100%;box-shadow:0 1px 2px rgba(15,23,42,0.04);">
              <div style="font-size:0.72rem;font-weight:600;letter-spacing:0.08em;text-transform:uppercase;color:#64748b;">{icon} {esc(name)}</div>
              <div style="font-size:0.78rem;color:#94a3b8;margin-top:2px;">{esc(window)}</div>
              <div style="font-size:1.35rem;font-weight:700;color:#0f172a;line-height:1.2;margin-top:6px;">{esc(value)}</div>
              <div style="margin-top:6px;">
                <span style="display:inline-block;background:{pill_bg};color:{pill_fg};font-size:0.72rem;font-weight:600;padding:2px 8px;border-radius:999px;">{esc(note)}</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    agent1_active = bool(session["in_news_window"])
    agent2_active = bool(session["in_live_market"])
    w1, w2, w3, w4 = st.columns(4)
    _agent_card(
        w1, icon="🕐", name="IST Session", window="Market hours", value=session["phase"],
        note=session["timestamp_ist"], accent="#2563eb", active=True,
    )
    _agent_card(
        w2, icon="📰", name="Agent 1 · News", window="08:30–15:30 IST",
        value="ACTIVE" if agent1_active else "STANDBY",
        note="Override ON" if st.session_state.ai_force_outside_hours and not agent1_active else "Scheduled",
        accent="#7c3aed", active=agent1_active,
    )
    _agent_card(
        w3, icon="📈", name="Agent 2 · Momentum", window="09:15–15:30 IST",
        value="LIVE" if agent2_active else "STANDBY",
        note="Override ON" if st.session_state.ai_force_outside_hours and not agent2_active else "Scheduled",
        accent="#0891b2", active=agent2_active,
    )
    _agent_card(
        w4, icon="🛡️", name="Agent 3 · Risk", window="Execution & alerts",
        value=st.session_state.ai_last_scan_ist or "Not run yet",
        note=f"{len(st.session_state.alert_dispatch_log)} alert{'s' if len(st.session_state.alert_dispatch_log) != 1 else ''} sent",
        accent="#16a34a", active=bool(st.session_state.alert_dispatch_log),
    )

    # NOTE: Kite + Telegram/WhatsApp alert panels are rendered at the very
    # BOTTOM of this page (Settings & Connections) so daily users land
    # straight on the scan/result flow. But the live fragments below read
    # their toggles/tokens from session_state, so resolve the kite client
    # here (state is already seeded by _ensure_desk_state above).
    kite_client = _active_kite_client()

    # ---------- Market Shock Monitor (live crash/surge banner + alerts) ----------
    # 180s (was 60s): yfinance calls are the main source of page lag.
    @st.fragment(run_every="180s")
    def _shock_monitor_fragment() -> None:
        import yfinance as yf  # local import: fragment runs independently

        indices = {"NIFTY 50": "^NSEI", "SENSEX": "^BSESN", "NIFTY BANK": "^NSEBANK"}
        snaps: dict[str, dict[str, Any]] = {}
        for label, ticker in indices.items():
            try:
                hist = yf.Ticker(ticker).history(period="5d", interval="5m", auto_adjust=False)
                if hist.empty or "Close" not in hist:
                    continue
                close = hist["Close"].dropna()
                if close.empty:
                    continue
                latest = float(close.iloc[-1])
                prev = float(close.iloc[-2]) if len(close) > 1 else latest
                chg = (latest - prev) / prev * 100 if prev else 0.0
                snaps[label] = {"price": latest, "change_pct": chg}
            except Exception:
                continue
        if not snaps:
            return
        shock = check_market_shock(
            snaps,
            crash_pct=float(st.session_state.get("shock_crash_pct", -1.2)),
            spike_pct=float(st.session_state.get("shock_spike_pct", 1.2)),
        )
        st.session_state.shock_last_state = shock or {}
        if shock:
            kind = shock["kind"]
            if kind == "CRASH":
                st.error(
                    f"🔴 MARKET CRASH: {shock['index']} {shock['change_pct']:+.2f}% aaj — "
                    "pause fresh buys, check holdings support/stop-loss. Details are in the alerts log below.",
                    icon=":material/warning:",
                )
            else:
                st.success(
                    f"🟢 MARKET SURGE: {shock['index']} {shock['change_pct']:+.2f}% aaj — "
                    "momentum strong hai, sirf confirmed breakouts me entry socho.",
                    icon=":material/trending_up:",
                )
            # --- instant WhatsApp/Telegram alert (cooldown-guarded) ---
            if st.session_state.get("shock_monitor_enabled") and (
                st.session_state.get("alert_enable_telegram") or st.session_state.get("alert_enable_whatsapp")
            ):
                cooldown = int(st.session_state.get("shock_cooldown_mins", 30))
                action_key = f"SHOCK_{kind}"
                if should_send_alert(
                    st.session_state.alert_dispatch_log, "MARKET", action_key, cooldown,
                ):
                    headlines = []
                    try:
                        rows = st.session_state.get("ai_news_batch_rows") or []
                        headlines = [str(r.get("Top Catalyst", ""))[:120] for r in rows[:3] if r.get("Top Catalyst")]
                    except Exception:
                        headlines = []
                    alert_text = format_market_shock_alert(shock, headlines)
                    res_list = dispatch_alerts(
                        alert_text,
                        _current_alert_config(),
                        send_telegram=bool(st.session_state.get("alert_enable_telegram")),
                        send_whatsapp=bool(st.session_state.get("alert_enable_whatsapp")),
                    )
                    _record_alert_dispatch(
                        ticker="MARKET", action=action_key, kind=f"Market {kind}", results=res_list,
                    )
                    st.session_state.shock_last_alert_at = now_ist().isoformat()
                    sent = [r for r in res_list if r.get("ok")]
                    if sent:
                        st.toast(f"{kind} alert sent on {', '.join(r['channel'] for r in sent)}", icon=":material/notifications_active:")
        else:
            worst = min(snaps.items(), key=lambda kv: kv[1]["change_pct"]) if snaps else None
            if worst and worst[1]["change_pct"] <= -0.8:
                st.warning(
                    f"🟠 Market weak: {worst[0]} {worst[1]['change_pct']:+.2f}% aaj — crash threshold "
                    f"({float(st.session_state.get('shock_crash_pct', -1.2)):+.1f}%) ke paas hai, savdhaan raho.",
                    icon=":material/warning:",
                )

        # --- NewsNow auto-alert: nayi badi khabar aate hi WhatsApp/Telegram ---
        if st.session_state.get("newsnow_enabled", True) and (
            st.session_state.get("alert_enable_telegram") or st.session_state.get("alert_enable_whatsapp")
        ):
            try:
                from market_news import fetch_market_breaking_news

                latest_news = fetch_market_breaking_news()
            except Exception:
                latest_news = []
            if latest_news:
                seen_titles = st.session_state.get("newsnow_seen_titles") or []
                new_items = [
                    it for it in latest_news
                    if (it.get("Title") or "") not in seen_titles
                ]
                top_new = new_items[:2]
                for _item in top_new:
                    _sent = _item.get("sentiment", "Neutral")
                    if _sent == "Neutral":
                        continue
                    _cooldown = int(st.session_state.get("shock_cooldown_mins", 30))
                    _action_key = f"NEWS_{_item.get('topic', 'MARKET')}_{_sent.upper()}"
                    if not should_send_alert(
                        st.session_state.alert_dispatch_log, "MARKET", _action_key, _cooldown,
                    ):
                        continue
                    _classified = {
                        "topic": _item.get("topic", "Market News"),
                        "sentiment": _sent,
                        "impact": _item.get("impact", ""),
                        "action": _item.get("action", ""),
                        "published_at": _item.get("published_at"),
                    }
                    _text = format_news_alert(
                        _classified, _item.get("Title", ""), _item.get("Publisher", ""),
                        _item.get("published_at", _item.get("Published", "")),
                    )
                    _res = dispatch_alerts(
                        _text,
                        _current_alert_config(),
                        send_telegram=bool(st.session_state.get("alert_enable_telegram")),
                        send_whatsapp=bool(st.session_state.get("alert_enable_whatsapp")),
                    )
                    # Persist dedupe (seen_news.json) only after a successful send
                    if any(r.get("ok") for r in _res):
                        get_seen_news_store().mark_seen(
                            _item.get("Title", ""), _item.get("Link", ""),
                            _item.get("Publisher", ""), _item.get("published_at"),
                        )
                    _record_alert_dispatch(
                        ticker="MARKET", action=_action_key,
                        kind=f"NewsNow {_item.get('topic', '')}", results=_res,
                    )
                    _sent_ok = [r for r in _res if r.get("ok")]
                    if _sent_ok:
                        st.toast(
                            f"📰 NewsNow alert sent ({_item.get('topic', '')})",
                            icon=":material/notifications_active:",
                        )
                # remember titles so the same headline never re-alerts
                st.session_state.newsnow_seen_titles = list(
                    dict.fromkeys(
                        [it.get("Title", "") for it in latest_news] + list(seen_titles)
                    )
                )[:200]

    _shock_monitor_fragment()

    # ---------- Pre-market briefing (08:30-09:15 IST, once/day) ----------
    # 180s (was 60s): yfinance calls are the main source of page lag.
    @st.fragment(run_every="180s")
    def _premarket_briefing_fragment() -> None:
        import yfinance as yf  # local import: fragment runs independently

        now = now_ist()
        today_key = now.strftime("%Y-%m-%d")
        in_premarket = (
            now.weekday() < 5
            and (now.hour, now.minute) >= (8, 30)
            and (now.hour, now.minute) < (9, 15)
        )
        # Show an info line outside the window so students know it exists
        if not in_premarket:
            if st.session_state.get("premarket_briefing_enabled"):
                st.caption("🌅 Pre-market briefing · 08:30 IST · Telegram / WhatsApp — keep this page open")
            return
        if st.session_state.get("premarket_last_sent_date") == today_key:
            return  # already sent today
        # Indices snapshot for the briefing header
        snaps_pm: dict[str, dict[str, Any]] = {}
        for label, ticker in {"NIFTY 50": "^NSEI", "SENSEX": "^BSESN", "NIFTY BANK": "^NSEBANK"}.items():
            try:
                hist = yf.Ticker(ticker).history(period="5d", interval="5m", auto_adjust=False)
                if hist.empty or "Close" not in hist:
                    continue
                close = hist["Close"].dropna()
                if close.empty:
                    continue
                latest = float(close.iloc[-1])
                prev = float(close.iloc[-2]) if len(close) > 1 else latest
                chg = (latest - prev) / prev * 100 if prev else 0.0
                snaps_pm[label] = {"price": latest, "change_pct": chg}
            except Exception:
                continue
        try:
            from market_news import fetch_market_breaking_news

            breaking_pm = fetch_market_breaking_news()
        except Exception:
            breaking_pm = []
        movers_pm = (
            st.session_state.get("ai_momentum_rows", [])[:5]
            if isinstance(st.session_state.get("ai_momentum_rows"), list)
            else []
        )
        brief_text = format_premarket_briefing(snaps_pm, breaking_pm, top_movers=movers_pm)
        st.info(
            "🌅 **Pre-market briefing ready** — review headline sectors first, then charts and support levels. "
            "Sent to Telegram / WhatsApp if alerts are enabled. Live updates are in NewsNow below.",
            icon=":material/wb_sunny:",
        )
        if st.session_state.get("premarket_briefing_enabled") and (
            st.session_state.get("alert_enable_telegram") or st.session_state.get("alert_enable_whatsapp")
        ):
            res_list = dispatch_alerts(
                brief_text,
                _current_alert_config(),
                send_telegram=bool(st.session_state.get("alert_enable_telegram")),
                send_whatsapp=bool(st.session_state.get("alert_enable_whatsapp")),
            )
            _record_alert_dispatch(
                ticker="MARKET", action="PREMARKET_BRIEFING", kind="Pre-Market Briefing", results=res_list,
            )
            sent = [r for r in res_list if r.get("ok")]
            if sent:
                # Only mark sent on actual delivery -- otherwise a failed
                # Telegram/WhatsApp call would suppress the briefing all day.
                st.session_state.premarket_last_sent_date = today_key
            if sent:
                st.toast(
                    f"🌅 Pre-market briefing sent on {', '.join(r['channel'] for r in sent)}",
                    icon=":material/notifications_active:",
                )

    _premarket_briefing_fragment()

    # NOTE: the NewsNow breaking-news list now lives inside the "News" tab
    # below (it was a duplicate expander here). The shock fragment above
    # still auto-alerts on new headlines; the list itself renders in t_news.

    # Gemini/key/model settings now live in the bottom Settings section —
    # here we only resolve the key (state seeded by _ensure_desk_state)
    # and show a one-line status. `use_ai` respects the toggle saved in
    # session_state by the settings widget at the bottom.
    resolved_key = resolve_gemini_api_key(st.session_state.ai_desk_gemini_key)
    use_ai = bool(st.session_state.get("ai_desk_use_ai", bool(resolved_key)))
    if not resolved_key:
        st.caption("AI disabled — rule-based scan. Configure in Settings & Connections.")

    universe_options = list(dict.fromkeys(
        ([selected["symbol"]] if selected else [])
        + [item["symbol"] for item in (st.session_state.get("watchlists") or {}).get("" \
        " Discovery", []) if isinstance(item, dict) and item.get("symbol")]
        + [item["symbol"] for item in st.session_state.get("personal_watchlist", []) if item.get("symbol")]
        + [item["ticker"] for item in st.session_state.get("custom_holdings", []) if item.get("ticker")]
        + list(DEFAULT_SCAN_UNIVERSE)
    ))
    default_universe = universe_options[:6]

    with st.form("ai_trading_desk_form"):
        scan_tickers = st.multiselect(
            "Scanner & news watchlist (NSE/BSE)",
            universe_options,
            default=default_universe,
            key="ai_desk_universe",
        )
        r1_c1, r1_c2, r1_c3, r1_c4 = st.columns(4)
        interval = r1_c1.selectbox("Scanner candle", ["5m", "15m", "1d"], index=1, key="ai_desk_interval")
        min_vol_ratio = r1_c2.number_input("Min volume spike (x)", min_value=0.5, max_value=10.0, value=1.3, step=0.1, key="ai_desk_min_vol")
        min_move_pct = r1_c3.number_input("Min day move (%)", min_value=0.0, max_value=15.0, value=0.5, step=0.1, key="ai_desk_min_move")
        product = r1_c4.selectbox("Kite product", ["MIS", "CNC"], index=1, key="ai_desk_product")

        default_capital = _available_equity_cash(st.session_state.get("kite_margins"))
        if default_capital is None or default_capital < 1000:
            default_capital = 1000000.0

        r2_c1, r2_c2, r2_c3, r2_c4 = st.columns(4)
        capital = r2_c1.number_input("Trading capital (₹)", min_value=500.0, max_value=100000000.0, value=float(round(default_capital, 2)), step=5000.0, key="ai_desk_capital")
        max_risk_pct = r2_c2.number_input("Max risk/trade (%)", min_value=0.25, max_value=10.0, value=1.5, step=0.25, key="ai_desk_risk_pct")
        max_alloc_pct = r2_c3.number_input("Max stock alloc (%)", min_value=5.0, max_value=100.0, value=20.0, step=5.0, key="ai_desk_alloc_pct")
        timeframe = r2_c4.selectbox("Horizon", ["Intraday", "Swing (2-10 days)"], index=1, key="ai_desk_timeframe")

        r3_c1, r3_c2 = st.columns([3, 1.3], vertical_alignment="bottom")
        user_notes = r3_c1.text_input(
            "Trader focus / event filter (optional)",
            placeholder="e.g. RBI policy, Q2 results, high-volume breakout above VWAP",
            key="ai_desk_user_notes",
        )
        force_outside = r3_c2.toggle(
            "Force run outside 08:30–15:30",
            value=st.session_state.ai_force_outside_hours,
            key="ai_desk_force_toggle",
        )
        st.session_state.ai_force_outside_hours = force_outside

        run_submitted = st.form_submit_button(
            "Run 3-Agent Scan & Risk Manager",
            type="primary",
            icon=":material/smart_toy:",
            width="stretch",
        )

    # Optional in-tab auto-scan loop
    loop_c1, loop_c2, loop_c3 = st.columns([1.6, 1.2, 2], vertical_alignment="center")
    st.session_state.ai_autopilot_enabled = loop_c1.toggle(
        "Auto-scan loop while tab is open (08:30–15:30 IST)",
        value=st.session_state.ai_autopilot_enabled,
        key="ai_autopilot_toggle",
    )
    loop_secs = loop_c2.selectbox(
        "Auto-scan interval",
        [180, 300, 600],
        index=1,
        format_func=lambda s: f"Every {s // 60} min",
        key="ai_autopilot_interval",
    )
    if loop_c3.button(
        "Send Session Summary to Telegram & WhatsApp",
        icon=":material/summarize:",
        width="stretch",
        key="send_session_summary_btn",
    ):
        risk_summary_rows = [
            {
                "Action": b["strategist"]["action"],
                "Ticker": b["ticker"],
                "Qty": b["risk"]["recommended_qty"],
                "Stop-Loss": b["strategist"]["stop_loss"],
                "Target": b["strategist"]["target_price"],
                "Verdict": b["risk"]["verdict"],
            }
            for b in st.session_state.ai_candidate_bundles
        ]
        summary_text = format_session_summary(
            session_phase=session["phase"],
            news_scans=st.session_state.ai_news_batch_rows,
            momentum_scans=st.session_state.ai_momentum_rows,
            risk_candidates=risk_summary_rows,
            execution_log=st.session_state.ai_execution_log,
        )
        res_list = dispatch_alerts(
            summary_text,
            _current_alert_config(),
            send_telegram=st.session_state.alert_enable_telegram,
            send_whatsapp=st.session_state.alert_enable_whatsapp,
        )
        _record_alert_dispatch(ticker="SUMMARY", action="SUMMARY", kind="Summary", results=res_list)
        for res in res_list:
            if res.get("ok"):
                st.success(f"Summary sent via {res['channel']}.")
            else:
                st.error(res.get("error", "Summary delivery failed."))

    if run_submitted and scan_tickers:
        _execute_three_agent_cycle(
            tickers=scan_tickers,
            get_stock_full_fn=get_stock_full_fn,
            interval=interval,
            min_vol_ratio=float(min_vol_ratio),
            min_move_pct=float(min_move_pct),
            capital=float(capital),
            max_risk_pct=float(max_risk_pct),
            max_alloc_pct=float(max_alloc_pct),
            product=product,
            timeframe=timeframe,
            user_notes=user_notes,
            api_key=resolved_key,
            model=st.session_state.ai_desk_model,
            use_ai=use_ai,
            force_outside_hours=force_outside,
            show_live_status=True,
            persist_profile_fn=persist_profile_fn,
        )

    # --- Top signals at a glance (right after a scan) ---
    _top_bundles = st.session_state.get("ai_candidate_bundles") or []
    if _top_bundles:
        st.markdown("#### ⚡ Top Signals — abhi ke top picks")
        _sig_cols = st.columns(min(3, len(_top_bundles)))
        for _col, _b in zip(_sig_cols, _top_bundles[:3]):
            _plan = _b.get("strategist") or {}
            _risk = _b.get("risk") or {}
            _action = str(_plan.get("action", "—"))
            _col.metric(
                f"{_b.get('ticker', '')} · {_action}",
                f"₹{float(_b.get('live') or 0):,.2f}",
                f"Conv {_plan.get('conviction', '—')}% · Entry ₹{float(_plan.get('entry_price') or 0):,.2f} · "
                f"SL ₹{float(_plan.get('stop_loss') or 0):,.2f} · Tgt ₹{float(_plan.get('target_price') or 0):,.2f}",
            )
            _col.caption(
                f"Risk: {_risk.get('verdict', '—')} · Qty: {_risk.get('recommended_qty', '—')} sh"
            )
        st.caption("Details, order ticket aur Q&A neeche Risk tab me hain. Last scan: "
                   f"{st.session_state.get('ai_last_scan_ist') or '—'}")

    if st.session_state.ai_autopilot_enabled and scan_tickers:
        @st.fragment(run_every=f"{int(loop_secs)}s")
        def _auto_scan_fragment() -> None:
            cur = market_session_status()
            if cur["in_news_window"] or st.session_state.ai_force_outside_hours:
                _execute_three_agent_cycle(
                    tickers=scan_tickers,
                    get_stock_full_fn=get_stock_full_fn,
                    interval=interval,
                    min_vol_ratio=float(min_vol_ratio),
                    min_move_pct=float(min_move_pct),
                    capital=float(capital),
                    max_risk_pct=float(max_risk_pct),
                    max_alloc_pct=float(max_alloc_pct),
                    product=product,
                    timeframe=timeframe,
                    user_notes=user_notes,
                    api_key=resolved_key,
                    model=st.session_state.ai_desk_model,
                    use_ai=use_ai,
                    force_outside_hours=st.session_state.ai_force_outside_hours,
                    show_live_status=False,
                    persist_profile_fn=persist_profile_fn,
                )
                st.caption(f"Auto-scan updated at {now_ist().strftime('%H:%M:%S IST')}")
            else:
                st.caption("Auto-scan paused outside 08:30–15:30 IST window.")

        _auto_scan_fragment()

    # Sub-tabs for the 3 agents + logs
    t_risk, t_news, t_mom, t_logs, t_track = st.tabs(
        [
            "Risk & Execution Manager",
            "1. News & Sentiment (08:30–15:30)",
            "2. Momentum & Volume Scanner",
            "Alerts, Orders & Q&A",
            "Signal Tracker",
        ]
    )

    with t_risk:
        bundles = st.session_state.ai_candidate_bundles
        if not bundles:
            st.info("No scan results yet.")
        else:
            cand_labels = {
                f"{b['strategist']['action']} · {b['ticker']} (Conv {b['strategist']['conviction']}%, {b['risk']['verdict']})": idx
                for idx, b in enumerate(bundles)
            }
            chosen_cand = st.selectbox("Select candidate signal", list(cand_labels), key="ai_candidate_select")
            bundle = bundles[cand_labels[chosen_cand]]
            if st.session_state.get("ai_desk_result", {}).get("ticker") != bundle["ticker"]:
                st.session_state.ai_desk_result = bundle
                _prefill_ticket_state(bundle["strategist"], bundle["live"])

            news_res = bundle["news"]
            tech_res = bundle["technical"]
            risk_res = bundle["risk"]
            plan_res = bundle["strategist"]
            mom_info = bundle.get("momentum") or {}

            # --- Manual Execution Card (BUY: copy-ready Zerodha text) ---
            if str(plan_res.get("action", "")).upper() == "BUY":
                _entry = float(plan_res.get("entry_price") or bundle.get("live") or 0)
                _sl = float(plan_res.get("stop_loss") or 0)
                _per_risk = max(0.01, _entry - _sl) if _sl else 1.0
                _t1 = _entry + _per_risk * 1.5 if _sl and _entry > _sl else float(plan_res.get("target_price") or 0)
                _t2 = float(plan_res.get("target_price") or 0)
                _rr2 = ((_t2 - _entry) / _per_risk) if _t2 else 0.0
                _card = (
                    f"BUY {bundle['ticker']} | CNC Swing\n"
                    f"Entry Zone: ₹{_entry:,.2f} | Qty: {risk_res.get('recommended_qty', '—')}\n"
                    f"Stop-Loss: ₹{_sl:,.2f}\n"
                    f"Target 1 (Intraday): ₹{_t1:,.2f} | Target 2 (Swing): ₹{_t2:,.2f}\n"
                    f"Risk:Reward: 1:{_rr2:.2f}"
                )
                st.markdown("##### 📋 Manual Trade Card (copy into Zerodha)")
                st.code(_card, language="text")
                st.caption("Zerodha API is not connected — copy this card and place the order manually in the Kite app.")

            signal_col, ticket_col = st.columns([1.35, 1.0], gap="medium")
            with signal_col:
                with st.container(border=True):
                    st.markdown(f"### {bundle['name']} (`{bundle['ticker']}`)")
                    st.caption(
                        f"Live ₹{bundle['live']:,.2f} ({bundle['pct']:+.2f}%) · "
                        f"Vol {mom_info.get('volume_ratio', tech_res.get('vol_ratio', 1.0)):.2f}x · "
                        f"{mom_info.get('breakout_signal', tech_res.get('rule_signal', ''))}"
                    )
                    m1, m2, m3, m4 = st.columns(4)
                    m1.metric("Signal", plan_res["action"], f"{plan_res['conviction']}% conf.", border=True, height="stretch")
                    m2.metric("News", news_res["sentiment_label"], f"{news_res['sentiment_score']:+d}", border=True, height="stretch")
                    m3.metric("Momentum", f"{mom_info.get('momentum_score', tech_res['setup_score'])}/100", tech_res["bias"], border=True, height="stretch")
                    m4.metric("Risk", risk_res["verdict"], f"R:R {risk_res['reward_to_risk']:.2f}:1", border=True, height="stretch")

                    st.write(plan_res["executive_summary"])
                    l1, l2, l3, l4 = st.columns(4)
                    l1.metric("Entry", f"₹{plan_res['entry_price']:,.2f}")
                    l2.metric("Stop-loss", f"₹{plan_res['stop_loss']:,.2f}")
                    l3.metric("Target", f"₹{plan_res['target_price']:,.2f}")
                    l4.metric("Sized qty", f"{risk_res['recommended_qty']} sh")

                    if risk_res.get("warnings"):
                        for w in risk_res["warnings"]:
                            st.warning(w, icon=":material/shield:")
                    else:
                        st.success("All risk guardrails passed.", icon=":material/verified_user:")

                    if st.button(
                        "Send this Signal Alert to Telegram & WhatsApp",
                        icon=":material/notifications:",
                        width="stretch",
                        key=f"send_signal_alert_{bundle['ticker']}",
                    ):
                        msg = format_trade_alert(bundle, execution_status="Manual Desk Alert")
                        res_list = dispatch_alerts(
                            msg,
                            _current_alert_config(),
                            send_telegram=st.session_state.alert_enable_telegram,
                            send_whatsapp=st.session_state.alert_enable_whatsapp,
                        )
                        _record_alert_dispatch(
                            ticker=bundle["ticker"],
                            action=plan_res["action"],
                            kind="Manual Signal",
                            results=res_list,
                        )
                        for res in res_list:
                            if res.get("ok"):
                                st.success(f"Alert sent via {res['channel']}.")
                            else:
                                st.error(res.get("error", "Alert failed."))

            with ticket_col:
                with st.container(border=True):
                    st.markdown("### Direct order execution")
                    if "desk_ticket_exchange" not in st.session_state:
                        _prefill_ticket_state(plan_res, bundle["live"])

                    tc1, tc2 = st.columns(2)
                    exch = tc1.selectbox("Exchange", ["NSE", "BSE"], key="desk_ticket_exchange")
                    sym = tc2.text_input("Symbol", key="desk_ticket_symbol").strip().upper()
                    tc3, tc4 = st.columns(2)
                    side = tc3.segmented_control("Side", ["BUY", "SELL"], key="desk_ticket_side") or "BUY"
                    prod = tc4.segmented_control("Product", ["MIS", "CNC"], key="desk_ticket_product") or "MIS"
                    tc5, tc6 = st.columns(2)
                    otype = tc5.selectbox("Order type", ["MARKET", "LIMIT", "SL"], key="desk_ticket_order_type")
                    qty = tc6.number_input("Quantity", min_value=1, max_value=100000, step=1, key="desk_ticket_qty")
                    tc7, tc8 = st.columns(2)
                    limit_price = tc7.number_input("Price (₹)", min_value=0.05, step=0.05, disabled=(otype == "MARKET"), key="desk_ticket_price")
                    trigger_price = tc8.number_input("Trigger (₹)", min_value=0.05, step=0.05, disabled=(otype != "SL"), key="desk_ticket_trigger")

                    est_price = float(bundle["live"]) if otype == "MARKET" else float(limit_price)
                    st.caption(f"Est. value: ₹{int(qty) * est_price:,.2f} · {exch}:{sym} · {prod}")

                    live_clicked = st.button(
                        f"Place LIVE Kite {side} order",
                        type="primary",
                        icon=":material/bolt:",
                        disabled=(kite_client is None or not sym or not plan_res.get("tradable", True)),
                        width="stretch",
                        key="desk_place_live_order_btn",
                    )
                    paper_clicked = st.button(
                        f"Execute Paper {side} order",
                        icon=":material/description:",
                        disabled=(not sym or not plan_res.get("tradable", True)),
                        width="stretch",
                        key="desk_place_paper_order_btn",
                    )

                    if live_clicked and kite_client:
                        try:
                            order_resp = kite_client.place_order(
                                exchange=exch,
                                tradingsymbol=sym,
                                transaction_type=side,
                                quantity=int(qty),
                                product=prod,
                                order_type=otype,
                                price=float(limit_price) if otype in ("LIMIT", "SL") else None,
                                trigger_price=float(trigger_price) if otype == "SL" else None,
                                tag="UNISYNC",
                            )
                            order_id = order_resp.get("order_id", "submitted")
                            st.session_state.ai_execution_log.insert(0, {
                                "Time": now_ist().strftime("%Y-%m-%d %H:%M:%S"),
                                "Mode": "LIVE (Kite)",
                                "Side": side,
                                "Symbol": f"{exch}:{sym}",
                                "Qty": int(qty),
                                "Product": prod,
                                "Order Type": otype,
                                "Price": est_price,
                                "Status": f"Order ID {order_id}",
                            })
                            try:
                                persist_profile_fn()
                            except (sqlite3.Error, OSError):
                                pass
                            if st.session_state.alert_enable_telegram or st.session_state.alert_enable_whatsapp:
                                exec_msg = format_trade_alert(bundle, execution_status=f"LIVE KITE ORDER ID: {order_id}")
                                res_list = dispatch_alerts(
                                    exec_msg,
                                    _current_alert_config(),
                                    send_telegram=st.session_state.alert_enable_telegram,
                                    send_whatsapp=st.session_state.alert_enable_whatsapp,
                                )
                                _record_alert_dispatch(ticker=bundle["ticker"], action=side, kind="Live Order", results=res_list)
                            st.session_state.ai_last_order_banner = (
                                "success",
                                f"Live Kite {side} order placed: {int(qty)} {exch}:{sym} (Order ID: {order_id}).",
                            )
                            st.rerun()
                        except (ValueError, KiteAPIError) as exc:
                            st.error(f"Kite order rejected: {exc}")

                    if paper_clicked:
                        yahoo_ticker = f"{sym}.{'BO' if exch == 'BSE' else 'NS'}"
                        side_title = "Buy" if side == "BUY" else "Sell"
                        updated, realized, err = apply_paper_trade_fn(
                            st.session_state.custom_holdings,
                            yahoo_ticker,
                            bundle["name"],
                            int(qty),
                            est_price,
                            side_title,
                        )
                        if err:
                            st.error(err)
                        else:
                            st.session_state.custom_holdings = updated
                            st.session_state.realized_pnl += realized
                            st.session_state.trade_history.insert(0, {
                                "Time": now_ist().strftime("%Y-%m-%d %H:%M"),
                                "Side": side_title,
                                "Ticker": yahoo_ticker,
                                "Quantity": int(qty),
                                "Price": est_price,
                                "Realized P&L": realized,
                            })
                            st.session_state.ai_execution_log.insert(0, {
                                "Time": now_ist().strftime("%Y-%m-%d %H:%M:%S"),
                                "Mode": "PAPER",
                                "Side": side,
                                "Symbol": f"{exch}:{sym}",
                                "Qty": int(qty),
                                "Product": prod,
                                "Order Type": otype,
                                "Price": est_price,
                                "Status": "Filled (Paper)",
                            })
                            try:
                                persist_profile_fn()
                            except (sqlite3.Error, OSError):
                                pass
                            st.session_state.ai_last_order_banner = (
                                "success",
                                f"Paper {side} recorded: {int(qty)} {yahoo_ticker} @ ₹{est_price:,.2f}.",
                            )
                            st.rerun()

                    banner = st.session_state.get("ai_last_order_banner")
                    if banner and banner[0] == "success":
                        st.success(banner[1], icon=":material/check_circle:")

    with t_news:
        # --- NewsNow breaking headlines (moved here from the old expander) ---
        st.markdown("#### 📰 NewsNow — market-moving khabrein (live)")
        st.caption(
            "Fed, crude, war, trade deal, RBI, Japan/global jaisi badi khabrein aate hi "
            "will appear here and (if alerts are ON) will also go to WhatsApp/Telegram "
            "with impact and action hints."
        )
        st.session_state.newsnow_enabled = st.toggle(
            "Enable NewsNow alerts",
            value=bool(st.session_state.get("newsnow_enabled", True)),
            key="newsnow_toggle",
            help="New headlines are checked every 5 minutes; alerts fire only for market-moving topics.",
        )
        _newsnow_col1, _newsnow_col2 = st.columns([3, 1], vertical_alignment="bottom")
        # LAZY: don't hit the RSS feed on every page render. Show the last
        # fetched headlines from session state; fetch only on Refresh click
        # (or first open, when session state is empty).
        _breaking = st.session_state.get("newsnow_latest") or []
        if _newsnow_col2.button("🔄 Refresh news", key="newsnow_refresh_btn", width="stretch"):
            try:
                from market_news import fetch_market_breaking_news as _fmbn
                _fmbn.clear()
            except Exception:
                pass
            st.session_state.pop("newsnow_latest", None)
            st.rerun()
        if not _breaking:
            try:
                from market_news import fetch_market_breaking_news
                _breaking = fetch_market_breaking_news()
            except Exception as _exc:
                _breaking = []
                _newsnow_col1.caption(f"News feed unavailable ({type(_exc).__name__}).")
        st.session_state.newsnow_latest = _breaking
        if _breaking:
            for _item in _breaking[:6]:
                _sent = _item.get("sentiment", "Neutral")
                _emoji = {"Negative": "🔴", "Positive": "🟢"}.get(_sent, "🟡")
                st.markdown(
                    f"{_emoji} **{html.escape(str(_item.get('topic', 'News')))} ({html.escape(str(_sent))})** — "
                    f"{html.escape(str(_item.get('Title', '')))}  \n"
                    f"<span style='color:#64748b'>{html.escape(str(_item.get('Publisher', '')))} · "
                    f"Published: {html.escape(str(_item.get('published_label') or _item.get('Published', '')))}"
                    + (f" ({html.escape(str(_item.get('age_label', '')))})" if _item.get('age_label') else "")
                    + "</span>",
                    unsafe_allow_html=True,
                )
                st.caption(f"Impact: {_item.get('impact', '')} · Action: {_item.get('action', '')}")
        else:
            st.info("No market-moving headline found right now. Refreshes every 5 minutes during market hours.")
        st.divider()

        if st.session_state.ai_news_batch_rows:
            st.dataframe(
                pd.DataFrame(st.session_state.ai_news_batch_rows),
                width="stretch",
                hide_index=True,
                alt="News and sentiment batch leaderboard",
            )
            active_bundle = st.session_state.get("ai_desk_result")
            if active_bundle and active_bundle.get("news", {}).get("headline_breakdown"):
                st.markdown(f"#### Headline breakdown — {active_bundle['ticker']}")
                st.dataframe(
                    pd.DataFrame(active_bundle["news"]["headline_breakdown"]),
                    width="stretch",
                    hide_index=True,
                    alt="Per-headline AI sentiment analysis",
                )
        else:
            st.info("No news & sentiment scan results yet.")

    with t_mom:
        if st.session_state.ai_momentum_note:
            st.info(st.session_state.ai_momentum_note, icon=":material/insights:")
        if st.session_state.ai_momentum_rows:
            st.dataframe(
                pd.DataFrame(st.session_state.ai_momentum_rows),
                width="stretch",
                hide_index=True,
                alt="Live intraday momentum and volume scanner results",
            )
        else:
            st.info("No momentum & volume scanner results yet.")

    with t_logs:
        if st.session_state.alert_dispatch_log:
            st.markdown("#### Telegram & WhatsApp alert log")
            clean_alerts = [
                {k: v for k, v in row.items() if k != "timestamp_iso"}
                for row in st.session_state.alert_dispatch_log
            ]
            st.dataframe(
                pd.DataFrame(clean_alerts),
                width="stretch",
                hide_index=True,
                alt="Telegram and WhatsApp dispatch history",
            )
        if st.session_state.ai_execution_log:
            st.markdown("#### Order execution log")
            st.dataframe(
                pd.DataFrame(st.session_state.ai_execution_log),
                width="stretch",
                hide_index=True,
                alt="Kite and Paper order log",
            )

        active_bundle = st.session_state.get("ai_desk_result")
        if active_bundle:
            st.divider()
            st.markdown("#### Ask the trading desk")
            with st.form("ai_desk_followup_form", clear_on_submit=True):
                q_col, b_col = st.columns([4, 1], vertical_alignment="bottom")
                followup_q = q_col.text_input(
                    "Ask a follow-up question",
                    placeholder="e.g. Why was this stop-loss chosen, or is volume strong enough?",
                    label_visibility="collapsed",
                    key="ai_desk_followup_q",
                )
                ask_clicked = b_col.form_submit_button("Ask AI", icon=":material/send:", width="stretch")
            if ask_clicked and followup_q.strip():
                try:
                    answer = ask_trading_desk(
                        followup_q,
                        active_bundle,
                        api_key=resolved_key,
                        model=st.session_state.ai_desk_model,
                    )
                except Exception as exc:
                    answer = f"Could not generate follow-up answer ({type(exc).__name__})."
                st.session_state.ai_desk_qa.append({"q": followup_q.strip(), "a": answer})
            for qa in reversed(st.session_state.ai_desk_qa):
                with st.chat_message("user"):
                    st.write(qa["q"])
                with st.chat_message("assistant", avatar=":material/smart_toy:"):
                    st.write(qa["a"])

    with t_track:
        # --- Shadow Signal Tracker: accuracy test only, no orders placed ---
        st.markdown("#### Signal Tracker")
        st.caption(
            "Every BUY/SELL recommendation is recorded automatically. "
            "'Check outcomes' tallies it against actual market bars. "
            "No orders are placed from here."
        )
        _shadow = st.session_state.get("shadow_signals", []) or []
        try:
            from signal_tracker import evaluate_records as _eval_records, summarize as _summarize
        except Exception:
            _eval_records = _summarize = None

        _summary = _summarize(_shadow) if _summarize else {
            "recorded": len(_shadow), "open": 0, "closed": 0,
            "target_hits": 0, "sl_hits": 0, "time_exits": 0,
            "win_rate_pct": None, "net_pnl": 0.0, "net_r": 0.0,
        }
        _m1, _m2, _m3, _m4, _m5, _m6 = st.columns(6)
        _m1.metric("Recorded", str(_summary.get("recorded", 0)))
        _m2.metric("Open", str(_summary.get("open", 0)))
        _m3.metric("Closed", str(_summary.get("closed", 0)))
        _m4.metric("Win rate", "—" if _summary.get("win_rate_pct") is None else f"{_summary['win_rate_pct']:.1f}%")
        _m5.metric("Net P&L (gross)", f"₹{_summary.get('net_pnl', 0):,.2f}")
        _m6.metric("Net R", f"{_summary.get('net_r', 0):+.2f}R")
        st.caption(
            f"Target hits {_summary.get('target_hits', 0)} · SL hits {_summary.get('sl_hits', 0)} · "
            f"Time exits {_summary.get('time_exits', 0)}"
        )

        _chk_col, _dl_col = st.columns([1.4, 1])
        if _chk_col.button(
            "Check outcomes against market data",
            icon=":material/fact_check:",
            type="primary",
            disabled=not _shadow or _eval_records is None,
            key="shadow_check_btn",
        ):
            _open_tickers = sorted({r.get("ticker") for r in _shadow if r.get("status") == "OPEN" and r.get("ticker")})
            _bars = {}
            with st.spinner("Fetching daily bars…"):
                for _tk in _open_tickers:
                    _bars[_tk] = _fetch_daily_bars(_tk)
            _updated = _eval_records(
                _shadow, _bars,
                checked_at=now_ist().strftime("%Y-%m-%d %H:%M:%S"),
            )
            if _updated != _shadow:
                st.session_state["shadow_signals"] = _updated
                try:
                    persist_profile_fn()
                except Exception as exc:
                    st.warning(f"Outcomes updated in this session, but could not be saved ({type(exc).__name__}).")
            st.rerun(scope="app")

        _rows_track = []
        for _r in reversed(_shadow):
            _rows_track.append({
                "Date": str(_r.get("recorded_date") or ""),
                "Ticker": _r.get("ticker") or "",
                "Action": _r.get("action") or "",
                "Entry ₹": _r.get("entry"),
                "SL ₹": _r.get("stop_loss"),
                "Target ₹": _r.get("target"),
                "Qty": _r.get("qty"),
                "Conviction": _r.get("conviction"),
                "Status": _r.get("status") or "OPEN",
                "Exit ₹": _r.get("exit_price"),
                "Exit Date": _r.get("exit_date") or "",
                "Bars": _r.get("bars_held"),
                "P&L ₹/share": _r.get("pnl_per_share"),
                "Net P&L ₹": _r.get("net_pnl"),
                "R": _r.get("r_multiple"),
                "Mark ₹": _r.get("mark_price"),
                "MFE %": _r.get("mfe_pct"),
                "MAE %": _r.get("mae_pct"),
            })
        _track_df = pd.DataFrame(_rows_track)
        with _dl_col:
            st.download_button(
                "↓ CSV",
                data=_track_df.to_csv(index=False).encode("utf-8"),
                file_name="signal_tracker.csv",
                mime="text/csv",
                key="shadow_csv_btn",
                disabled=_track_df.empty,
                width="stretch",
            )
        if _track_df.empty:
            st.info("No recommendations recorded yet. Run a scan — BUY/SELL signals will appear here automatically.")
        else:
            st.dataframe(
                _track_df.style.format({
                    "Entry ₹": "₹{:,.2f}", "SL ₹": "₹{:,.2f}", "Target ₹": "₹{:,.2f}",
                    "Exit ₹": "₹{:,.2f}", "Mark ₹": "₹{:,.2f}",
                    "P&L ₹/share": "{:+,.2f}", "Net P&L ₹": "{:+,.2f}",
                    "R": "{:+.2f}", "MFE %": "{:+.1f}%", "MAE %": "{:+.1f}%",
                }, na_rep="—"),
                width="stretch", hide_index=True,
                alt="Shadow signal tracker: recommendations recorded and tallied against actual market outcomes",
            )
            st.caption("Gross P&L before brokerage and taxes. SL is assumed first if one bar touches both SL and target.")

    # NOTE: Settings (Gemini/Kite/Alerts) now live on their own sidebar
    # page — see render_settings_page() below. Nothing renders here.


def render_settings_page() -> None:
    """Sidebar 'Settings' page: Gemini model/key, Zerodha Kite and
    Telegram/WhatsApp alert configuration.

    These are set-and-forget settings, so they live on their own page
    (left sidebar) instead of pushing the daily scan/result flow down.
    State is seeded by _ensure_desk_state() and shared with the desk via
    session_state widget keys, so edits here apply immediately everywhere.
    """
    _ensure_desk_state()
    st.subheader("⚙️ Settings & Connections")
    st.caption(
        "Zerodha Kite, Telegram/WhatsApp alerts and the Gemini model — these are one-time settings. "
        "Roz ke scan/results AI Trading Desk page par seedhe upar milenge."
    )

    with st.expander(
        f"🤖 Gemini AI — {'active' if resolve_gemini_api_key(st.session_state.ai_desk_gemini_key) else 'key not set'} · "
        f"{st.session_state.ai_desk_model}",
        expanded=True,
    ):
        _set_key_col, _set_model_col, _set_ai_col = st.columns(
            [2, 1.3, 1.4], vertical_alignment="bottom"
        )
        if resolve_gemini_api_key(st.session_state.ai_desk_gemini_key):
            _set_key_col.success("Gemini AI active for all 3 agents.", icon=":material/psychology:")
        else:
            st.session_state.ai_desk_gemini_key = _set_key_col.text_input(
                "Gemini API Key (optional override if not in secrets)",
                value=st.session_state.ai_desk_gemini_key,
                type="password",
                key="ai_desk_gemini_key_input",
            ).strip()
        _model_choices = list(dict.fromkeys([st.session_state.ai_desk_model, *GEMINI_MODEL_OPTIONS]))
        st.session_state.ai_desk_model = _set_model_col.selectbox(
            "Gemini model",
            _model_choices,
            index=_model_choices.index(st.session_state.ai_desk_model),
            key="ai_desk_model_select",
        )
        # NOTE: do NOT assign st.session_state.ai_desk_use_ai = widget(...):
        # the widget already stores its value under this key, and assigning
        # to the same key right after instantiation raises StreamlitAPIException
        # ("cannot be modified after widget instantiated"). Just call it.
        _set_ai_col.toggle(
            "Enable Gemini AI",
            value=bool(st.session_state.get("ai_desk_use_ai", bool(resolve_gemini_api_key(st.session_state.ai_desk_gemini_key)))),
            key="ai_desk_use_ai",
        )

    _render_kite_panel()


def render_news_alerts_section() -> None:
    """Market-alerts view shown at the top of the sidebar 'News' page:
    live Shock status, NewsNow breaking headlines, and the log of alerts
    already sent this session.

    READ-ONLY on purpose: sending still happens in the AI Desk fragments
    and the Cloudflare Worker, so showing it here can never double-send.
    State is seeded by _ensure_desk_state() (called by render_ai_trading_desk
    and here) so this works even if the user lands straight on News.
    """
    _ensure_desk_state()

    # --- 1) Market shock status (same check the desk fragment runs) ---
    try:
        import yfinance as yf

        _snaps: dict[str, dict[str, Any]] = {}
        for _label, _ticker in {
            "NIFTY 50": "^NSEI", "SENSEX": "^BSESN", "NIFTY BANK": "^NSEBANK",
        }.items():
            try:
                _hist = yf.Ticker(_ticker).history(period="5d", interval="5m", auto_adjust=False)
                if _hist.empty or "Close" not in _hist:
                    continue
                _close = _hist["Close"].dropna()
                if _close.empty:
                    continue
                _latest = float(_close.iloc[-1])
                _prev = float(_close.iloc[-2]) if len(_close) > 1 else _latest
                _snaps[_label] = {
                    "price": _latest,
                    "change_pct": (_latest - _prev) / _prev * 100 if _prev else 0.0,
                }
            except Exception:
                continue
        _shock = check_market_shock(
            _snaps,
            crash_pct=float(st.session_state.get("shock_crash_pct", -1.2)),
            spike_pct=float(st.session_state.get("shock_spike_pct", 1.2)),
        ) if _snaps else None
    except Exception:
        _snaps, _shock = {}, None

    if _shock:
        if _shock["kind"] == "CRASH":
            st.error(
                f"🔴 MARKET CRASH: {_shock['index']} {_shock['change_pct']:+.2f}% aaj — "
                "pause fresh buys, check holdings support/stop-loss.",
                icon=":material/warning:",
            )
        else:
            st.success(
                f"🟢 MARKET SURGE: {_shock['index']} {_shock['change_pct']:+.2f}% aaj — "
                "momentum strong hai, sirf confirmed breakouts me entry socho.",
                icon=":material/trending_up:",
            )
    elif _snaps:
        _worst = min(_snaps.items(), key=lambda kv: kv[1]["change_pct"])
        if _worst[1]["change_pct"] <= -0.8:
            st.warning(
                f"🟠 Market weak: {_worst[0]} {_worst[1]['change_pct']:+.2f}% aaj — crash threshold "
                f"({float(st.session_state.get('shock_crash_pct', -1.2)):+.1f}%) ke paas hai, savdhaan raho.",
                icon=":material/warning:",
            )
        else:
            st.caption("🟢 Market normal — no crash/surge threshold crossed.")
    else:
        st.caption("Market data unavailable right now — it will refresh shortly (3 indices are fetched from Yahoo on every run).")


    # --- 2) NewsNow breaking headlines ---
    st.markdown("#### 📰 NewsNow — market-moving khabrein (live)")
    st.caption(
        "Major headlines on Fed, crude, war, trade deals, RBI and Japan/global cues. "
        "The same fragments on the AI Trading Desk page also send alerts to Telegram/WhatsApp "
        "(or via the Cloudflare Worker when the laptop is off) — only the live list is shown here."
    )
    st.session_state.newsnow_enabled = st.toggle(
        "Enable NewsNow alerts",
        value=bool(st.session_state.get("newsnow_enabled", True)),
        key="newsnow_toggle",
        help="New headlines are checked every 5 minutes; alerts fire only for market-moving topics.",
    )
    _ncol1, _ncol2 = st.columns([3, 1], vertical_alignment="bottom")
    if _ncol2.button("🔄 Refresh news", key="newsnow_refresh_btn", width="stretch"):
        try:
            from market_news import fetch_market_breaking_news as _fmbn
            _fmbn.clear()
        except Exception:
            pass
        st.rerun()
    try:
        from market_news import fetch_market_breaking_news
        _breaking = fetch_market_breaking_news()
    except Exception as _exc:
        _breaking = []
        _ncol1.caption(f"News feed unavailable ({type(_exc).__name__}).")
    st.session_state.newsnow_latest = _breaking
    if _breaking:
        for _item in _breaking[:6]:
            _sent = _item.get("sentiment", "Neutral")
            _emoji = {"Negative": "🔴", "Positive": "🟢"}.get(_sent, "🟡")
            st.markdown(
                f"{_emoji} **{html.escape(str(_item.get('topic', 'News')))} ({html.escape(str(_sent))})** — "
                f"{html.escape(str(_item.get('Title', '')))}  \n"
                f"<span style='color:#64748b'>{html.escape(str(_item.get('Publisher', '')))} · "
                f"Published: {html.escape(str(_item.get('published_label') or _item.get('Published', '')))}"
                + (f" ({html.escape(str(_item.get('age_label', '')))})" if _item.get('age_label') else "") + "</span>",
                unsafe_allow_html=True,
            )
            st.caption(f"Impact: {_item.get('impact', '')} · Action: {_item.get('action', '')}")
    else:
        st.info("No market-moving headline found right now. Refreshes every 5 minutes during market hours.")

    # --- 3) Alerts already sent this session ---
    st.markdown("#### 📋 Alerts sent (this session)")
    if st.session_state.get("alert_dispatch_log"):
        _clean = [
            {k: v for k, v in row.items() if k != "timestamp_iso"}
            for row in st.session_state.alert_dispatch_log
        ]
        st.dataframe(
            pd.DataFrame(_clean),
            width="stretch",
            hide_index=True,
            alt="Telegram and WhatsApp dispatch history",
        )
        st.caption(
            "This log covers only this browser session. For the confirmed list of alerts sent to Telegram/WhatsApp, "
            "check the phone itself — alerts sent via Cloudflare do not appear here."
        )
    else:
        st.info(
            "No alerts have been sent in this session yet. "
            "Alerts are generated only when a trigger fires (crash/surge, major news, or a BUY/SELL signal) "
            "— this log fills up at that time."
        )

    _render_alerts_panel()
