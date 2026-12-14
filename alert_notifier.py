"""IST market-window scheduler plus Telegram and WhatsApp alert/summary delivery."""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import tomllib
from datetime import datetime, time, timedelta, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any, Iterable
from zoneinfo import ZoneInfo

import requests

IST = ZoneInfo("Asia/Kolkata")
NEWS_WINDOW_START = time(8, 30)
MARKET_OPEN_TIME = time(9, 15)
MARKET_CLOSE_TIME = time(15, 30)


def now_ist() -> datetime:
    """Return the current timezone-aware datetime in IST."""
    return datetime.now(IST)


def market_session_status(current: datetime | None = None) -> dict[str, Any]:
    """Evaluate whether IST time is inside the 08:30-15:30 news and 09:15-15:30 live windows."""
    dt = current.astimezone(IST) if current else now_ist()
    is_weekday = dt.weekday() < 5
    current_t = dt.time()
    in_news_window = is_weekday and NEWS_WINDOW_START <= current_t <= MARKET_CLOSE_TIME
    in_live_market = is_weekday and MARKET_OPEN_TIME <= current_t <= MARKET_CLOSE_TIME

    if not is_weekday:
        phase = "Weekend (Market Closed)"
    elif current_t < NEWS_WINDOW_START:
        phase = "Pre-Session (Opens 08:30 IST)"
    elif current_t < MARKET_OPEN_TIME:
        phase = "Morning News & Prep (08:30–09:15 IST)"
    elif current_t <= MARKET_CLOSE_TIME:
        phase = "Live Market Hours (09:15–15:30 IST)"
    else:
        phase = "Post-Market Closed (After 15:30 IST)"

    return {
        "timestamp_ist": dt.strftime("%Y-%m-%d %H:%M:%S IST"),
        "is_weekday": is_weekday,
        "in_news_window": in_news_window,
        "in_live_market": in_live_market,
        "phase": phase,
    }


def _read_alerts_toml() -> dict[str, Any]:
    path = _alerts_secrets_path()
    if not path.is_file():
        return {}
    try:
        with path.open("rb") as handle:
            return tomllib.load(handle).get("alerts", {}) or {}
    except (OSError, tomllib.TOMLDecodeError):
        return {}


def _alerts_secrets_path() -> Path:
    return Path(__file__).resolve().parent / ".streamlit" / "secrets.toml"


def _toml_escape(value: str) -> str:
    return (
        str(value or "")
        .replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\n", "\\n")
        .replace("\r", "\\r")
    )


def save_alert_config_to_toml(updates: dict[str, Any]) -> tuple[bool, str]:
    """Persist [alerts] keys into stockapp/.streamlit/secrets.toml (upsert).

    Only non-empty values are written. Other sections/keys in the file
    are preserved. Returns (ok, message). The file is gitignored.
    """
    path = _alerts_secrets_path()
    clean = {k: str(v).strip() for k, v in (updates or {}).items() if str(v or "").strip()}
    if not clean:
        return False, "No value to save (all fields are empty)."
    try:
        text = path.read_text(encoding="utf-8") if path.is_file() else ""
    except OSError:
        text = ""
    lines = text.splitlines()
    # locate [alerts] section bounds
    header_idx = None
    end_idx = len(lines)
    for i, ln in enumerate(lines):
        s = ln.strip()
        if s == "[alerts]":
            header_idx = i
        elif header_idx is not None and s.startswith("[") and s.endswith("]"):
            end_idx = i
            break
    new_lines = [f'{k} = "{_toml_escape(v)}"' for k, v in clean.items()]
    if header_idx is None:
        if text and not text.endswith("\n"):
            text += "\n"
        text += "\n[alerts]\n" + "\n".join(new_lines) + "\n"
    else:
        section = lines[header_idx + 1:end_idx]
        existing_keys = {}
        for j, ln in enumerate(section):
            m = re.match(r"\s*([A-Za-z0-9_]+)\s*=", ln)
            if m:
                existing_keys[m.group(1)] = j
        for k, v in clean.items():
            new_line = f'{k} = "{_toml_escape(v)}"'
            if k in existing_keys:
                section[existing_keys[k]] = new_line
            else:
                section.append(new_line)
        lines = lines[:header_idx + 1] + section + lines[end_idx:]
        text = "\n".join(lines) + ("\n" if text.endswith("\n") or lines else "")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".toml.tmp")
        tmp.write_text(text, encoding="utf-8")
        tmp.replace(path)
        try:
            os.chmod(path, 0o600)
        except OSError:
            pass
        return True, f"Saved to {path}"
    except OSError as exc:
        return False, f"Save failed ({type(exc).__name__})."


def load_alert_config_defaults() -> dict[str, str]:
    """Load optional Telegram/WhatsApp defaults from env, st.secrets, or secrets.toml."""
    section: dict[str, Any] = {}
    try:
        import streamlit as st

        st_section = st.secrets.get("alerts", {})
        if isinstance(st_section, dict):
            section = dict(st_section)
    except Exception:
        pass
    if not section:
        section = _read_alerts_toml()

    def _pick(key: str, env_name: str) -> str:
        return (
            os.environ.get(env_name, "").strip()
            or str(section.get(key, "") or "").strip()
        )

    return {
        "telegram_bot_token": _pick("telegram_bot_token", "TELEGRAM_BOT_TOKEN"),
        "telegram_chat_id": _pick("telegram_chat_id", "TELEGRAM_CHAT_ID"),
        "whatsapp_provider": _pick("whatsapp_provider", "WHATSAPP_PROVIDER") or "Twilio",
        "twilio_account_sid": _pick("twilio_account_sid", "TWILIO_ACCOUNT_SID"),
        "twilio_auth_token": _pick("twilio_auth_token", "TWILIO_AUTH_TOKEN"),
        "twilio_whatsapp_from": _pick("twilio_whatsapp_from", "TWILIO_WHATSAPP_FROM") or "whatsapp:+14155238886",
        "whatsapp_to": _pick("whatsapp_to", "WHATSAPP_TO"),
        "meta_access_token": _pick("meta_access_token", "WHATSAPP_ACCESS_TOKEN"),
        "meta_phone_number_id": _pick("meta_phone_number_id", "WHATSAPP_PHONE_NUMBER_ID"),
    }


def _normalize_twilio_whatsapp(number: str) -> str:
    clean = (number or "").strip()
    if not clean:
        return ""
    if clean.lower().startswith("whatsapp:"):
        return clean
    if not clean.startswith("+"):
        clean = "+" + clean.lstrip("0")
    return f"whatsapp:{clean}"


def _normalize_meta_phone(number: str) -> str:
    clean = (number or "").strip()
    if clean.lower().startswith("whatsapp:"):
        clean = clean.split(":", 1)[1]
    return "".join(ch for ch in clean if ch.isdigit())


def send_telegram_message(
    bot_token: str,
    chat_id: str,
    text: str,
    timeout: int = 15,
) -> dict[str, Any]:
    """Send an alert or summary message via the official Telegram Bot API."""
    token = (bot_token or "").strip()
    target_chat = (chat_id or "").strip()
    if not token or not target_chat:
        return {"ok": False, "channel": "Telegram", "error": "Telegram bot token and chat ID are required."}

    url = f"https://api.telegram.org/bot{token}/sendMessage"
    try:
        response = requests.post(
            url,
            json={
                "chat_id": target_chat,
                "text": text[:4096],
                "disable_web_page_preview": True,
            },
            timeout=timeout,
        )
        payload = response.json() if response.content else {}
        if response.status_code >= 400 or not payload.get("ok"):
            desc = payload.get("description") or f"HTTP {response.status_code}"
            return {"ok": False, "channel": "Telegram", "error": f"Telegram error: {desc}"}
        msg_id = (payload.get("result") or {}).get("message_id")
        return {"ok": True, "channel": "Telegram", "message_id": msg_id}
    except (requests.RequestException, ValueError) as exc:
        return {"ok": False, "channel": "Telegram", "error": f"Telegram network error ({type(exc).__name__})."}


def send_whatsapp_twilio(
    account_sid: str,
    auth_token: str,
    from_number: str,
    to_number: str,
    text: str,
    timeout: int = 15,
) -> dict[str, Any]:
    """Send a WhatsApp message via Twilio's WhatsApp REST API."""
    sid = (account_sid or "").strip()
    token = (auth_token or "").strip()
    from_wa = _normalize_twilio_whatsapp(from_number)
    to_wa = _normalize_twilio_whatsapp(to_number)
    if not sid or not token or not from_wa or not to_wa:
        return {
            "ok": False,
            "channel": "WhatsApp (Twilio)",
            "error": "Twilio Account SID, Auth Token, From number, and To number are required.",
        }

    url = f"https://api.twilio.com/2010-04-01/Accounts/{sid}/Messages.json"
    try:
        response = requests.post(
            url,
            auth=(sid, token),
            data={"From": from_wa, "To": to_wa, "Body": text[:1600]},
            timeout=timeout,
        )
        payload = response.json() if response.content else {}
        if response.status_code >= 400:
            msg = payload.get("message") or f"HTTP {response.status_code}"
            return {"ok": False, "channel": "WhatsApp (Twilio)", "error": f"Twilio error: {msg}"}
        return {"ok": True, "channel": "WhatsApp (Twilio)", "message_id": payload.get("sid")}
    except (requests.RequestException, ValueError) as exc:
        return {"ok": False, "channel": "WhatsApp (Twilio)", "error": f"Twilio network error ({type(exc).__name__})."}


def send_whatsapp_meta(
    access_token: str,
    phone_number_id: str,
    to_number: str,
    text: str,
    timeout: int = 15,
) -> dict[str, Any]:
    """Send a WhatsApp text message via Meta WhatsApp Cloud API."""
    token = (access_token or "").strip()
    phone_id = (phone_number_id or "").strip()
    recipient = _normalize_meta_phone(to_number)
    if not token or not phone_id or not recipient:
        return {
            "ok": False,
            "channel": "WhatsApp (Meta Cloud)",
            "error": "Meta access token, phone number ID, and recipient number are required.",
        }

    url = f"https://graph.facebook.com/v21.0/{phone_id}/messages"
    try:
        response = requests.post(
            url,
            headers={
                "Authorization": f"Bearer {token}",
                "Content-Type": "application/json",
            },
            json={
                "messaging_product": "whatsapp",
                "to": recipient,
                "type": "text",
                "text": {"preview_url": False, "body": text[:4096]},
            },
            timeout=timeout,
        )
        payload = response.json() if response.content else {}
        if response.status_code >= 400:
            err = (payload.get("error") or {}).get("message") or f"HTTP {response.status_code}"
            return {"ok": False, "channel": "WhatsApp (Meta Cloud)", "error": f"Meta WhatsApp error: {err}"}
        messages = payload.get("messages") or []
        msg_id = messages[0].get("id") if messages else None
        return {"ok": True, "channel": "WhatsApp (Meta Cloud)", "message_id": msg_id}
    except (requests.RequestException, ValueError) as exc:
        return {"ok": False, "channel": "WhatsApp (Meta Cloud)", "error": f"Meta network error ({type(exc).__name__})."}


def dispatch_alerts(
    text: str,
    config: dict[str, str],
    *,
    send_telegram: bool = True,
    send_whatsapp: bool = True,
) -> list[dict[str, Any]]:
    """Send a formatted alert/summary across enabled Telegram and WhatsApp channels."""
    results: list[dict[str, Any]] = []
    if send_telegram:
        results.append(
            send_telegram_message(
                config.get("telegram_bot_token", ""),
                config.get("telegram_chat_id", ""),
                text,
            )
        )
    if send_whatsapp:
        provider = (config.get("whatsapp_provider") or "Twilio").strip()
        if provider.lower().startswith("meta"):
            results.append(
                send_whatsapp_meta(
                    config.get("meta_access_token", ""),
                    config.get("meta_phone_number_id", ""),
                    config.get("whatsapp_to", ""),
                    text,
                )
            )
        else:
            results.append(
                send_whatsapp_twilio(
                    config.get("twilio_account_sid", ""),
                    config.get("twilio_auth_token", ""),
                    config.get("twilio_whatsapp_from", ""),
                    config.get("whatsapp_to", ""),
                    text,
                )
            )
    return results


def should_send_alert(
    alert_log: list[dict[str, Any]],
    ticker: str,
    action: str,
    cooldown_minutes: int = 30,
    current: datetime | None = None,
) -> bool:
    """Prevent duplicate alerts for the same ticker and action within cooldown_minutes."""
    now = current.astimezone(IST) if current else now_ist()
    cutoff = now - timedelta(minutes=max(1, int(cooldown_minutes)))
    for entry in alert_log:
        if entry.get("ticker") != ticker or entry.get("action") != action:
            continue
        ts_raw = entry.get("timestamp_iso")
        if not ts_raw:
            continue
        try:
            prev = datetime.fromisoformat(ts_raw)
            if prev.tzinfo is None:
                prev = prev.replace(tzinfo=IST)
            if prev >= cutoff:
                return False
        except ValueError:
            continue
    return True


def check_market_shock(
    snapshots: dict[str, dict[str, Any]],
    *,
    crash_pct: float = -1.2,
    spike_pct: float = 1.2,
) -> dict[str, Any] | None:
    """Detect a market-wide shock from index snapshots.

    snapshots: {"NIFTY 50": {"price": ..., "change_pct": ...}, ...}
    Returns the worst move if it crosses crash/spike thresholds, else None.
    """
    worst_label, worst_pct, worst_price = None, 0.0, 0.0
    for label, snap in (snapshots or {}).items():
        if not snap:
            continue
        pct = snap.get("change_pct")
        if pct is None:
            continue
        try:
            pct_f = float(pct)
        except (TypeError, ValueError):
            continue
        if abs(pct_f) > abs(worst_pct):
            worst_label, worst_pct, worst_price = label, pct_f, float(snap.get("price") or 0)
    if worst_label is None:
        return None
    if worst_pct <= crash_pct:
        kind = "CRASH"
    elif worst_pct >= spike_pct:
        kind = "SURGE"
    else:
        return None
    return {
        "kind": kind,
        "index": worst_label,
        "change_pct": round(worst_pct, 2),
        "price": round(worst_price, 2),
        "all": {
            label: (
                round(float(s.get("price") or 0), 2),
                round(float(s.get("change_pct") or 0), 2),
            )
            for label, s in (snapshots or {}).items() if s
        },
    }


# ---------- NewsNow: breaking-news impact + action classifier ----------
NEWS_TOPICS: dict[str, dict[str, Any]] = {
    "Fed / US Rates": {
        "keywords": ["fed", "federal reserve", "powell", "rate hike", "rate cut", "rates held", "us inflation", "cpi"],
        "impact_pos": "US rates soft: global risk-on, FII inflows, support for rupee & IT",
        "impact_neg": "Fed hawkish/rate-hike: dollar strong, FII outflow risk, IT/banking pressure",
        "action": "Pause fresh buys and check support; give extra attention to IT stocks. On rate-cut news, consider a dip-buy.",
    },
    "Crude Oil": {
        "keywords": ["crude", "oil prices", "brent", "wti", "opec", "petrol", "diesel"],
        "impact_pos": "Crude higher: pressure on OMCs (BPCL/HPCL/IOC), paints, tyres, aviation; benefit to energy companies",
        "impact_neg": "Crude lower: benefit to OMCs/paints/tyres, current account improves",
        "action": "Avoid OMC/paint/tyre stocks on a crude spike; consider dip-buys in them when crude falls.",
    },
    "Trade Deal / Tariff": {
        "keywords": ["trade deal", "trade war", "tariff", "export ban", "import duty", "fta", "deal signed", "deal postponed"],
        "impact_pos": "Deal signed/relief: benefit to exporters (IT, pharma, textiles), market higher",
        "impact_neg": "Deal delay/tariff hikes: pressure on exporter stocks, rupee weak, market lower",
        "action": "If the portfolio is exporter-heavy, check support; on deal delays, defer fresh buys by 1-2 days.",
    },
    "War / Geopolitics": {
        "keywords": ["war", "attack", "missile", "invasion", "ceasefire", "sanctions", "red sea", "defence deal"],
        "impact_pos": "Tension easing/ceasefire: risk-on rally, defence stocks cool off, market higher",
        "impact_neg": "War/tension escalation: crash risk, crude spike, defence stocks higher",
        "action": "Do not panic-sell on war headlines — check the index and support first.",
    },
    "RBI / India Policy": {
        "keywords": ["rbi", "repo rate", "monetary policy", "budget"],
        "impact_pos": "Dovish RBI/budget relief: banking/NBFC up, market rally",
        "impact_neg": "Hawkish RBI/tightening: banking/NBFC pressure, rate-sensitive stocks down",
        "action": "On RBI policy day, keep tighter stop-losses on banking stocks; consider fresh buys only after the policy.",
    },
    "Japan / Global": {
        "keywords": ["japan", "bank of japan", "yen", "nikkei", "china", "ecb"],
        "impact_pos": "Global cues positive: FII risk-on, broad rally possible",
        "impact_neg": "Global selloff (Japan/China/EU): FII outflow risk, weak Indian opening",
        "action": "If a global selloff shows in the morning, do not panic at the open — observe the first 30 minutes of trend.",
    },
    "Govt Policy": {
        "keywords": ["cabinet approves", "government policy", "new policy", "budget", "finance ministry", "subsidy", "pli scheme", "export policy", "import policy", "sebi circular", "sebi new rule", "gst change", "tax change"],
        "impact_pos": "Policy support/relief: rally in beneficiary sectors (infra, defence, EV, exports)",
        "impact_neg": "Policy tightening / tax hikes: pressure on affected sectors, the broad market may weaken",
        "action": "Check stocks of the sector helped or hurt by the policy first. After the news, review the sector chart, then decide entry/exit.",
    },
    # Block Deal / Stake Sale is a SEPARATE topic from Company Orders &
    # Deals: a PE/promoter stake sale changes shareholding, it is NOT an
    # order win, and it must never be labelled "Deal cancel/failed
    # acquisition" (that label caused false crash fear on stake-sale news).
    "Block Deal / Stake Sale": {
        "keywords": ["block deal", "bulk deal", "stake sale", "stake sold", "sells stake", "sold stake", "offload stake", "divests stake", "promoter sells", "pe investor sells", "private equity sells"],
        "impact_pos": "Large buyer in a block deal: renewed interest/support may emerge — verify buyer identity and deal price",
        "impact_neg": "PE/promoter stake sale: short-term supply/overhang pressure may weigh on the stock — verify the buyer and % stake",
        "action": "For a block deal/stake sale, verify the buyer, % stake and deal price first; avoid fresh entries without confirmation.",
    },
    "Company Orders & Deals": {
        "keywords": ["wins order", "won order", "order worth", "bagged order", "contract worth", "crore deal", "acquisition", "merger", "deal cancelled", "deal canceled", "acquisition called off", "merger called off"],
        "impact_pos": "Large order/deal: possible gap-up/rally in the stock, interest in sector peers too",
        "impact_neg": "Deal cancelled / failed acquisition: sharp fall possible in the stock",
        "action": "If the stock gaps up on order news, do not chase — consider a dip-buy near VWAP/support. If it is your holding, consider profit-locking near the old entry.",
    },
    "Threats & Probes": {
        "keywords": ["sebi probe", "sebi bans", "fraud", "scam", "raid", "investigation", "penalty", "fine imposed", "default", "insolvency", "bankruptcy", "downgrade"],
        "impact_pos": "Threat cleared / questions answered: relief rally possible in the stock",
        "impact_neg": "Probe/fraud/penalty: sharp fall in the stock, sector contagion, FII/DII exit risk",
        "action": "If it is your holding, check support and consider an exit; avoid fresh buys until the matter is clear.",
    },
    "Results / Earnings": {
        "keywords": ["results", "earnings", "q2 profit", "beat estimates", "miss estimates", "revenue growth", "dividend"],
        "impact_pos": "Strong results: stock-specific rally, sector higher",
        "impact_neg": "Weak results: stock-specific fall, sector contagion possible",
        "action": "Do not chase a gap-up after results; on a gap-down, consider averaging only after checking support.",
    },
}
_STRONG_NEG = {"crash", "plunge", "fall", "falls", "drop", "drops", "slump", "panic", "selloff", "tumble", "decline", "postponed", "delayed", "cancelled", "ban", "sanction", "war", "attack", "missile", "hike", "surge in yields"}
_STRONG_POS = {"surge", "rally", "rallies", "gain", "gains", "jump", "jumps", "record", "beat", "beats", "growth", "win", "wins", "signed", "deal", "approval", "cut", "eases", "ceasefire"}


# ---------- Strict anti-fake / anti-stale news gate (NewsNow) ----------
# An item may alert ONLY if ALL pass: (1) real published_at parsed from the
# source -> IST, <=2h old AND same IST day (unparseable => DROP, never use
# the system clock); (2) unseen in the persistent store; (3) weekend /
# outside 08:30-15:30 IST: only official NSE/BSE filings published that
# exact day; (4) no rumor/speculation markers unless official NSE/BSE.
MAX_NEWS_AGE = timedelta(hours=2)
OFFICIAL_DOMAINS = ("nseindia.com", "bseindia.com")
OFFICIAL_PUBLISHERS = ("nse", "bse", "nse india", "bse india", "bombay stock exchange", "national stock exchange")
RUMOR_MARKERS = (
    "may offload", "sources say", "source says", "sources said", "buzz",
    "likely to", "considering", "rumor", "rumour", "speculation",
    "speculated", "report says", "reports say", "could offload",
    "may sell stake", "planning to sell", "eyeing stake sale",
)
INTRADAY_PRICE_MARKERS = (
    "share price falls", "share price fall", "shares fall", "shares fell",
    "share price jumps", "shares jump", "shares jumped", "stock falls",
    "stock jumps", "stock plunges", "stock surges", "stock rallies",
    "shares plunge", "shares surge", "shares rally", "falls %", "jumps %",
    "gains %", "loses %", "ends lower", "ends higher", "trades lower",
    "trades higher", "slumps", "tumbles",
)
NEGATIVE_ACTION_HINT = (
    "Negative trigger — check the key support breakdown and volume, "
    "avoid fresh entries without confirmation."
)
POSITIVE_ACTION_NOTE = (
    "If it gaps up, do not chase — consider entry on a pullback-dip near VWAP/support."
)
SEEN_NEWS_PATH = Path(__file__).resolve().parent / "seen_news.json"
SEEN_NEWS_MAX_AGE_DAYS = 7
SEEN_NEWS_MAX_ENTRIES = 5000
_FUZZY_JACCARD_THRESHOLD = 0.85


def _sentiment_aligned_action(rule_action: str, sentiment: str) -> str:
    """Action hint strictly follows sentiment (never gap-up/dip-buy on Negative)."""
    if sentiment == "Negative":
        return NEGATIVE_ACTION_HINT
    if sentiment == "Positive":
        return rule_action if rule_action else POSITIVE_ACTION_NOTE
    return "Impact is unclear — verify the headline, check the chart and support/volume, then decide."


def is_official_source(publisher: str = "", link: str = "") -> bool:
    """True only for a verified official NSE/BSE announcement source."""
    pub = (publisher or "").lower()
    if any(p in pub for p in OFFICIAL_PUBLISHERS):
        return True
    url = (link or "").lower()
    return any(d in url for d in OFFICIAL_DOMAINS)


def is_rumor_headline(title: str, publisher: str = "", link: str = "") -> bool:
    """Unconfirmed speculation — exempt only for official NSE/BSE sources."""
    if is_official_source(publisher, link):
        return False
    text = (title or "").lower()
    return any(m in text for m in RUMOR_MARKERS)


def is_intraday_price_headline(title: str) -> bool:
    text = (title or "").lower()
    return any(m in text for m in INTRADAY_PRICE_MARKERS)


def parse_published_at(raw: Any) -> datetime | None:
    """Parse a real publish timestamp (source) into aware IST; None if unreliable.

    Accepts RFC-822 RSS pubDate, ISO-8601, epoch s/ms (incl. numeric str,
    yfinance providerPublishTime), datetimes. Naive values are IST wall-clock.
    """
    if raw is None or raw == "":
        return None
    if isinstance(raw, datetime):
        return (raw if raw.tzinfo else raw.replace(tzinfo=IST)).astimezone(IST)
    if isinstance(raw, (int, float)) and not isinstance(raw, bool):
        try:
            ts = float(raw)
            if ts > 1e11:
                ts /= 1000.0
            return datetime.fromtimestamp(ts, tz=timezone.utc).astimezone(IST)
        except (OverflowError, OSError, ValueError):
            return None
    text = str(raw).strip()
    if not text:
        return None
    if re.fullmatch(r"\d{10,13}(\.\d+)?", text):
        return parse_published_at(float(text))
    iso = text[:-1] + "+00:00" if text.endswith("Z") else text
    try:
        dt = datetime.fromisoformat(iso)
        return (dt if dt.tzinfo else dt.replace(tzinfo=IST)).astimezone(IST)
    except ValueError:
        pass
    try:
        dt = parsedate_to_datetime(text)
    except (TypeError, ValueError):
        return None
    if dt is None:
        return None
    return (dt if dt.tzinfo else dt.replace(tzinfo=IST)).astimezone(IST)


def format_published_ist(published_at: datetime | None) -> str:
    return "unknown" if published_at is None else published_at.astimezone(IST).strftime("%d %b %Y, %I:%M %p IST")


def news_freshness_label(published_at: datetime, current: datetime | None = None) -> str:
    now = current.astimezone(IST) if current else now_ist()
    mins = int((now - published_at.astimezone(IST)).total_seconds() // 60)
    if mins < 1:
        return "<1 min old"
    if mins < 60:
        return f"{mins} min old"
    return f"{mins // 60}h {mins % 60:02d}m old"


def evaluate_news_freshness(published_at: datetime | None, *, current: datetime | None = None,
                            is_official: bool = False) -> tuple[bool, str]:
    """Strict freshness. Official filings: same-IST-day only (no 2h cap)."""
    if published_at is None:
        return False, "unparseable publish date — dropped (no guessing)"
    now = current.astimezone(IST) if current else now_ist()
    pub = published_at.astimezone(IST)
    if pub > now + timedelta(minutes=5):
        return False, f"future-dated ({format_published_ist(pub)}) — dropped"
    if pub.date() != now.date():
        return False, f"published {format_published_ist(pub)} — previous/other day dropped"
    if not is_official and (now - pub) > MAX_NEWS_AGE:
        return False, f"older than 2h ({news_freshness_label(pub, now)}) — dropped"
    return True, "fresh"


def evaluate_session_guardrail(title: str, published_at: datetime | None, *, current: datetime | None = None,
                               is_official: bool = False) -> tuple[bool, str]:
    """Weekend/outside 08:30-15:30 IST: only official filings published today pass."""
    now = current.astimezone(IST) if current else now_ist()
    session = market_session_status(now)
    if session["in_news_window"]:
        return True, "in news window"
    if is_official and published_at is not None and published_at.date() == now.date():
        return True, "official filing published today — allowed outside hours"
    if is_intraday_price_headline(title):
        return False, f"{session['phase']} — intraday price-movement headline blocked"
    return False, f"{session['phase']} — non-official headline blocked outside market hours"


def _normalize_title(title: str) -> str:
    text = re.sub(r"[^a-z0-9 ]+", " ", (title or "").lower())
    return " ".join(text.split()).strip()


def _title_hash(normalized_title: str) -> str:
    return hashlib.sha256(normalized_title.encode("utf-8")).hexdigest()[:16]


def _title_shingles(normalized_title: str, n: int = 3) -> set[str]:
    words = normalized_title.split()
    if len(words) < n:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


class SeenNewsStore:
    """Persistent seen-news store (seen_news.json beside this file).

    Keyed by URL hash + normalized-title hash, with fuzzy word-shingle
    Jaccard >= 0.85 title matching, so re-worded republications of the same
    story never alert twice — across restarts and across UI/autopilot.
    Entries older than SEEN_NEWS_MAX_AGE_DAYS are pruned on access.
    """

    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path else SEEN_NEWS_PATH
        self._lock = threading.Lock()
        self._entries: list[dict[str, Any]] = []
        self._load()

    def _load(self) -> None:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                data = data.get("entries", [])
            self._entries = [e for e in data if isinstance(e, dict)] if isinstance(data, list) else []
        except (OSError, ValueError):
            self._entries = []

    def _prune(self, now: datetime | None = None) -> None:
        cutoff = (now or now_ist()) - timedelta(days=SEEN_NEWS_MAX_AGE_DAYS)
        kept = []
        for e in self._entries:
            seen_dt = parse_published_at(e.get("seen_at_iso"))
            if seen_dt is None or seen_dt >= cutoff:
                kept.append(e)
        self._entries = kept[-SEEN_NEWS_MAX_ENTRIES:]

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".json.tmp")
            tmp.write_text(json.dumps({"entries": self._entries}, indent=1), encoding="utf-8")
            tmp.replace(self.path)
        except OSError:
            pass  # best-effort: in-memory dedupe still applies this run

    def contains(self, title: str = "", link: str = "") -> bool:
        """Reload-then-check so UI + autopilot processes don't double-alert."""
        with self._lock:
            self._load()
            self._prune()
            norm = _normalize_title(title)
            url_hash = hashlib.sha256((link or "").strip().encode("utf-8")).hexdigest()[:16] if (link or "").strip() else ""
            thash = _title_hash(norm) if norm else ""
            shingles = _title_shingles(norm)
            for e in self._entries:
                if url_hash and e.get("url_hash") == url_hash:
                    return True
                if thash and e.get("title_hash") == thash:
                    return True
                if shingles and _jaccard(shingles, _title_shingles(str(e.get("title_norm", "")))) >= _FUZZY_JACCARD_THRESHOLD:
                    return True
            return False

    def mark_seen(self, title: str = "", link: str = "", publisher: str = "",
                  published_at: datetime | None = None) -> None:
        with self._lock:
            self._load()  # never clobber another process's entries
            self._prune()
            norm = _normalize_title(title)
            url = (link or "").strip()
            self._entries.append({
                "url_hash": hashlib.sha256(url.encode("utf-8")).hexdigest()[:16] if url else "",
                "title_hash": _title_hash(norm) if norm else "",
                "title_norm": norm,
                "title": (title or "")[:300],
                "publisher": publisher or "",
                "published_at_iso": published_at.astimezone(IST).isoformat() if published_at else "",
                "seen_at_iso": now_ist().isoformat(),
            })
            self._entries = self._entries[-SEEN_NEWS_MAX_ENTRIES:]
            self._save()

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)


_default_seen_store: SeenNewsStore | None = None


def get_seen_news_store() -> SeenNewsStore:
    global _default_seen_store
    if _default_seen_store is None:
        _default_seen_store = SeenNewsStore()
    return _default_seen_store


def classify_market_news(title: str) -> dict[str, Any] | None:
    """Classify a headline into topic + sentiment + impact + action (None = noise)."""
    text = (title or "").lower()
    if not text:
        return None
    # India-specific topics must win over generic "rate hike" matches: a
    # headline like "Sensex crash amid RBI rate hike" is an RBI/India story,
    # not a Fed story (Fed keywords below are checked first in dict order).
    # Block Deal / Stake Sale wins over orders/deals (a stake sale is not an
    # order win) and over generic centre-bank keywords.
    priority_topics = ("Block Deal / Stake Sale", "RBI / India Policy", "Govt Policy", "Threats & Probes")
    matched_topic, matched_kw = None, ""
    for topic in priority_topics:
        for kw in NEWS_TOPICS[topic]["keywords"]:
            if kw in text:
                matched_topic, matched_kw = topic, kw
                break
        if matched_topic:
            break
    for topic, rule in NEWS_TOPICS.items():
        if matched_topic:
            break
        for kw in rule["keywords"]:
            if kw in text:
                matched_topic, matched_kw = topic, kw
                break
        if matched_topic:
            break
    if not matched_topic:
        return None
    rule = NEWS_TOPICS[matched_topic]
    neg_hits = sum(1 for w in _STRONG_NEG if w in text)
    pos_hits = sum(1 for w in _STRONG_POS if w in text)
    if matched_topic == "Fed / US Rates" and ("hike" in text or "increase" in text):
        pos_hits, neg_hits = neg_hits, pos_hits + 1
    if matched_topic == "Crude Oil":
        # crude up = negative for India importers; crude down = positive
        up_words = ("surge", "jump", "rally", "rise", "rises", "jumped", "spike", "above")
        down_words = ("fall", "falls", "drop", "drops", "decline", "crash", "eases")
        if any(w in text for w in up_words):
            neg_hits += 1
        elif any(w in text for w in down_words):
            pos_hits += 1
    elif matched_topic == "Threats & Probes":
        # probe/fraud/penalty headlines are inherently negative unless cleared
        if not any(w in text for w in ("cleared", "relief", "no fraud", "clean chit")):
            neg_hits += 1
    elif matched_topic == "Govt Policy":
        if any(w in text for w in ("approves", "approved", "subsidy", "relief", "boost", "cut")):
            pos_hits += 1
        elif any(w in text for w in ("ban", "tighten", "hike", "increase", "curb")):
            neg_hits += 1
    if neg_hits > pos_hits:
        sentiment, impact = "Negative", rule["impact_neg"]
    elif pos_hits > neg_hits:
        sentiment, impact = "Positive", rule["impact_pos"]
    else:
        sentiment, impact = "Neutral", "Impact is unclear — verify the headline and check the chart."
    return {
        "topic": matched_topic, "keyword": matched_kw, "sentiment": sentiment,
        "impact": impact,
        "action": _sentiment_aligned_action(rule.get("action", ""), sentiment),
        "strength": abs(pos_hits - neg_hits),
    }


def filter_alertable_news(
    items: Iterable[dict[str, Any]],
    *,
    current: datetime | None = None,
    seen_store: SeenNewsStore | None = None,
    classify: bool = True,
) -> list[dict[str, Any]]:
    """THE strict gate every NewsNow/pre-market alert path must pass.

    Items: {Title, Publisher, Published|published_at, Link} (extras kept).
    Output: only fresh, non-rumor, session-allowed, unseen items enriched
    with topic/sentiment/impact/action, published_at (IST), published_label,
    age_label — sorted newest-first. Does NOT mark seen; callers mark_seen()
    only after successful dispatch so a failed send can retry.
    """
    now = current.astimezone(IST) if current else now_ist()
    store = seen_store if seen_store is not None else get_seen_news_store()
    out: list[dict[str, Any]] = []
    batch_norms: list[str] = []
    for raw in items or []:
        if not isinstance(raw, dict):
            continue
        title = str(raw.get("Title") or raw.get("title") or "").strip()
        if not title:
            continue
        publisher = str(raw.get("Publisher") or raw.get("publisher") or "")
        link = str(raw.get("Link") or raw.get("link") or raw.get("url") or "")
        official = is_official_source(publisher, link)
        if is_rumor_headline(title, publisher, link):
            continue
        pub_raw = raw.get("published_at", raw.get("Published", raw.get("published")))
        published_at = pub_raw if isinstance(pub_raw, datetime) else parse_published_at(pub_raw)
        ok, _r = evaluate_news_freshness(published_at, current=now, is_official=official)
        if not ok:
            continue
        ok, _r = evaluate_session_guardrail(title, published_at, current=now, is_official=official)
        if not ok:
            continue
        cls = classify_market_news(title) if classify else None
        if classify and not cls:
            continue
        if store.contains(title, link):
            continue
        norm = _normalize_title(title)
        shingles_now = _title_shingles(norm)
        if any(_jaccard(shingles_now, _title_shingles(n)) >= _FUZZY_JACCARD_THRESHOLD for n in batch_norms):
            continue
        batch_norms.append(norm)
        item = dict(raw)
        item.update({
            "Title": title, "Publisher": publisher, "Link": link,
            "published_at": published_at,
            "published_at_iso": published_at.isoformat(),
            "published_label": format_published_ist(published_at),
            "age_label": news_freshness_label(published_at, now),
            "is_official": official,
        })
        if cls:
            item.update(cls)
        out.append(item)
    out.sort(key=lambda it: it["published_at"], reverse=True)
    return out


def _short_text(text: Any, limit: int = 180) -> str:
    """One-line, mobile-friendly trim for Telegram/WhatsApp alerts."""
    clean = " ".join(str(text or "").split())
    if len(clean) <= limit:
        return clean
    return clean[: max(0, limit - 1)].rstrip() + "…"


def format_market_shock_alert(shock: dict[str, Any], headlines: list[str] | None = None) -> str:
    """Format a market crash/surge alert for Telegram and WhatsApp (mobile-first)."""
    kind = shock.get("kind", "MOVE")
    emoji = "🔴" if kind == "CRASH" else "🟢"
    title = "MARKET CRASH" if kind == "CRASH" else "MARKET SURGE"
    lines = [
        f"{emoji} {title} — {shock.get('index', '')} {shock.get('change_pct', 0):+.2f}%",
        f"🕐 {now_ist().strftime('%d %b, %I:%M %p IST')}",
        "",
        "📊 Indices:",
    ]
    for label, (price, pct) in (shock.get("all") or {}).items():
        lines.append(f"• {label}: {price:,.2f} ({pct:+.2f}%)")
    if headlines:
        lines.append("")
        lines.append("📰 Top headline:")
        for h in headlines[:2]:
            lines.append(f"• {_short_text(h, 120)}")
    lines.append("")
    lines.append("🎯 Action:")
    if kind == "CRASH":
        lines.append("• Pause fresh buys — check holdings support/SL first")
        lines.append("• Do not panic-sell; consider an exit only on a support breakdown")
    else:
        lines.append("• Consider entry only on a confirmed breakout")
        lines.append("• Do not chase overextended stocks")
    return "\n".join(lines)


def format_news_alert(classified: dict[str, Any], title: str, publisher: str = "",
                      published_at: Any = None, *, current: datetime | None = None) -> str:
    """Format a breaking-news alert: headline, REAL published time, impact + action.

    published_at may be a datetime or any parseable source timestamp; when
    absent it is taken from classified["published_at"/"published_at_iso"/
    "Published"]. Shows Published IST + age alongside alert IST so freshness
    is verifiable at a glance. Action is re-aligned to sentiment here too,
    so even a hand-built classified dict can never say gap-up on Negative.
    """
    sentiment = classified.get("sentiment", "Neutral")
    emoji = {"Negative": "🔴", "Positive": "🟢"}.get(sentiment, "🟡")
    topic = classified.get("topic", "Market News")
    impact = _short_text(classified.get("impact", ""), 170)
    action = _short_text(
        _sentiment_aligned_action(str(classified.get("action", "") or ""), sentiment)
        if sentiment == "Negative" else (classified.get("action", "") or _sentiment_aligned_action("", sentiment)),
        170,
    )
    pub_dt = published_at if isinstance(published_at, datetime) else parse_published_at(
        published_at if published_at is not None else classified.get(
            "published_at", classified.get("published_at_iso", classified.get("Published", ""))))
    now = current.astimezone(IST) if current else now_ist()
    pub_part = (f" • Published: {format_published_ist(pub_dt)} ({news_freshness_label(pub_dt, now)})"
                if pub_dt is not None else " • Published: unknown")
    lines = [
        f"{emoji} {sentiment.upper()} NEWS — {topic}",
        f"🕐 Alert: {now.strftime('%d %b, %I:%M %p IST')}{pub_part}" + (f" • {publisher}" if publisher else ""),
        "",
        f"📰 {_short_text(title, 220)}",
    ]
    if impact:
        lines += ["", f"🎯 Impact: {impact}"]
    if action:
        lines.append(f"✅ Action: {action}")
    lines.append("")
    lines.append("⚠️ Early flag — verify first, then decide after checking chart/support.")
    return "\n".join(lines)


def format_premarket_briefing(
    indices: dict[str, dict[str, Any]],
    breaking: list[dict[str, Any]],
    *,
    top_movers: list[dict[str, Any]] | None = None,
) -> str:
    """Format the pre-market (08:30-09:15 IST) briefing for WhatsApp/Telegram (mobile-first)."""
    lines = [
        "🌅 PRE-MARKET — today's plan",
        f"🕐 {now_ist().strftime('%d %b, %I:%M %p IST')}",
        "",
        "📊 Indices (previous close):",
    ]
    for label, snap in (indices or {}).items():
        if snap:
            chg = snap.get("change_pct")
            lines.append(
                f"• {label}: {float(snap.get('price') or 0):,.2f} "
                f"({('+%.2f%%' % chg) if chg is not None else '—'})"
            )
        else:
            lines.append(f"• {label}: data unavailable")
    lines.append("")
    lines.append("📰 Overnight headlines:")
    shown = 0
    for item in (breaking or [])[:4]:
        sent = item.get("sentiment", "")
        emoji = {"Negative": "🔴", "Positive": "🟢"}.get(sent, "🟡")
        _pub_label = item.get("published_label") or item.get("Published", "")
        lines.append(
            f"{emoji} {_short_text(item.get('Title', ''), 130)}"
            + (f" (Published: {_pub_label})" if _pub_label else "")
        )
        shown += 1
    if not shown:
        lines.append("• No major market-moving headline found.")
    if top_movers:
        lines.append("")
        lines.append("🔥 Previous session top movers:")
        for row in top_movers[:5]:
            lines.append(
                f"• {row.get('Ticker', '')}: {float(row.get('Price', 0) or 0):,.2f} "
                f"({float(row.get('Day %', 0) or 0):+.2f}%) — {row.get('Setup', '')}"
            )
    lines.append("")
    lines.append("🎯 Plan: review headline-linked sectors first → consider entry/exit near support/VWAP only. No panic decisions.")
    return "\n".join(lines)


def format_trade_alert(bundle: dict[str, Any], execution_status: str = "Signal Alert Only") -> str:
    """Format a concise, mobile-first multi-agent trade alert.

    Top block is Zerodha/Kite-ready: the user reads Telegram, opens Kite,
    and copies symbol/qty/entry/SL/target without scrolling. Detail
    (news/momentum/risk notes) follows below for those who want it.
    """
    plan = bundle.get("strategist") or {}
    news = bundle.get("news") or {}
    tech = bundle.get("technical") or {}
    risk = bundle.get("risk") or {}
    momentum = bundle.get("momentum") or {}

    action = str(plan.get("action", "HOLD") or "HOLD").upper()
    symbol = plan.get("tradingsymbol", bundle.get("ticker", ""))
    exchange = plan.get("exchange", "NSE")
    product = plan.get("product", "CNC")
    order_type = plan.get("order_type", "LIMIT")
    qty = risk.get("recommended_qty", 0)
    entry = float(plan.get("entry_price", 0) or 0)
    stop_loss = float(plan.get("stop_loss", 0) or 0)
    target = float(plan.get("target_price", 0) or 0)
    per_share_risk = float(risk.get("per_share_risk", 0) or 0)
    if not per_share_risk and entry and stop_loss:
        per_share_risk = abs(entry - stop_loss)
    net_rr = risk.get("net_reward_to_risk", risk.get("reward_to_risk", 0))
    emoji = "🟢" if action == "BUY" else ("🔴" if action == "SELL" else "🟡")

    lines = [
        f"{emoji} UNISYNC SIGNAL — {action} {symbol} ({product})",
        "",
        f"📱 Enter in Zerodha/Kite:",
        f"   {exchange}:{symbol} | {product} | {order_type}",
        f"   Qty: {qty} | Entry: ₹{entry:,.2f}",
        f"   SL: ₹{stop_loss:,.2f} | Target: ₹{target:,.2f}",
        f"   Risk/share: ₹{per_share_risk:,.2f} | Total risk: ₹{risk.get('actual_risk_inr', 0):,.2f}",
        f"   Net R:R (after charges): {net_rr:.2f}:1 (est. cost ₹{risk.get('est_total_cost_inr', 0):,.2f})",
        "",
        f"Time: {now_ist().strftime('%d %b %Y, %H:%M IST')} | Live: ₹{bundle.get('live', 0):,.2f} ({bundle.get('pct', 0):+.2f}%)",
        f"Conviction: {plan.get('conviction', 0)}% | Risk Verdict: {risk.get('verdict', 'CAUTION')}",
        "",
        "Detail:",
        f"1) News & Sentiment: {news.get('sentiment_label', 'Neutral')} ({news.get('sentiment_score', 0):+d})",
        f"   {news.get('summary', '')}",
        f"2) Momentum & Volume: {tech.get('bias', 'Neutral')} | Vol {momentum.get('volume_ratio', tech.get('vol_ratio', 1.0)):.2f}x | {momentum.get('breakout_signal', tech.get('rule_signal', ''))}",
        f"3) Execution Status: {execution_status}",
    ]
    if risk.get("warnings"):
        lines.append(f"Risk Notes: {'; '.join(risk['warnings'][:2])}")
    lines.append("Note: this signal is information only — verify the live price in the Kite app before placing an order.")
    return "\n".join(lines)


def format_session_summary(
    *,
    session_phase: str,
    news_scans: list[dict[str, Any]],
    momentum_scans: list[dict[str, Any]],
    risk_candidates: list[dict[str, Any]],
    execution_log: list[dict[str, Any]],
) -> str:
    """Format a structured multi-agent session summary for Telegram and WhatsApp."""
    lines = [
        "UNISYNC MULTI-AGENT TRADING SUMMARY",
        f"Time: {now_ist().strftime('%d %b %Y, %H:%M IST')}",
        f"Session: {session_phase}",
        "",
        "1) News & Sentiment Leaders (08:30–15:30 IST):",
    ]
    if news_scans:
        for row in news_scans[:5]:
            lines.append(
                f"- {row.get('Ticker')}: {row.get('Sentiment')} ({row.get('Score', 0):+d}) — {row.get('Top Catalyst', '')[:90]}"
            )
    else:
        lines.append("- No news batch scan recorded yet.")

    lines.append("")
    lines.append("2) Live Momentum & Volume Scanner Top Movers:")
    if momentum_scans:
        for row in momentum_scans[:5]:
            lines.append(
                f"- {row.get('Ticker')}: INR {row.get('Price', 0):,.2f} ({row.get('Day %', 0):+.2f}%), "
                f"Vol {row.get('Vol Ratio', 1.0):.2f}x, Score {row.get('Momentum Score', 0)}/100 ({row.get('Breakout', '')})"
            )
    else:
        lines.append("- No momentum scan recorded yet.")

    lines.append("")
    lines.append("3) Risk & Execution Manager:")
    if risk_candidates:
        for cand in risk_candidates[:5]:
            lines.append(
                f"- {cand.get('Action')} {cand.get('Ticker')}: Qty {cand.get('Qty')} | "
                f"SL {cand.get('Stop-Loss')} | Tgt {cand.get('Target')} | {cand.get('Verdict')}"
            )
    else:
        lines.append("- No actionable risk-approved candidates in this scan.")

    lines.append("")
    lines.append(f"Orders Executed Today: {len(execution_log)}")
    for order in execution_log[:3]:
        lines.append(
            f"- [{order.get('Mode')}] {order.get('Side')} {order.get('Qty')} {order.get('Symbol')} "
            f"@ INR {order.get('Price', 0):,.2f} ({order.get('Status')})"
        )
    return "\n".join(lines)
