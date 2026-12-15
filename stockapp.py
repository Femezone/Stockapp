import html as _html
import io
import math
import hashlib
import hmac
import json
import os
import re
import secrets
import sqlite3
from contextlib import contextmanager
from datetime import date, datetime, timedelta

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf
from yfinance import EquityQuery
from streamlit.errors import StreamlitSecretNotFoundError
from urllib.parse import urlsplit

from ai_desk_ui import render_ai_trading_desk, render_news_alerts_section, render_settings_page
from market_news import fetch_google_news, fetch_market_breaking_news
from trading_agents import (
    DEFAULT_SCAN_UNIVERSE,
    compute_technical_snapshot,
    resolve_gemini_api_key,
    run_news_sentiment_batch,
    scan_momentum_and_volume,
    swing_pullback_signal,
)
from trade_charges import roundtrip_costs


st.set_page_config(page_title="India Stock Dashboard", page_icon="📈", layout="wide", initial_sidebar_state="expanded")
st.markdown("""
<style>
    /* Remove unnecessary top whitespace & padding */
    .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 2rem !important;
        max-width: 95% !important;
    }
    
    /* Hide Streamlit decorations — but NEVER the whole header: in
       Streamlit 1.66 the sidebar expand button (stExpandSidebarButton)
       lives inside stHeader, so display:none on the header strands a
       collapsed sidebar with no way back. Hide only the right-side
       toolbar actions and make the header transparent/empty. */
    .stDeployButton, .stAppDeployButton, [data-testid="stAppDeployButton"],
    [data-testid="stToolbarActions"], [data-testid="stMainMenu"] {
        display: none !important;
    }
    header[data-testid="stHeader"] {
        background: transparent !important;
        pointer-events: none !important;
    }
    /* Keep the expand button visible & clickable even though the header
       itself is transparent/non-interactive. */
    header[data-testid="stHeader"] [data-testid="stExpandSidebarButton"],
    header[data-testid="stHeader"] [data-testid="stSidebarCollapsedControl"] {
        pointer-events: auto !important;
        background: #ffffff !important;
        border: 1px solid #e2e8f0 !important;
        border-radius: 0.5rem !important;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.12) !important;
    }
    
    /* ---------- Unified professional font system (left + right) ----------
       Base      : 15px / #1e293b  (main content)
       Sidebar   : 14px           (slightly smaller, calmer panel)
       Headings  : 28 / 20 / 17 / 15px, slate-900
       Captions  : 13px / slate-500, metrics 20px value + 12px label  */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
    html, body, [class*="css"], .stApp {
        font-family: 'Inter', 'Segoe UI', system-ui, sans-serif !important;
        font-size: 15px !important;
        color: #1e293b !important;
    }
    [data-testid="stSidebar"], [data-testid="stSidebar"] * {
        font-family: 'Inter', 'Segoe UI', system-ui, sans-serif !important;
        font-size: 14px !important;
    }
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] li {
        color: #334155 !important;
        line-height: 1.45 !important;
    }
    
    /* Headers & Title sizing */
    h1, [data-testid="stTitle"] h1 {
        font-size: 1.75rem !important;
        font-weight: 700 !important;
        letter-spacing: -0.02em !important;
        color: #0f172a !important;
        margin-bottom: 0.25rem !important;
    }
    h2 {
        font-size: 1.25rem !important;
        font-weight: 600 !important;
        color: #0f172a !important;
        margin-top: 0.75rem !important;
        margin-bottom: 0.35rem !important;
    }
    h3, .stSubheader {
        font-size: 1.06rem !important;
        font-weight: 600 !important;
        color: #1e293b !important;
    }
    h4 {
        font-size: 0.94rem !important;
        font-weight: 600 !important;
        color: #334155 !important;
    }
    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {
        font-size: 0.81rem !important;
        line-height: 1.45 !important;
        color: #64748b !important;
    }
    
    /* Metrics display */
    [data-testid="stMetricValue"] {
        font-size: 1.25rem !important;
        font-weight: 700 !important;
        color: #0f172a !important;
    }
    [data-testid="stMetricLabel"] {
        font-size: 0.75rem !important;
        font-weight: 500 !important;
        letter-spacing: 0.02em !important;
        color: #64748b !important;
    }
    [data-testid="stMetricDelta"] { font-size: 0.81rem !important; }

    /* Dataframe tables + inputs */
    .stDataFrame { font-size: 0.875rem !important; }
    .stButton > button, .stSelectbox label, .stTextInput label,
    .stRadio label, .stNumberInput label {
        font-size: 0.94rem !important;
    }
    [data-testid="stSidebar"] .stButton > button {
        font-size: 0.875rem !important;
        font-weight: 600 !important;
    }

    /* Replace default swimming runner icon with modern spinner */
    [data-testid="stStatusWidget"] {
        background-color: transparent !important;
    }
    [data-testid="stStatusWidget"] svg {
        display: none !important;
    }
    [data-testid="stStatusWidget"]::before {
        content: "";
        display: inline-block;
        width: 20px;
        height: 20px;
        border: 2px solid #e2e8f0;
        border-top-color: #2563eb;
        border-radius: 50%;
        animation: spin 0.8s linear infinite;
        vertical-align: middle;
        margin-right: 8px;
    }
    @keyframes spin {
        to { transform: rotate(360deg); }
    }
    
    /* Sidebar polish */
    [data-testid="stSidebar"] {
        padding-top: 1.5rem !important;
    }

    /* Primary alert (research disclaimer) is now in an expander; keep any
       remaining alerts compact. */
    .stAlert {
        padding: 0.55rem 0.8rem !important;
    }

    /* Sidebar navigation: turn the radio list into pill-style nav items.
       Scoped to this widget's key class so other radios are unaffected. */
    .st-key-stock_dashboard_nav [data-testid="stRadio"] > div {
        gap: 2px !important;
    }
    .st-key-stock_dashboard_nav [data-testid="stRadio"] label {
        padding: 0.45rem 0.7rem !important;
        border-radius: 0.5rem !important;
        margin-bottom: 0.1rem !important;
        cursor: pointer !important;
        transition: background-color 0.15s ease !important;
    }
    .st-key-stock_dashboard_nav [data-testid="stRadio"] label:hover {
        background-color: #eff6ff !important;
    }
    .st-key-stock_dashboard_nav [data-testid="stRadio"] label:has(input:checked) {
        background-color: #2563eb !important;
    }
    .st-key-stock_dashboard_nav [data-testid="stRadio"] label:has(input:checked) p {
        color: #ffffff !important;
        font-weight: 600 !important;
    }
    /* Hide the radio circles; the pill highlight shows the selection. */
    .st-key-stock_dashboard_nav [data-testid="stRadio"] svg {
        display: none !important;
    }

    /* Top market-snapshot strip: small compact metrics */
    .st-key-market_snapshot_strip [data-testid="stMetric"] {
        background: transparent !important;
        border: none !important;
        padding: 0 !important;
        margin-bottom: 0 !important;
    }
    .st-key-market_snapshot_strip [data-testid="stMetricLabel"] p {
        font-size: 0.65rem !important;
        font-weight: 600 !important;
        letter-spacing: 0.06em !important;
        text-transform: uppercase !important;
        color: #64748b !important;
        margin-bottom: 0 !important;
    }
    .st-key-market_snapshot_strip [data-testid="stMetricValue"] {
        font-size: 0.98rem !important;
        font-weight: 700 !important;
        color: #0f172a !important;
        line-height: 1.25 !important;
    }
    .st-key-market_snapshot_strip [data-testid="stMetricDelta"] {
        font-size: 0.72rem !important;
    }
    .st-key-market_snapshot_strip .stButton > button {
        padding: 0.3rem 0.5rem !important;
        min-height: 2rem !important;
        font-size: 0.8rem !important;
        font-weight: 600 !important;
        line-height: 1.2 !important;
        white-space: nowrap !important;
    }
    .st-key-market_snapshot_strip [data-testid="stVerticalBlockBorderWrapper"] {
        padding: 0.55rem 0.75rem !important;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data(ttl=120, show_spinner=False)
def get_market_snapshot(ticker):
    history = yf.Ticker(ticker).history(period="5d", interval="5m", auto_adjust=False)
    if history.empty or history["Close"].dropna().empty:
        history = yf.Ticker(ticker).history(period="5d", interval="1d", auto_adjust=False)
        if history.empty or history["Close"].dropna().empty:
            return None
        close = history["Close"].dropna()
        latest = float(close.iloc[-1])
        previous = float(close.iloc[-2]) if len(close) > 1 else latest
        quote_timestamp = close.index[-1]
        interval = "Latest available daily close"
    else:
        close = history["Close"].dropna()
        session_dates = pd.Index(close.index.date).unique()
        latest_session = session_dates[-1]
        latest_session_close = close[pd.Index(close.index.date) == latest_session]
        latest = float(latest_session_close.iloc[-1])
        earlier_sessions = close[pd.Index(close.index.date) < latest_session]
        previous = float(earlier_sessions.iloc[-1]) if not earlier_sessions.empty else latest
        quote_timestamp = latest_session_close.index[-1]
        interval = "Latest available 5-minute bar"
    return {
        "price": latest,
        "change": latest - previous,
        "change_pct": (latest - previous) / previous * 100 if previous else 0,
        "timestamp": quote_timestamp,
        "interval": interval,
    }


# Compact market snapshot strip shown at the top of the main area
# (title row, right side on wide screens). Auto-refreshes every 60s.
@st.fragment(run_every="60s")
def render_market_snapshot_strip():
    indices = [
        ("NIFTY 50", "^NSEI"),
        ("SENSEX", "^BSESN"),
        ("NIFTY BANK", "^NSEBANK"),
        ("IT", "^CNXIT"),
        ("AUTO", "^CNXAUTO"),
        ("PHARMA", "^CNXPHARMA"),
        ("METAL", "^CNXMETAL"),
        ("ENERGY", "^CNXENERGY"),
    ]
    # Fetch first so the market-health pill can reflect the worst move.
    # The 3 indices are fetched in parallel: serially this took ~10-15s on a
    # cold cache; concurrently it is roughly one Yahoo round-trip (~5s max).
    from concurrent.futures import ThreadPoolExecutor

    def _fetch(item):
        label, ticker = item
        try:
            return label, get_market_snapshot(ticker), None
        except Exception as exc:
            return label, None, type(exc).__name__

    snaps = {}
    snap_errors = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for label, snapshot, error_name in pool.map(_fetch, indices):
            snaps[label] = snapshot
            if error_name:
                snap_errors[label] = error_name

    def _health_pill():
        pcts = [float(s["change_pct"]) for s in snaps.values() if s]
        if not pcts:
            return ("⚪ NO DATA", "#64748b", "#f1f5f9")
        worst = min(pcts)
        if worst <= -1.2:
            return ("🔴 CRASH", "#b91c1c", "#fee2e2")
        if worst <= -0.8:
            return ("🟠 WEAK", "#c2410c", "#ffedd5")
        if max(pcts) >= 1.2:
            return ("🟢 SURGE", "#15803d", "#dcfce7")
        return ("🟢 NORMAL", "#15803d", "#dcfce7")

    label_text, fg, bg = _health_pill()

    # Compact single-line strip (shares the title row): one line with all
    # three indices + health pill, instead of a bordered card with three
    # stacked metric blocks in their own row below the title.
    def _chip(_label, _snapshot):
        _short = _label.replace(" 50", "").replace("NIFTY BANK", "BANK")
        if _snapshot:
            _pct = float(_snapshot["change_pct"])
            _arrow = "▲" if _pct >= 0 else "▼"
            _color = "#15803d" if _pct >= 0 else "#b91c1c"
            return (
                f'<span style="white-space:nowrap"><b style="color:#475569">{_short}</b> '
                f'<b style="color:#0f172a">{float(_snapshot["price"]):,.2f}</b> '
                f'<span style="color:{_color};font-weight:700">{_arrow} {abs(_pct):.2f}%</span></span>'
            )
        _err = snap_errors.get(_label)
        _txt = f"({_err})" if _err else "—"
        return f'<span style="white-space:nowrap"><b style="color:#475569">{_short}</b> <span style="color:#94a3b8">{_txt}</span></span>'

    _chips = " &nbsp;·&nbsp; ".join(_chip(_label, snaps.get(_label)) for _label, _ in indices)
    st.markdown(
        f"""
        <div style="display:flex;align-items:center;gap:0.6rem;flex-wrap:wrap;
                    font-size:0.86rem;padding:0.35rem 0.2rem;">
          <span>{_chips}</span>
          <span title="Market health (worst index move today)"
            style="display:inline-block;background:{bg};color:{fg};font-size:0.72rem;font-weight:700;
                   letter-spacing:0.04em;padding:3px 10px;border-radius:999px;white-space:nowrap;">{label_text}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if st.button("↻ Refresh", key="refresh_market_data", help="Refresh all market data"):
            get_stock_full.clear()
            get_market_snapshot.clear()
            get_live_quotes.clear()
            get_intraday_history.clear()
            get_top_market_caps.clear()
            get_indian_ipos_with_gmp.clear()
            get_company_news.clear()
            fetch_google_news.clear()
            st.rerun(scope="app")


# Title only here (pre-login). The snapshot strip is rendered after the login
# gate below, so the login screen opens instantly instead of waiting ~15s for
# Yahoo data first.
# Title + (post-login) index strip share one row, so the NIFTY/SENSEX/BANK
# strip sits beside the dashboard label instead of taking its own row below
# it (saves vertical space / scrolling on every page).
_title_col, _strip_col = st.columns([1.55, 1.95], gap="small", vertical_alignment="center")
with _title_col:
    st.title("India Stock Market Dashboard")
    st.caption(
        "NSE/BSE watchlist, portfolio tracker, technical charts, company financials, "
        "news context, and IPO calendar."
    )

if "custom_holdings" not in st.session_state:
    st.session_state.custom_holdings = []
if "selected_stock" not in st.session_state:
    st.session_state.selected_stock = None
if "realized_pnl" not in st.session_state:
    st.session_state.realized_pnl = 0.0
if "trade_history" not in st.session_state:
    st.session_state.trade_history = []
if "ai_execution_log" not in st.session_state:
    st.session_state.ai_execution_log = []
if "market_ticker_map" not in st.session_state:
    st.session_state.market_ticker_map = {}
if "personal_watchlist" not in st.session_state:
    st.session_state.personal_watchlist = []
# Multi-watchlist storage: 7 named lists side by side (the 7th is Discovery). `personal_watchlist`
# stays as the flattened union of all lists so the rest of the app
# (Opportunities, Long-Term scan, News, AI Desk universe) keeps working
# unchanged. Old profiles migrate into "Watchlist 1" on load.
WATCHLIST_COUNT = 7
DISCOVERY_WATCHLIST_NAME = " Discovery"
WATCHLIST_DEFAULT_NAMES = [
    "Watchlist 1", "Watchlist 2", "Watchlist 3",
    "Watchlist 4", "Watchlist 5", "Watchlist 6",
    DISCOVERY_WATCHLIST_NAME,
]
if "watchlists" not in st.session_state:
    st.session_state.watchlists = {name: [] for name in WATCHLIST_DEFAULT_NAMES}
if "watchlist_names" not in st.session_state:
    st.session_state.watchlist_names = list(WATCHLIST_DEFAULT_NAMES)
if "active_watchlist_idx" not in st.session_state:
    st.session_state.active_watchlist_idx = 0
if "stock_search_results" not in st.session_state:
    st.session_state.stock_search_results = []
if "stock_search_error" not in st.session_state:
    st.session_state.stock_search_error = ""
if "stock_logged_in" not in st.session_state:
    st.session_state.stock_logged_in = False
if "stock_user_email" not in st.session_state:
    st.session_state.stock_user_email = ""
if "stock_profile_loaded_for" not in st.session_state:
    st.session_state.stock_profile_loaded_for = ""

DATA_DIR = os.environ.get("UNISYNC_DATA_DIR", "data")
AUTH_DB = os.environ.get("UNISYNC_AUTH_DB", os.path.join(DATA_DIR, "accounts.sqlite3"))
STOCK_DB = os.environ.get("UNISYNC_STOCK_DB", os.path.join(DATA_DIR, "stockapp.sqlite3"))


@contextmanager
def database_connection(path):
    connection = sqlite3.connect(path, timeout=10)
    try:
        with connection:
            yield connection
    finally:
        connection.close()


@st.cache_data(ttl=60, show_spinner=False)
def search_live(query):
    query = query.strip()
    # Yahoo's search endpoint returns nothing for 1-2 character queries
    # (verified live), so don't waste a request on them.
    if len(query) < 3:
        return []

    response = requests.get(
        "https://query2.finance.yahoo.com/v1/finance/search",
        params={"q": query, "quotesCount": 100, "newsCount": 0},
        headers={"User-Agent": "Mozilla/5.0"},
        timeout=10,
    )
    response.raise_for_status()
    matches = []
    for quote in response.json().get("quotes", []):
        symbol = quote.get("symbol", "")
        if symbol.endswith((".NS", ".BO")):
            name = quote.get("longname") or quote.get("shortname") or symbol
            exchange = "NSE" if symbol.endswith(".NS") else "BSE"
            matches.append({"symbol": symbol, "name": name, "exch": exchange})
    unique = {item["symbol"]: item for item in matches}
    query_lower = query.lower()
    return sorted(
        unique.values(),
        key=lambda item: (
            0 if item["name"].lower().startswith(query_lower)
            or item["symbol"].lower().startswith(query_lower) else 1,
            item["name"],
        ),
    )


def update_stock_search():
    query = st.session_state.stock_search.strip()
    st.session_state.selected_stock = None
    st.session_state.stock_search_results = []
    st.session_state.stock_search_error = ""
    if "stock_search_result" in st.session_state:
        del st.session_state["stock_search_result"]
    if len(query) < 3:
        if query:
            st.session_state.stock_search_error = (
                "Type at least 3 characters to search NSE/BSE stocks."
            )
        return
    try:
        st.session_state.stock_search_results = search_live(query)
        if not st.session_state.stock_search_results:
            st.session_state.stock_search_error = (
                "No NSE/BSE stocks found. Try another company name or ticker."
            )
    except requests.RequestException as exc:
        st.session_state.stock_search_error = (
            f"Stock search is temporarily unavailable ({type(exc).__name__})."
        )


def normalize_account_email(email):
    normalized = email.strip().casefold()
    if (len(normalized) > 254 or normalized.count("@") != 1
            or any(character.isspace() for character in normalized)):
        return None
    local, domain = normalized.rsplit("@", 1)
    if not local or "." not in domain or domain.startswith(".") or domain.endswith("."):
        return None
    return normalized


def password_digest(password, salt):
    return hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=1 << 14,
        r=8,
        p=1,
        dklen=64,
        maxmem=64 * 1024 * 1024,
    )


def initialize_auth_db():
    os.makedirs(os.path.dirname(os.path.abspath(AUTH_DB)), exist_ok=True)
    with database_connection(AUTH_DB) as connection:
        connection.execute(
            """CREATE TABLE IF NOT EXISTS password_accounts (
                email TEXT PRIMARY KEY,
                salt BLOB NOT NULL,
                password_hash BLOB NOT NULL,
                created_at TEXT NOT NULL
            )"""
        )


def create_password_account(email, password):
    normalized = normalize_account_email(email)
    if not normalized:
        return False, "Enter a valid email address."
    if len(password) < 12:
        return False, "Use a password with at least 12 characters."
    if len(password) > 1024:
        return False, "Password must be 1024 characters or fewer."

    initialize_auth_db()
    salt = secrets.token_bytes(16)
    password_hash = password_digest(password, salt)
    with database_connection(AUTH_DB) as connection:
        cursor = connection.execute(
            "INSERT OR IGNORE INTO password_accounts "
            "(email, salt, password_hash, created_at) VALUES (?, ?, ?, ?)",
            (normalized, salt, password_hash, datetime.now().isoformat()),
        )
    if cursor.rowcount == 0:
        return False, "An account with that email already exists. Try logging in."
    return True, normalized


def authenticate_password_account(email, password):
    normalized = normalize_account_email(email)
    if not normalized or not password or len(password) > 1024:
        return None

    initialize_auth_db()
    with database_connection(AUTH_DB) as connection:
        account = connection.execute(
            "SELECT salt, password_hash FROM password_accounts WHERE email = ?",
            (normalized,),
        ).fetchone()

    salt = account[0] if account else b"\0" * 16
    expected_hash = account[1] if account else b"\0" * 64
    actual_hash = password_digest(password, salt)
    if account and hmac.compare_digest(actual_hash, expected_hash):
        return normalized
    return None


def initialize_stock_db():
    os.makedirs(os.path.dirname(os.path.abspath(STOCK_DB)), exist_ok=True)
    with database_connection(STOCK_DB) as connection:
        connection.execute(
            """CREATE TABLE IF NOT EXISTS stock_profiles (
                email TEXT PRIMARY KEY,
                profile_json TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )"""
        )


def load_stock_profile(email):
    initialize_stock_db()
    with database_connection(STOCK_DB) as connection:
        result = connection.execute(
            "SELECT profile_json FROM stock_profiles WHERE email = ?",
            (email,),
        ).fetchone()
    if not result:
        return {}
    profile = json.loads(result[0])
    if not isinstance(profile, dict):
        raise ValueError("Saved stock profile has an invalid format.")
    return profile


def save_stock_profile(email, profile):
    initialize_stock_db()
    with database_connection(STOCK_DB) as connection:
        connection.execute(
            """INSERT INTO stock_profiles (email, profile_json, updated_at)
               VALUES (?, ?, ?)
               ON CONFLICT(email) DO UPDATE SET
                   profile_json = excluded.profile_json,
                   updated_at = excluded.updated_at""",
            (
                email,
                json.dumps(profile, ensure_ascii=False),
                datetime.now().isoformat(),
            ),
        )


def _wl_open_stock(_stock):
    """Watchlist Open: stock ko pending me rakho. Asli nav change
    sidebar radio banne se pehle (top par) apply hota hai, isliye
    yahan stock_dashboard_nav assign nahi karte."""
    st.session_state["wl_open_pending"] = dict(_stock)


def _sync_personal_watchlist():
    """Flatten the 6 named watchlists into `personal_watchlist` (deduped,
    order preserved) so scans/news/AI-desk keep using one union list."""
    seen, flat = set(), []
    for _name in st.session_state.get("watchlist_names", WATCHLIST_DEFAULT_NAMES):
        for _item in st.session_state.get("watchlists", {}).get(_name, []):
            _sym = _item.get("symbol") if isinstance(_item, dict) else None
            if _sym and _sym not in seen:
                seen.add(_sym)
                flat.append(_item)
    st.session_state.personal_watchlist = flat
    return flat


def _dedupe_watchlist_items(items):
    """Exact-symbol dedupe (first occurrence wins) for one watchlist."""
    seen, out = set(), []
    for item in items or []:
        if not isinstance(item, dict):
            continue
        sym = item.get("symbol")
        if not sym or sym in seen:
            continue
        seen.add(sym)
        out.append(item)
    return out


def _watchlists_from_profile(saved):
    """Return (watchlists_dict, names_list) from a saved profile,
    migrating the old single `personal_watchlist` into Watchlist 1.
    Old 6-list profiles gain the 7th Discovery tab automatically."""
    names = saved.get("watchlist_names")
    if not (isinstance(names, list) and names and all(isinstance(n, str) and n.strip() for n in names)):
        names = list(WATCHLIST_DEFAULT_NAMES)
    names = names[:WATCHLIST_COUNT]
    while len(names) < WATCHLIST_COUNT:
        names.append(WATCHLIST_DEFAULT_NAMES[len(names)])
    raw = saved.get("watchlists")
    lists = {}
    if isinstance(raw, dict):
        for n in names:
            items = raw.get(n)
            lists[n] = _dedupe_watchlist_items(items) if isinstance(items, list) else []
    else:
        old = saved.get("personal_watchlist")
        old = _dedupe_watchlist_items(old) if isinstance(old, list) else []
        lists = {n: [] for n in names}
        if old:
            lists[names[0]] = old
    return lists, names


def persist_stock_profile():
    email = st.session_state.stock_user_email
    if not email:
        raise RuntimeError("Cannot save stock data without an authenticated account.")
    _sync_personal_watchlist()
    save_stock_profile(email, {
        "custom_holdings": st.session_state.custom_holdings,
        "personal_watchlist": st.session_state.personal_watchlist,
        "watchlists": st.session_state.watchlists,
        "watchlist_names": st.session_state.watchlist_names,
        "realized_pnl": st.session_state.realized_pnl,
        "trade_history": st.session_state.trade_history,
        "ai_execution_log": st.session_state.ai_execution_log,
        "shadow_signals": st.session_state.get("shadow_signals", []),
    })


def _number(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _normalize_news(raw_news):
    normalized = []
    for article in raw_news or []:
        if not isinstance(article, dict):
            continue
        content = article.get("content") or {}
        if not isinstance(content, dict):
            content = {}
        link = content.get("canonicalUrl") or content.get("clickThroughUrl") or article.get("link") or {}
        if isinstance(link, dict):
            link = link.get("url", "")
        provider_obj = content.get("provider") or article.get("publisher") or {}
        if isinstance(provider_obj, dict):
            provider = (
                provider_obj.get("displayName")
                or provider_obj.get("name")
                or provider_obj.get("publisher")
                or ""
            )
        else:
            provider = str(provider_obj)
        published = (
            content.get("pubDate")
            or article.get("pubDate")
            or article.get("providerPublishTime")
        )
        normalized.append({
            "Title": content.get("title") or article.get("title") or "News article",
            "Publisher": provider,
            "Published": published,
            "Link": link or "",
        })
    return normalized


def get_company_news(ticker, company_name=""):
    """Yahoo news first; Google News RSS fallback. Returns (articles, error_note)."""
    query = (company_name or "").strip() or ticker.replace(".NS", "").replace(".BO", "")
    try:
        raw = yf.Ticker(ticker).news
        articles = _normalize_news(raw)
        if articles:
            return articles, ""
    except Exception:
        pass
    articles = fetch_google_news(query)
    if articles:
        return articles, ""
    return [], "No headlines available right now."


def _statement_value(statement, row_names):
    if statement is None or statement.empty:
        return None
    expected = {"".join(character.lower() for character in name if character.isalnum())
                for name in row_names}
    for row_name in statement.index:
        normalized = "".join(character.lower() for character in str(row_name) if character.isalnum())
        if normalized in expected:
            return _number(statement.loc[row_name].iloc[0])
    return None


def fundamental_feedback(info, statements):
    positive = []
    risks = []
    debt_to_equity = _number(info.get("debtToEquity"))
    current_ratio = _number(info.get("currentRatio"))
    profit_margin = _number(info.get("profitMargins"))
    operating_cash_flow = _statement_value(
        statements.get("Cash flow"), ("Operating Cash Flow", "Operating Cashflow"),
    )
    net_income = _statement_value(
        statements.get("Income statement"), ("Net Income", "Net Income Common Stockholders"),
    )
    if debt_to_equity is not None:
        if debt_to_equity < 100:
            positive.append(f"Reported debt/equity is {debt_to_equity:.1f}%, below 100%.")
        elif debt_to_equity > 200:
            risks.append(f"Reported debt/equity is elevated at {debt_to_equity:.1f}%.")
    if current_ratio is not None:
        if current_ratio >= 1.5:
            positive.append(f"Reported current ratio is {current_ratio:.2f}.")
        elif current_ratio < 1:
            risks.append(f"Reported current ratio is below 1 ({current_ratio:.2f}).")
    if profit_margin is not None:
        if profit_margin > 0:
            positive.append(f"Reported profit margin is positive ({profit_margin:.1%}).")
        else:
            risks.append(f"Reported profit margin is negative ({profit_margin:.1%}).")
    if net_income is not None and operating_cash_flow is not None:
        if net_income > 0 and operating_cash_flow > 0:
            positive.append("Latest reported net income and operating cash flow are positive.")
        elif net_income > 0 >= operating_cash_flow:
            risks.append("Net income is positive but operating cash flow is not.")
        elif net_income <= 0:
            risks.append("Latest reported net income is not positive.")
    if not positive and not risks:
        risks.append("Insufficient reported data to create fundamental flags.")
    return positive, risks


def _history_from_disk_or_download(ticker, period="2y"):
    """Daily bars for one ticker: SQLite disk cache first, else ONE batched
    yf.download call for just this ticker (threaded), then store to disk.

    The batch API is used even for a single ticker because callers like
    scan_opportunities resolve histories for many tickers in a loop — each
    loop iteration then hits the disk cache instead of the network after the
    first cold pass. Returns an empty DataFrame on total failure.
    """
    import disk_cache

    cached = disk_cache.get_prices(f"hist:{ticker}:{period}")
    if cached:
        try:
            df = pd.DataFrame(cached)
            if not df.empty and "Close" in df and "Date" in df:
                df = df.set_index(pd.to_datetime(df["Date"])).drop(columns=["Date"])
                return df
        except Exception:
            pass
    try:
        df = yf.download(
            ticker, period=period, interval="1d", auto_adjust=False,
            progress=False, threads=True, timeout=25,
        )
    except Exception:
        df = pd.DataFrame()
    if df is not None and not df.empty and "Close" in df:
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        try:
            _recs = df.reset_index()
            _idx_col = _recs.columns[0]  # DatetimeIndex name varies by source
            _recs[_idx_col] = _recs[_idx_col].astype(str)
            # Cache under a fixed key name so reads never depend on it.
            _recs = _recs.rename(columns={_idx_col: "Date"})
            disk_cache.set_prices(f"hist:{ticker}:{period}", _recs.to_dict("records"))
        except Exception:
            pass
    return df if df is not None else pd.DataFrame()


def _fetch_info_cached(ticker):
    """yfinance .info with 7-day SQLite disk cache (fundamentals change slowly)."""
    import disk_cache

    cached = disk_cache.get_fundamentals(ticker)
    if cached:
        return cached
    try:
        info = yf.Ticker(ticker).info or {}
    except Exception:
        return {}
    try:
        disk_cache.set_fundamentals(ticker, info)
    except Exception:
        pass
    return info


@st.cache_data(ttl=180, show_spinner=False)
def get_stock_full(ticker, include_details=True):
    stock = yf.Ticker(ticker)
    history = _history_from_disk_or_download(ticker, "2y")
    if history.empty or history["Close"].dropna().empty:
        return {"error": "No price history was returned for this ticker."}

    daily_close = history["Close"].dropna()
    latest = float(daily_close.iloc[-1])
    intraday = pd.DataFrame()
    try:
        intraday = stock.history(period="5d", interval="5m", auto_adjust=False)
    except Exception as exc:
        print(f"Intraday quote unavailable for {ticker}: {type(exc).__name__}")
    if not intraday.empty and intraday["Close"].dropna().size:
        latest = float(intraday["Close"].dropna().iloc[-1])
        quote_timestamp = intraday["Close"].dropna().index[-1]
        quote_label = "Latest available 5-minute Yahoo Finance bar"
    else:
        quote_timestamp = daily_close.index[-1]
        quote_label = "Latest available daily Yahoo Finance close"

    previous_close = float(daily_close.iloc[-2]) if len(daily_close) > 1 else latest
    change = latest - previous_close
    change_pct = change / previous_close * 100 if previous_close else 0
    close = daily_close
    delta = close.diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = -delta.clip(upper=0).rolling(14).mean()
    relative_strength = gain / loss.replace(0, np.nan)
    rsi_series = 100 - 100 / (1 + relative_strength)
    rsi_value = _number(rsi_series.iloc[-1])
    if rsi_value is None:
        rsi_value = 50.0
    macd_line = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    macd_signal = macd_line.ewm(span=9, adjust=False).mean()
    sma50_series = close.rolling(50).mean()
    sma200_series = close.rolling(200).mean()
    sma50 = _number(sma50_series.iloc[-1])
    sma200 = _number(sma200_series.iloc[-1])
    macd_value = _number(macd_line.iloc[-1])
    macd_signal_value = _number(macd_signal.iloc[-1])
    macd_bullish = macd_value is not None and macd_signal_value is not None and macd_value > macd_signal_value
    positives = [
        label for condition, label in (
            (sma50 is not None and latest > sma50, "Price is above the 50-day average"),
            (sma200 is not None and latest > sma200, "Price is above the 200-day average"),
            (macd_bullish, "MACD is above its signal line"),
            (40 <= rsi_value <= 65, f"RSI is in a non-extreme range ({rsi_value:.1f})"),
        ) if condition
    ]
    negatives = [
        label for condition, label in (
            (sma50 is not None and latest < sma50, "Price is below the 50-day average"),
            (sma200 is not None and latest < sma200, "Price is below the 200-day average"),
            (macd_value is not None and macd_signal_value is not None and macd_value < macd_signal_value,
             "MACD is below its signal line"),
            (rsi_value >= 70, f"RSI is elevated ({rsi_value:.1f})"),
            (rsi_value <= 30, f"RSI is weak ({rsi_value:.1f})"),
        ) if condition
    ]
    if len(positives) >= 3 and not negatives:
        signal = "Bullish technical setup"
    elif len(negatives) >= 3 and not positives:
        signal = "Bearish technical risk"
    else:
        signal = "Mixed / wait for confirmation"

    info = {}
    info_error = ""
    news = []
    news_error = ""
    statements = {
        "Income statement": pd.DataFrame(),
        "Balance sheet": pd.DataFrame(),
        "Cash flow": pd.DataFrame(),
    }
    statement_errors = []
    if include_details:
        try:
            info = _fetch_info_cached(ticker)
            if not info:
                info_error = "Company profile unavailable."
        except Exception as exc:
            info_error = f"Company profile unavailable ({type(exc).__name__})."
        try:
            news = _normalize_news(stock.news)
        except Exception:
            news = []
        if not news:
            # Yahoo news is broken in yfinance 1.7 — fall back to Google News RSS
            try:
                news, news_error = get_company_news(ticker, info.get("longName") or info.get("shortName") or "")
            except Exception as exc:
                news, news_error = [], f"News unavailable ({type(exc).__name__})."
        for label, attribute in (
            ("Income statement", "financials"),
            ("Balance sheet", "balance_sheet"),
            ("Cash flow", "cashflow"),
        ):
            try:
                statements[label] = getattr(stock, attribute)
            except Exception as exc:
                statement_errors.append(f"{label} unavailable ({type(exc).__name__}).")

    chart_history = history.copy()
    chart_history["SMA 50"] = sma50_series
    chart_history["SMA 200"] = sma200_series
    return {
        "ticker": ticker,
        "name": info.get("longName") or info.get("shortName") or ticker,
        "sector": info.get("sector") or "Not reported",
        "live": latest,
        "chg": change,
        "pct": change_pct,
        "quote_timestamp": quote_timestamp,
        "quote_label": quote_label,
        "history": chart_history,
        "rsi": rsi_value,
        "macd": macd_value,
        "macd_signal": macd_signal_value,
        "sma50": sma50,
        "sma200": sma200,
        "signal": signal,
        "positives": positives,
        "negatives": negatives,
        "info": info,
        "info_error": info_error,
        "news": news,
        "news_error": news_error,
        "statements": statements,
        "statement_errors": statement_errors,
    }





@st.cache_data(ttl=30, show_spinner=False)
def get_live_quotes(tickers):
    tickers = tuple(dict.fromkeys(tickers))
    quotes = {}
    for start in range(0, len(tickers), 50):
        batch = list(tickers[start:start + 50])
        if not batch:
            continue
        history = yf.download(
            batch, period="5d", interval="5m", group_by="ticker",
            auto_adjust=False, progress=False, threads=True, timeout=20,
            multi_level_index=True,
        )
        for ticker in batch:
            try:
                if isinstance(history.columns, pd.MultiIndex):
                    if ticker in history.columns.get_level_values(0):
                        ticker_history = history[ticker]
                    elif ticker in history.columns.get_level_values(1):
                        ticker_history = history.xs(ticker, axis=1, level=1)
                    else:
                        continue
                elif len(batch) == 1:
                    ticker_history = history
                else:
                    continue
                close = ticker_history["Close"].dropna()
                if close.empty:
                    continue
                session_dates = pd.Index(close.index.date).unique()
                latest_session = session_dates[-1]
                latest_session_close = close[pd.Index(close.index.date) == latest_session]
                prior_sessions = close[pd.Index(close.index.date) < latest_session]
                latest = float(latest_session_close.iloc[-1])
                previous = float(prior_sessions.iloc[-1]) if not prior_sessions.empty else latest
                quotes[ticker] = {
                    "price": latest,
                    "change": latest - previous,
                    "change_pct": (latest - previous) / previous * 100 if previous else 0,
                    "timestamp": latest_session_close.index[-1],
                    "interval": "Latest available 5-minute bar",
                }
            except (KeyError, IndexError, TypeError, ValueError):
                continue
    return quotes


@st.cache_data(ttl=30, show_spinner=False)
def get_intraday_history(ticker):
    history = yf.Ticker(ticker).history(period="5d", interval="5m", auto_adjust=False)
    if history.empty or history["Close"].dropna().empty:
        return pd.DataFrame()
    return history[["Close"]].dropna()


def format_india_time(timestamp):
    if timestamp is None or pd.isna(timestamp):
        return "Unavailable"
    if isinstance(timestamp, (int, float, np.number)):
        value = pd.to_datetime(timestamp, unit="s", utc=True)
    else:
        value = pd.Timestamp(timestamp)
    if value.tzinfo is None:
        value = value.tz_localize("UTC")
    return value.tz_convert("Asia/Kolkata").strftime("%d %b %Y, %I:%M %p IST")


@st.cache_data(ttl=60, show_spinner=False)
def get_top_market_caps():
    query = EquityQuery("and", [
        EquityQuery("eq", ["region", "in"]),
        EquityQuery("eq", ["exchange", "NSI"]),
        EquityQuery("gt", ["intradaymarketcap", 0]),
    ])
    results = []
    for offset in (0, 250):
        page = yf.screen(
            query, offset=offset, size=250,
            sortField="intradaymarketcap", sortAsc=False,
        )
        quotes = page.get("quotes", [])
        if not isinstance(quotes, list):
            raise ValueError("Yahoo Finance returned an invalid NSE screener response.")
        results.extend(quotes)
        if len(quotes) < 250:
            break
    by_symbol = {}
    for quote in results:
        ticker = quote.get("symbol", "")
        market_cap = _number(quote.get("marketCap"))
        if not ticker.endswith(".NS") or not market_cap:
            continue
        by_symbol[ticker] = {
            "Rank": 0,
            "Company": quote.get("longName") or quote.get("shortName") or ticker,
            "Ticker": ticker,
            "Market cap (₹ Cr)": market_cap / 10_000_000,
            "Price (₹)": _number(quote.get("regularMarketPrice")),
            "Change (₹)": _number(quote.get("regularMarketChange")),
            "Change (%)": _number(quote.get("regularMarketChangePercent")),
            "Market cap": market_cap,
            "Market time": quote.get("regularMarketTime"),
        }
    ranked = sorted(by_symbol.values(), key=lambda row: row["Market cap"], reverse=True)
    for rank, row in enumerate(ranked, start=1):
        row["Rank"] = rank
    groups = {
        "Large-cap": ranked[:50],
        "Mid-cap": ranked[100:150],
        "Small-cap": ranked[250:300],
    }
    if not any(groups.values()):
        raise ValueError("Yahoo Finance returned no NSE market-cap results.")
    return groups


def select_market_ticker(widget_key):
    ticker = st.session_state.get(widget_key)
    stock = st.session_state.market_ticker_map.get(ticker)
    if stock:
        st.session_state.selected_stock = stock
        st.session_state.stock_search_results = []


@st.fragment(run_every="60s")
def render_market_cap_watchlists():
    try:
        groups = get_top_market_caps()
    except Exception as exc:
        st.error(f"NSE market-cap rankings are unavailable ({type(exc).__name__}).")
        return

    all_tickers = [row["Ticker"] for rows in groups.values() for row in rows]
    quote_warning = ""
    try:
        live_quotes = get_live_quotes(tuple(all_tickers))
    except Exception as exc:
        live_quotes = {}
        quote_warning = (
            f"Fresh 5-minute quotes are unavailable ({type(exc).__name__}); "
            "showing the latest prices returned by the NSE screener."
        )
    if quote_warning:
        st.warning(quote_warning)
    elif not live_quotes:
        st.warning("No fresh 5-minute quotes were returned; prices below are Yahoo screener snapshots.")
    elif len(live_quotes) < len(all_tickers):
        st.warning(
            f"Fresh 5-minute quotes are unavailable for "
            f"{len(all_tickers) - len(live_quotes)} stocks; those rows use screener snapshots."
        )

    try:
        _wm_map = _wm_pct_for_tickers(tuple(all_tickers))
    except Exception:
        _wm_map = {}

    watch_tabs = st.tabs(list(groups))
    for (group_name, rows), group_tab in zip(groups.items(), watch_tabs):
        with group_tab:
            if len(rows) < 50:
                st.warning(f"Yahoo Finance returned only {len(rows)} of 50 {group_name} results.")
            if not rows:
                st.error(f"No {group_name} results are available from the NSE screener.")
                continue

            display_rows = []
            for row in rows:
                display_row = {
                    "Rank": row["Rank"],
                    "Company": row["Company"],
                    "Ticker": row["Ticker"],
                    "Market cap (₹ Cr)": row["Market cap (₹ Cr)"],
                    "Price (₹)": row["Price (₹)"],
                    "Change (₹)": row["Change (₹)"],
                    "Change (%)": row["Change (%)"],
                    "Week %": _wm_map.get(row["Ticker"], (None, None))[0],
                    "Month %": _wm_map.get(row["Ticker"], (None, None))[1],
                    "Quote time (IST)": format_india_time(row["Market time"]),
                }
                quote = live_quotes.get(row["Ticker"])
                if quote:
                    display_row.update({
                        "Price (₹)": quote["price"],
                        "Change (₹)": quote["change"],
                        "Change (%)": quote["change_pct"],
                        "Quote time (IST)": format_india_time(quote["timestamp"]),
                    })
                display_rows.append(display_row)

            st.dataframe(
                pd.DataFrame(display_rows).style.format({
                    "Market cap (₹ Cr)": "₹{:,.0f}",
                    "Price (₹)": "₹{:,.2f}",
                    "Change (₹)": "{:+,.2f}",
                    "Change (%)": "{:+.2f}%", "Week %": "{:+.2f}%", "Month %": "{:+.2f}%",
                }, na_rep="N/A"),
                width="stretch",
                hide_index=True,
                alt=f"Top {group_name} NSE stocks by market capitalization and latest prices",
            )
            selection_options = {
                "Select a stock": None,
                **{
                    f"{row['Company']} ({row['Ticker']})": {
                        "symbol": row["Ticker"],
                        "name": row["Company"],
                        "exch": "NSE",
                    }
                    for row in rows
                },
            }
            st.session_state.market_ticker_map.update({
                label: stock for label, stock in selection_options.items() if stock
            })
            # No explicit keys: this runs inside a @st.fragment, where keyed
            # widgets collide with the full-app rerun (duplicate-key crash).
            # Labels differ per group, so auto-generated identities stay unique.
            selected_label = st.selectbox(
                f"Choose a {group_name} stock",
                list(selection_options),
            )
            picked_stock = selection_options.get(selected_label)
            if picked_stock:
                if st.button(f"Open chart and portfolio controls ({group_name})"):
                    st.session_state.selected_stock = picked_stock
                    st.session_state.stock_search_results = []
                    st.rerun(scope="app")


def _parse_inr_amount(text):
    if text is None:
        return np.nan
    s = re.sub(r"[^0-9.\-]", "", str(text))
    try:
        return float(s) if s not in ("", "-", ".") else np.nan
    except ValueError:
        return np.nan


@st.cache_data(ttl=900, show_spinner=False)
def get_indian_ipos_with_gmp():
    """Upcoming + open Indian IPOs with grey-market premium.

    Source: InvestorGain live IPO GMP report (Yahoo's calendar only
    returns US ETFs now, which is why this section was always empty).
    Returns a tidy DataFrame; empty frame if the source is unreachable.
    """
    url = "https://www.investorgain.com/report/ipo-gmp-live/331/"
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36"}
    try:
        resp = requests.get(url, headers=headers, timeout=30)
        resp.raise_for_status()
        tables = pd.read_html(io.StringIO(resp.text))
    except Exception:
        return pd.DataFrame()
    if not tables:
        return pd.DataFrame()
    raw = tables[0]
    if "Name" not in str(raw.columns[0]):
        # find the table whose first column mentions Name
        raw = next((t for t in tables if "Name" in str(t.columns[0])), raw)
    df = raw.copy()
    df.columns = [re.sub(r"[▲▼\s]+", " ", str(c)).strip() for c in df.columns]
    for col in list(df.columns):
        if col.startswith("Name"):
            df = df.rename(columns={col: "Company"})
        elif col.startswith("GMP"):
            df = df.rename(columns={col: "GMP"})
        elif col.startswith("Price"):
            df = df.rename(columns={col: "Price"})
        elif col.startswith("IPO Size"):
            df = df.rename(columns={col: "IPO Size"})
        elif col.startswith("BoA"):
            # Source header "BoA Dt" = basis-of-allotment date.
            df = df.rename(columns={col: "Allotment (BoA Dt)"})
        elif col.startswith("Updated"):
            df = df.rename(columns={col: "Updated"})
        elif col.startswith("Anchor"):
            df = df.rename(columns={col: "Anchor"})
    if "Company" not in df.columns:
        return pd.DataFrame()
    df = df[df["Company"].notna() & (df["Company"].astype(str).str.strip() != "")]
    # Source names carry a trailing tag we must strip BEFORE it pollutes the
    # company name, e.g. "Paptech Corp BSE SMEU", "Govindah Nutrition BSE SMEO",
    # "Atomberg Technologies IPOO", "Lalbaba Engineering IPOCT",
    # "InCred Holdings IPOC" (U=Upcoming, O=Open, C=Closed, CT=Closed Today).
    # Older listed rows also arrive mangled, e.g.
    # "Gujarat Victory Forging IPO[email protected] (0%)" (Cloudflare email
    # obfuscation + a trailing GMP-% in parens). Extract the segment, then drop
    # everything from the first BSE/NSE SME or IPO tag onwards.
    df["Company"] = df["Company"].astype(str).str.replace("\xa0", " ", regex=False)
    # NB: no \b after SME — in "BSE SMEU" the status letter U follows SME
    # directly, so a word boundary there would never match.
    df["Segment"] = df["Company"].str.extract(r"\s+(BSE SME|NSE SME)", expand=False).fillna("Mainboard")
    df["Company"] = df["Company"].str.replace(r"\s+(BSE SME|NSE SME).*$", "", regex=True)
    df["Company"] = df["Company"].str.replace(r"\s+IPO(\[email protected\])?(\s*\(.*\))?\s*$", "", regex=True)
    df["Company"] = df["Company"].str.replace(r"\s+IPO[OUCT]+\s*$", "", regex=True)
    df["Company"] = df["Company"].str.replace(r"\s+", " ", regex=True).str.strip()
    # Drop repeated header rows embedded in the table body, and empty names.
    df = df[df["Company"].str.lower().notna()
            & (df["Company"].str.strip() != "")
            & (df["Company"].str.strip().str.lower() != "name")
            & (df["Company"].str.strip().str.lower() != "nan")]

    def _first_amount(s):
        m = re.search(r"[₹]?\s*(-?[\d,]*\.?\d+)", str(s or ""))
        return _parse_inr_amount(m.group(1)) if m else np.nan

    if "GMP" in df.columns:
        df["GMP (₹)"] = df["GMP"].map(_first_amount)
    if "Price" in df.columns:
        df["Issue Price (₹)"] = df["Price"].map(_parse_inr_amount)
        # Upcoming IPOs sometimes carry a placeholder price of 0 — show that
        # as missing instead of a misleading ₹0.00 issue price / listing.
        df.loc[df["Issue Price (₹)"] == 0, "Issue Price (₹)"] = np.nan
    if "GMP (₹)" in df.columns and "Issue Price (₹)" in df.columns:
        df["Expected Listing (₹)"] = df["Issue Price (₹)"] + df["GMP (₹)"]
        df["GMP %"] = np.where(
            df["Issue Price (₹)"] > 0,
            df["GMP (₹)"] / df["Issue Price (₹)"] * 100,
            np.nan,
        )
    # Cells like "10-Dec GMP: 83" / "14-Dec GMP: 94" (open/close/listing with
    # that day's GMP appended) — keep only the day-month part for display and
    # for the Open/Upcoming/Closed status computation below.
    def _clean_day_month(s):
        m = re.search(r"(\d{1,2}-[A-Za-z]{3})", str(s or ""))
        return m.group(1) if m else str(s or "").strip()
    for _col in ("Open", "Close", "Listing", "Allotment (BoA Dt)"):
        if _col in df.columns:
            df[_col] = df[_col].map(_clean_day_month)
    for _col in ("GMP (₹)", "Expected Listing (₹)", "GMP %"):
        if _col in df.columns:
            df[_col] = df[_col].round(1 if _col == "GMP %" else 2)
    keep = [c for c in ["Company", "Segment", "Open", "Close", "Listing", "Allotment (BoA Dt)", "Issue Price (₹)",
                         "GMP (₹)", "Expected Listing (₹)", "GMP %", "IPO Size", "Lot", "Sub", "Updated"]
            if c in df.columns]
    return df[keep].reset_index(drop=True)


POSITIVE_WORDS = {
    "beats", "beat", "growth", "profit", "record", "upgrade", "surge", "strong",
    "wins", "win", "deal", "approval", "expansion", "dividend", "buyback",
    "raises", "raised", "positive", "partnership", "launch",
}
NEGATIVE_WORDS = {
    "miss", "misses", "loss", "decline", "downgrade", "fall", "falls", "weak",
    "fraud", "probe", "investigation", "debt", "cut", "cuts", "layoff",
    "warning", "lawsuit", "default", "negative", "resigns", "resignation",
}


def classify_headline(title):
    words = set("".join(c.lower() if c.isalnum() else " " for c in title).split())
    positive = len(words & POSITIVE_WORDS)
    negative = len(words & NEGATIVE_WORDS)
    if positive > negative:
        return "Positive keywords"
    if negative > positive:
        return "Risk keywords"
    return "Mixed / no clear keywords"


def apply_portfolio_trade(holdings, ticker, name, quantity, price, side):
    if quantity <= 0 or price <= 0:
        return holdings, 0.0, "Quantity and price must be greater than zero."
    updated = [dict(holding) for holding in holdings]
    index = next((i for i, holding in enumerate(updated) if holding["ticker"] == ticker), None)
    realized = 0.0
    if side == "Sell":
        if index is None or quantity > updated[index]["shares"]:
            _held = 0 if index is None else updated[index]["shares"]
            return holdings, 0.0, (f"Sell quantity ({quantity}) cannot exceed the shares "
                                    f"in this portfolio (held: {_held}).")
        position = updated[index]
        realized = (price - position["avg_cost"]) * quantity
        position["shares"] -= quantity
        if position["shares"] == 0:
            updated.pop(index)
    elif side == "Buy":
        if index is None:
            updated.append({
                "ticker": ticker, "shares": quantity, "avg_cost": price,
                "asset_type": "Stock", "name": name,
            })
        else:
            position = updated[index]
            if position["shares"] < 0:
                # Covering an opening short (created when a Buy entry was
                # flipped to Sell in the editor): buying back books realized
                # P&L instead of dividing by a zero/negative share count.
                cover = min(quantity, -position["shares"])
                realized = (position["avg_cost"] - price) * cover
                position["shares"] += quantity
                if position["shares"] == 0:
                    updated.pop(index)
                elif position["shares"] < 0:
                    pass  # still short, avg_cost stays the short rate
                else:  # flipped long: remainder is a fresh buy at this price
                    position["avg_cost"] = price
            else:
                old_cost = position["shares"] * position["avg_cost"]
                position["shares"] += quantity
                position["avg_cost"] = (old_cost + quantity * price) / position["shares"]
    else:
        return holdings, 0.0, "Choose Buy or Sell."
    return updated, realized, ""


def _week_month_pct(hist):
    """(week%, month%) from a Close history frame/series.
    Week = vs 5 trading days ago, Month = vs 21 trading days ago
    (Watchlist wali hi definition). Na mile to (None, None)."""
    try:
        if hist is None:
            return (None, None)
        if hasattr(hist, "columns"):
            if "Close" not in hist:
                return (None, None)
            c = pd.Series(hist["Close"]).dropna().astype(float)
        else:
            c = pd.Series(hist).dropna().astype(float)
        if len(c) < 2:
            return (None, None)
        live = float(c.iloc[-1])
        def _pct(n):
            return (live / float(c.iloc[-n]) - 1) * 100 if len(c) >= n else None
        return (_pct(6), _pct(22))
    except Exception:
        return (None, None)


@st.cache_data(ttl=300, show_spinner=False)
def _wm_pct_for_tickers(tickers):
    """Batch: {ticker: (week%, month%)} — Market Leaders ke liye (3mo data)."""
    out = {}
    try:
        tickers = [t for t in tickers if t]
        if not tickers:
            return out
        dl = yf.download(tickers, period="3mo", interval="1d", auto_adjust=False,
                         progress=False, threads=True, timeout=25, group_by="ticker")
        for t in tickers:
            try:
                h = None
                if dl is not None and not dl.empty:
                    if isinstance(dl.columns, pd.MultiIndex):
                        if t in dl.columns.get_level_values(0):
                            h = dl[t]
                    elif len(tickers) == 1:
                        h = dl
                    elif "Close" in dl:
                        h = dl
                h = h.dropna(subset=["Close"]) if h is not None and not h.empty else None
                if h is not None and len(h) >= 6:
                    out[t] = _week_month_pct(h)
            except Exception:
                continue
    except Exception:
        pass
    return out


def portfolio_df(holdings):
    rows = []
    quote_warning = ""
    try:
        live_quotes = get_live_quotes(tuple(asset["ticker"] for asset in holdings))
    except Exception as exc:
        live_quotes = {}
        quote_warning = f"Fresh portfolio quotes unavailable ({type(exc).__name__})."
        print(quote_warning)
    if holdings and not live_quotes and not quote_warning:
        quote_warning = "No fresh portfolio quotes were returned; cached prices are shown."
    elif len(live_quotes) < len(holdings) and not quote_warning:
        quote_warning = (
            f"Fresh quotes unavailable for {len(holdings) - len(live_quotes)} positions; "
            "cached prices are shown for those positions."
        )
    for asset in holdings:
        try:
            data = get_stock_full(asset["ticker"], include_details=False)
        except Exception as exc:
            print(f"Portfolio quote unavailable for {asset['ticker']}: {type(exc).__name__}")
            data = {"error": f"Quote request failed ({type(exc).__name__})."}
        if data and not data.get("error"):
            quote = live_quotes.get(asset["ticker"])
            latest = quote["price"] if quote else data["live"]
            change_pct = quote["change_pct"] if quote else data["pct"]
            quote_time = quote["timestamp"] if quote else data["quote_timestamp"]
            market_value = asset["shares"] * latest
            cost = asset["shares"] * asset["avg_cost"]
            day_change_val = asset["shares"] * latest * (change_pct / 100.0) / (1.0 + change_pct / 100.0) if (1.0 + change_pct / 100.0) else 0.0
            _wk_pf, _mo_pf = _week_month_pct(data.get("history"))
            rows.append({
                "Company": asset["name"], "Ticker": asset["ticker"],
                "Shares": asset["shares"], "Average cost": asset["avg_cost"],
                "Quantity in portfolio": asset["shares"],
                "Invested amount": cost,
                "Latest price": latest, "Day change %": change_pct,
                "Week %": _wk_pf, "Month %": _mo_pf,
                "Day P&L (₹)": day_change_val,
                "Quote time": format_india_time(quote_time),
                "Market value": market_value, "Unrealized P&L": market_value - cost,
                "Return %": (market_value - cost) / cost * 100 if cost else 0,
                "Technical view": data["signal"] if quote else data["quote_label"],
            })
        else:
            rows.append({
                "Company": asset["name"], "Ticker": asset["ticker"],
                "Shares": asset["shares"], "Average cost": asset["avg_cost"],
                "Quantity in portfolio": asset["shares"],
                "Invested amount": asset["shares"] * asset["avg_cost"],
                "Latest price": np.nan, "Day change %": np.nan, "Week %": np.nan, "Month %": np.nan, "Day P&L (₹)": np.nan,
                "Quote time": "Unavailable",
                "Market value": np.nan, "Unrealized P&L": np.nan,
                "Return %": np.nan, "Technical view": data.get("error", "Price unavailable"),
            })
    result = pd.DataFrame(rows)
    result.attrs["quote_warning"] = quote_warning
    return result


def show_candlestick_chart(data, period_label):
    periods = {"1 month": 22, "3 months": 66, "6 months": 132, "1 year": 252, "2 years": 504}
    history = data["history"].tail(periods[period_label])
    chart = go.Figure()
    chart.add_trace(go.Candlestick(
        x=history.index, open=history["Open"], high=history["High"],
        low=history["Low"], close=history["Close"], name=data["ticker"],
    ))
    chart.add_trace(go.Scatter(x=history.index, y=history["SMA 50"], name="50-day average"))
    chart.add_trace(go.Scatter(x=history.index, y=history["SMA 200"], name="200-day average"))
    chart.update_layout(
        height=520, xaxis_rangeslider_visible=False, yaxis_title="Price",
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        legend={"orientation": "h", "y": 1.02},
    )
    st.plotly_chart(chart, width="stretch")


def show_intraday_chart(ticker):
    try:
        history = get_intraday_history(ticker)
    except Exception as exc:
        st.warning(f"Intraday chart unavailable ({type(exc).__name__}).")
        return
    if history.empty:
        st.info("No 5-minute price history is currently available for this stock.")
        return

    session_dates = pd.Index(history.index.date).unique()
    latest_session = session_dates[-1]
    latest_day = history[pd.Index(history.index.date) == latest_session]
    earlier = history[pd.Index(history.index.date) < latest_session]
    chart = go.Figure()
    chart.add_trace(go.Scatter(
        x=latest_day.index,
        y=latest_day["Close"],
        mode="lines",
        name="5-minute price",
    ))
    if not earlier.empty:
        chart.add_hline(
            y=float(earlier["Close"].iloc[-1]),
            line_dash="dash",
            annotation_text="Previous session close",
        )
    chart.update_layout(
        height=340,
        xaxis_title="Time",
        yaxis_title="Price (₹)",
        margin={"l": 10, "r": 10, "t": 30, "b": 10},
        showlegend=False,
    )
    st.plotly_chart(chart, width="stretch")
    st.caption(
        f"Latest session shown: {format_india_time(latest_day.index[-1])}. "
        "Yahoo Finance 5-minute data may be delayed."
    )


def show_statements(data):
    if data["info_error"]:
        st.caption(data["info_error"])
    info = data["info"]
    ratio_cols = st.columns(4)
    for column, label, key, suffix in (
        (ratio_cols[0], "P/E", "trailingPE", ""),
        (ratio_cols[1], "P/B", "priceToBook", ""),
        (ratio_cols[2], "Debt / equity", "debtToEquity", ""),
        (ratio_cols[3], "Return on equity", "returnOnEquity", "%"),
    ):
        value = _number(info.get(key))
        column.metric(label, f"{value * 100:.1f}{suffix}" if value is not None and key == "returnOnEquity"
                      else f"{value:.2f}{suffix}" if value is not None else "Not reported")

    positive, risks = fundamental_feedback(info, data["statements"])
    positive_col, risk_col = st.columns(2)
    with positive_col:
        st.markdown("**Positive reported fundamentals**")
        for item in positive:
            st.write(f"- {item}")
    with risk_col:
        st.markdown("**Potential fundamental risks**")
        for item in risks:
            st.write(f"- {item}")
    st.caption(
        "These basic flags use reported figures when available. They are not comparable "
        "across every sector and are not a complete assessment of a company."
    )

    for label, statement in data["statements"].items():
        with st.expander(label):
            if statement is None or statement.empty:
                st.info(f"{label} is not available from this data source.")
            else:
                display = statement.iloc[:20, :4].copy()
                display.columns = [str(column.date()) if hasattr(column, "date") else str(column)
                                   for column in display.columns]
                st.dataframe(display, width="stretch")
    for message in data["statement_errors"]:
        st.caption(message)


oidc_user = getattr(st, "user", None)
if oidc_user is not None and getattr(oidc_user, "is_logged_in", False):
    oidc_email = normalize_account_email(getattr(oidc_user, "email", ""))
    if oidc_email:
        if not st.session_state.stock_logged_in or st.session_state.stock_user_email != oidc_email:
            st.session_state.stock_logged_in = True
            st.session_state.stock_user_email = oidc_email
            st.rerun()

if not st.session_state.stock_logged_in:
    st.subheader("Sign in to save your portfolio")
    st.write(
        "Your portfolio, watchlist, and transaction history are saved to your account "
        "and restored when you sign in again."
    )
    st.caption(
        "Stock data is stored in SQLite at data/stockapp.sqlite3 by default. "
        "For hosted deployments, set UNISYNC_STOCK_DB to a persistent disk path."
    )
    login_col, google_col = st.columns([1.5, 1])
    with login_col:
        auth_mode = st.radio(
            "Account",
            ["Log in", "Create account"],
            horizontal=True,
            key="stock_auth_mode",
        )
        with st.form("stock_password_auth"):
            email_input = st.text_input("Email address", key="stock_auth_email")
            password_input = st.text_input(
                "Password",
                type="password",
                key="stock_auth_password",
            )
            confirm_password = ""
            if auth_mode == "Create account":
                confirm_password = st.text_input(
                    "Confirm password",
                    type="password",
                    key="stock_auth_password_confirm",
                )
                st.caption(
                    "Use at least 12 characters. Passwords are stored as salted hashes."
                )
            auth_submitted = st.form_submit_button(
                auth_mode,
                type="primary",
                width="stretch",
            )
        if auth_submitted:
            try:
                if auth_mode == "Create account":
                    if password_input != confirm_password:
                        st.error("Passwords do not match.")
                    else:
                        created, result = create_password_account(email_input, password_input)
                        if created:
                            st.session_state.stock_user_email = result
                            st.session_state.stock_logged_in = True
                            st.rerun()
                        else:
                            st.error(result)
                else:
                    account_email = authenticate_password_account(
                        email_input, password_input,
                    )
                    if account_email:
                        st.session_state.stock_user_email = account_email
                        st.session_state.stock_logged_in = True
                        st.rerun()
                    else:
                        st.error("Email or password is incorrect.")
            except (sqlite3.Error, OSError) as exc:
                print(f"Stock account storage error: {type(exc).__name__}")
                st.error("Account service is unavailable. Please try again.")

    with google_col:
        st.markdown("#### Or use Google")
        try:
            configured_redirect = st.secrets.get("auth", {}).get("redirect_uri", "")
        except StreamlitSecretNotFoundError:
            configured_redirect = ""
        active_url = st.context.url or ""
        configured_origin = urlsplit(configured_redirect).netloc
        active_origin = urlsplit(active_url).netloc
        redirect_mismatch = bool(
            configured_origin and active_origin and configured_origin != active_origin
        )
        if redirect_mismatch:
            st.error(
                f"Google is configured for {configured_origin}, but stockapp is open "
                f"at {active_origin}. Launch with run_stockapp.ps1 and use the stockapp URL."
            )
        elif not configured_redirect:
            st.warning(
                "Stockapp Google OAuth is not configured. Launch with run_stockapp.ps1 "
                "to prepare its separate callback."
            )
        if st.button(
            "Sign in with Google",
            key="stock_google_login",
            width="stretch",
            disabled=redirect_mismatch or not configured_redirect,
        ):
            try:
                st.login()
            except Exception as exc:
                st.error(
                    f"Google sign-in is unavailable ({type(exc).__name__}). "
                    "Configure Streamlit OIDC to enable it."
                )
        st.caption(
            "For local use, add http://localhost:8502/oauth2callback as an authorized "
            "redirect URI in Google Cloud, then start stockapp with run_stockapp.ps1. "
            "Password accounts work without Google setup."
        )
    st.stop()

# Snapshot strip — rendered into the title row's right column, only after
# login so the sign-in screen never waits on Yahoo data.
with _strip_col:
    render_market_snapshot_strip()

def _repair_reversed_buy_sell_dates(hist):
    """One-time repair: a Buy lot dated AFTER its matching Sell (e.g. a
    matching Buy added later with a recent date) swaps Time with that Sell
    when quantities match, so chronology and hold-days are correct."""
    def _p(s):
        try:
            return datetime.strptime(str(s or ""), "%Y-%m-%d %H:%M")
        except (TypeError, ValueError):
            return None
    from collections import defaultdict
    buys, sells = defaultdict(list), defaultdict(list)
    for i, e in enumerate(hist):
        if e.get("Side") == "Buy":
            buys[e.get("Ticker", "")].append(i)
        elif e.get("Side") == "Sell":
            sells[e.get("Ticker", "")].append(i)
    changed = False
    for tick, bidx in buys.items():
        for bi, si in zip(bidx, sells.get(tick, [])):
            b, s = hist[bi], hist[si]
            bt, st_ = _p(b.get("Time")), _p(s.get("Time"))
            if bt and st_ and bt > st_ and int(b.get("Quantity") or 0) == int(s.get("Quantity") or 0):
                b["Time"], s["Time"] = s.get("Time", ""), b.get("Time", "")
                changed = True
    if changed:
        hist.sort(key=lambda e: _p(e.get("Time")) or datetime.min, reverse=True)
    return changed


if st.session_state.stock_profile_loaded_for != st.session_state.stock_user_email:
    try:
        saved_profile = load_stock_profile(st.session_state.stock_user_email)
        holdings = saved_profile.get("custom_holdings", [])
        watchlist = saved_profile.get("personal_watchlist", [])
        trade_history = saved_profile.get("trade_history", [])
        ai_execution_log = saved_profile.get("ai_execution_log", [])
        shadow_signals = saved_profile.get("shadow_signals", [])
        if not (isinstance(shadow_signals, list) and all(isinstance(item, dict) for item in shadow_signals)):
            raise ValueError("Saved shadow signal log has invalid fields.")
        realized_pnl = _number(saved_profile.get("realized_pnl", 0.0))
        if (
            not isinstance(holdings, list)
            or not all(isinstance(item, dict) for item in holdings)
            or not isinstance(watchlist, list)
            or not all(isinstance(item, dict) for item in watchlist)
            or not isinstance(trade_history, list)
            or not all(isinstance(item, dict) for item in trade_history)
            or not isinstance(ai_execution_log, list)
            or not all(isinstance(item, dict) for item in ai_execution_log)
            or realized_pnl is None
        ):
            raise ValueError("Saved stock profile has invalid fields.")
    except (sqlite3.Error, OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"Stock profile load error: {type(exc).__name__}")
        st.error("Could not load your saved portfolio. Please retry or contact support.")
        st.stop()
    _wl_lists, _wl_names = _watchlists_from_profile(saved_profile)
    st.session_state.watchlists = _wl_lists
    st.session_state.watchlist_names = _wl_names
    st.session_state.active_watchlist_idx = 0
    # Drop orphaned negative (short/flipped) holdings from older saves so a
    # flipped entry's phantom -1 share does not pollute the portfolio table.
    holdings = [h for h in holdings if int(h.get("shares", 0) or 0) > 0]
    st.session_state.custom_holdings = holdings
    _sync_personal_watchlist()
    st.session_state.realized_pnl = realized_pnl
    st.session_state.trade_history = trade_history
    # One-time date repair (reversed Buy/Sell dates from later repairs)
    if _repair_reversed_buy_sell_dates(trade_history):
        try:
            persist_stock_profile()
        except Exception:
            pass
    st.session_state.ai_execution_log = ai_execution_log
    st.session_state.shadow_signals = shadow_signals
    st.session_state.stock_profile_loaded_for = st.session_state.stock_user_email

# Left Sidebar Navigation for Sections.
# Display labels carry emojis; the mapping keeps the section logic below
# comparing against the plain names it already uses.
# NOTE: this must run before the search/trade block below, because that
# block is only rendered on the Portfolio page.
SECTION_LABELS = {
    "Portfolio": " Portfolio",
    "AI Trading Desk": "AI Trading Desk",
    "Opportunities": " Opportunities",
    "Long-Term Value": "Long-Term Value",
    "My watchlist": " My watchlist",
    "Market leaders": " Market leaders",
    "Company analysis": "Company analysis",
    "Scenarios & IPOs": " Scenarios & IPOs",
    "News": " News",
    "Settings": "Settings",
}
# Pending navigation kabhi sidebar radio banne se PEHLE apply karo.
# Open wala case stock ko Company Analysis me bhejta hai; scan wala case
# sirf AI Trading Desk kholta hai.
_pending_nav = st.session_state.pop("wl_open_pending", None)
_pending_section = st.session_state.pop("wl_pending_section", None)
_has_pending_nav = bool(_pending_nav or _pending_section)
if _pending_section:
    st.session_state.stock_dashboard_nav = SECTION_LABELS.get(
        _pending_section,
        _pending_section if _pending_section in SECTION_LABELS.values() else SECTION_LABELS["Company analysis"],
    )
if _pending_nav:
    st.session_state.selected_stock = _pending_nav
    st.session_state.stock_search_results = []
    if not _pending_section:
        st.session_state.stock_dashboard_nav = SECTION_LABELS["Company analysis"]
    # Company Analysis dropdown bhi usi stock par set karo, warna page
    # purani yaad ki hui value (aksar RELIANCE) par land hota hai
    _pend_sym = _pending_nav.get("symbol") if isinstance(_pending_nav, dict) else None
    if _pend_sym:
        st.session_state.pop("analysis_ticker", None)
        st.session_state["analysis_ticker"] = _pend_sym

selected_label = st.sidebar.radio(
    "📊 Dashboard",
    list(SECTION_LABELS.values()),
    key="stock_dashboard_nav",
)
selected_section = next(
    name for name, label in SECTION_LABELS.items() if label == selected_label
)

# --- Tab change par purani memory saaf karo ---
# Bina iske selected_stock (ASHOKLEY/BAJAJFINSV jaisa purana card) har tab par
# dikhta rehta hai jab tak page refresh (F5) na karo. Pending "Open" wala
# case alag hai — wahan jaanbujh kar stock set hota hai, usko mat chhedo.
if not _has_pending_nav:
    _prev_section = st.session_state.get("_prev_section")
    if _prev_section is not None and _prev_section != selected_section:
        st.session_state["selected_stock"] = None
        st.session_state["stock_search_results"] = []
        st.session_state["stock_search_error"] = ""
        if selected_section != "Company analysis":
            st.session_state.pop("analysis_ticker", None)
st.session_state["_prev_section"] = selected_section

# Account block at the bottom of the sidebar: just the email + Log out.
with st.sidebar:
    st.markdown("---")
    st.caption(f"👤 {st.session_state.stock_user_email}")
    if st.button("Log out", key="stock_logout", width="stretch"):
        st.session_state.stock_logged_in = False
        st.session_state.stock_user_email = ""
        st.session_state.stock_profile_loaded_for = ""
        st.session_state.custom_holdings = []
        st.session_state.personal_watchlist = []
        st.session_state.watchlists = {name: [] for name in WATCHLIST_DEFAULT_NAMES}
        st.session_state.watchlist_names = list(WATCHLIST_DEFAULT_NAMES)
        st.session_state.active_watchlist_idx = 0
        st.session_state.realized_pnl = 0.0
        st.session_state.trade_history = []
        st.session_state.ai_execution_log = []
        st.session_state.shadow_signals = []
        if oidc_user is not None and getattr(oidc_user, "is_logged_in", False):
            st.logout()
        st.rerun()

# ========= Stock search and portfolio (trade) controls =========
# These live ONLY on the Portfolio page so every other page opens straight
# on its own main content. `selected` itself is still resolved further
# below from session state, so other pages keep working with the stock
# picked on Portfolio / Watchlist / Market leaders.
def _render_portfolio_ticker_editor():
    """Table ke Edit button se khulta hai: usi ticker ki sab entries,
    wahin edit/delete (delete par in-row confirm). Save par holdings
    trade_history se recalculate hote hain."""
    _tick = st.session_state.get("pf_edit_ticker")
    if not _tick:
        return
    _hist = st.session_state.trade_history
    _entries = [(i, e) for i, e in enumerate(_hist) if e.get("Ticker") == _tick]
    if not _entries:
        st.caption(f"No entries found for {_tick}.")
        return
    st.markdown(f"##### Edit entries — {_tick}")
    # Missing-Buy repair: agar is ticker ki koi Sell bina matching Buy ke hai
    # (purana Buy entry Sell mein flip ho gaya tha), toh yahan us Buy ko wapas
    # add kiya ja sakta hai taaki Sell ledger mein buy rate/P&L match ho.
    _sell_times = [_parse_entry_time(e.get("Time")) for _, e in _entries
                   if e.get("Side") == "Sell"]
    _buy_times = [_parse_entry_time(e.get("Time")) for _, e in _entries
                  if e.get("Side") == "Buy"]
    _sell_times = [t for t in _sell_times if t is not None]
    _buy_times = [t for t in _buy_times if t is not None]
    _has_orphan_sell = bool(_sell_times) and not any(
        b <= min(_sell_times) for b in _buy_times)
    if _has_orphan_sell:
        with st.container(border=True):
            st.markdown(
                f"**⚠ No matching Buy found for the Sell entry of {_tick}.** "
                "If you bought this stock earlier, add its details below — "
                "the buy rate and P&L in the Sell History will match automatically."
            )
            with st.form(f"pf_addbuy_{_tick}"):
                _ab1, _ab2, _ab3, _ab4 = st.columns(4)
                _ab_qty = _ab1.number_input("Buy qty", min_value=1, max_value=100000,
                    value=1, step=1, key=f"pf_addbuy_qty_{_tick}")
                _ab_price = _ab2.number_input("Buy rate (₹)", min_value=0.01, step=0.05,
                    value=100.0, key=f"pf_addbuy_price_{_tick}")
                _ab_date = _ab3.date_input("Buy date", value=datetime.now().date(),
                    key=f"pf_addbuy_date_{_tick}")
                _ab_time = _ab4.text_input("Buy time (HH:MM)", value="11:29",
                    key=f"pf_addbuy_time_{_tick}")
                _ab_saved = st.form_submit_button("Add matching Buy", type="primary")
            if _ab_saved:
                _ab_time_clean = _ab_time.strip() or "10:00"
                _ab_when = f"{_ab_date.strftime('%Y-%m-%d')} {_ab_time_clean}"[:16]
                if len(_ab_when) == 13:  # "HH" only -> ":00"
                    _ab_when += ":00"
                elif len(_ab_when) == 16 and _ab_when[13] != ":":
                    _ab_when = f"{_ab_date.strftime('%Y-%m-%d')} 10:00"
                _ok2, _msg2 = _add_matching_buy(_tick, _ab_qty, _ab_price, _ab_when,
                                                company=_entries[0][1].get("Company", ""))
                if _ok2:
                    st.success(_msg2)
                    st.rerun(scope="app")
                else:
                    st.error(_msg2)
    # Close position: appends a fresh Sell for the FULL current holding at a
    # price the user confirms (default = avg cost). Mutating an old Buy entry
    # into a Sell breaks the chronological rebuild, hence this separate path.
    _holding = next((h for h in st.session_state.custom_holdings
                     if h.get("ticker") == _tick), None)
    if _holding is not None and int(_holding.get("shares", 0)) > 0:
        with st.container(border=True):
            st.markdown(f"**Close position — {_tick}** (sell all {int(_holding['shares'])} shares)")
            with st.form(f"pf_closepos_{_tick}"):
                _cp_col1, _cp_col2 = st.columns([2, 1])
                _close_price = _cp_col1.number_input(
                    "Sell price (₹)", min_value=0.01, step=0.05,
                    value=float(_holding.get("avg_cost") or 0.01),
                    key=f"pf_close_price_{_tick}",
                )
                _do_close = _cp_col2.form_submit_button(
                    "Close position", type="primary", width="stretch")
            if _do_close:
                _ok, _msg = _close_position(_tick, _close_price)
                if _ok:
                    st.success(_msg)
                    st.session_state.pf_edit_ticker = None
                    st.rerun(scope="app")
                else:
                    st.error(_msg)
    # --- Entries ki list: har entry ek line; sirf chuni hui ka form khulta hai ---
    _open_idx = st.session_state.get("pf_open_entry_idx")
    # --- Entries: ek hi Excel jaisi table (har entry ek row, saare fields
    # ek line me). Cell par double-click karke wahin badlo, phir ek hi
    # 💾 Save dabao. Koi alag-alag form rows nahi, koi popup nahi. ---
    _rows = []
    for _idx, _entry in _entries:
        _edt = _parse_entry_time(_entry.get("Time"))
        _rows.append({
            "Action": _entry.get("Side", ""),
            "Shares": int(_entry.get("Quantity") or 1),
            "Price": float(_entry.get("Price") or 0.01),
            "Date": _edt.strftime("%Y-%m-%d") if _edt else datetime.now().strftime("%Y-%m-%d"),
            "Time": _edt.strftime("%H:%M") if _edt else "10:00",
            "Company": str(_entry.get("Company", "") or ""),
        })
    _entries_df = pd.DataFrame(_rows)
    _hdr_col, _save_col = st.columns([4, 1.4], gap="small", vertical_alignment="bottom")
    with _hdr_col:
        st.caption("Double-click a cell to edit · Action / Shares / Price / Date / Time / Company")
    _save_clicked = False
    with _save_col:
        if st.button("💾 Save all changes", key=f"pf_entries_save_all_{_tick}", type="primary", width="stretch"):
            _save_clicked = True

    _prev_entries_state = st.session_state.get(f"pf_entries_excel_{_tick}") or {}
    _edited_rows_e = (_prev_entries_state.get("edited_rows") or {}) if isinstance(_prev_entries_state, dict) else {}
    _edited_df = st.data_editor(
        _entries_df,
        width="stretch", hide_index=True,
        num_rows="fixed",
        key=f"pf_entries_excel_{_tick}",
        column_config={
            "Action": st.column_config.SelectboxColumn("Action", options=["Buy", "Sell"], required=True),
            "Shares": st.column_config.NumberColumn("Shares", min_value=1, step=1, format="%d"),
            "Price": st.column_config.NumberColumn("Price (₹)", min_value=0.01, step=0.05, format="₹%.2f"),
            "Date": st.column_config.TextColumn("Date", help="YYYY-MM-DD"),
            "Time": st.column_config.TextColumn("Time", help="HH:MM"),
            "Company": st.column_config.TextColumn("Company"),
        },
    )
    if _save_clicked:
        _changed_any = False
        _save_error = ""
        _snapshot = [dict(e) for e in _hist]
        try:
            for _rkey, _cells in ((_edited_rows_e or {}).items() if isinstance(_edited_rows_e, dict) else []):
                if not isinstance(_cells, dict) or not _cells:
                    continue
                _pos = int(_rkey)
                if not (0 <= _pos < len(_entries)):
                    continue
                _hidx, _old = _entries[_pos]
                _new = _edited_df.iloc[_pos]
                _when = f"{str(_new['Date']).strip()} {str(_new['Time']).strip()}"[:16]
                if len(_when) == 13:
                    _when += ":00"
                if _parse_entry_time(_when) is None:
                    raise ValueError(f"Row {_pos + 1}: date/time sahi nahi hai (YYYY-MM-DD HH:MM use karo).")
                _hist[_hidx] = {**_old, "Side": str(_new["Action"]), "Quantity": int(_new["Shares"]),
                                "Price": float(_new["Price"]), "Company": str(_new["Company"]).strip(),
                                "Time": _when}
                _changed_any = True
        except Exception as _ex:
            _save_error = str(_ex)
            st.session_state.trade_history = _snapshot
            _hist = st.session_state.trade_history
        if _save_error:
            st.error(_save_error + " Kuch bhi save nahi hua.")
        elif not _changed_any:
            st.warning("No changes found — pehle kisi cell ko badlo, phir 💾 Save dabao.")
        else:
            _hist_sorted = sorted(_hist, key=lambda e: _parse_entry_time(e.get("Time")) or datetime.min, reverse=True)
            st.session_state.trade_history = _hist_sorted
            _hist = st.session_state.trade_history
            _holdings, _realized, _error = _recompute_portfolio_from_history()
            if _error:
                st.session_state.trade_history = _snapshot
                _hist = st.session_state.trade_history
                st.error(_error + " Kuch bhi save nahi hua.")
            else:
                st.session_state.custom_holdings = _holdings
                st.session_state.realized_pnl = _realized
                try:
                    persist_stock_profile()
                except (sqlite3.Error, OSError) as exc:
                    print(f"Stock profile save error: {type(exc).__name__}")
                    st.error("Saved in this session, but could not be saved to account. Please retry.")
                else:
                    st.session_state.pop(f"pf_entries_excel_{_tick}", None)
                    st.success("Saved. Portfolio recalculated.")
                    st.rerun(scope="app")

    # Galat entry undo: row chuno -> Delete (holdings/P&L auto-fix)
    _edel_col, _edel_btn = st.columns([3, 1.4], gap="small", vertical_alignment="bottom")
    _edel_pick = _edel_col.selectbox(
        "Remove an entry",
        [""] + [f"#{_i + 1} · {_e.get('Side','')} {_e.get('Quantity','')} × {_tick} @ ₹{float(_e.get('Price') or 0):,.2f} · {_e.get('Time','')}" for _i, (_ix, _e) in enumerate(_entries)],
        key="pf_entry_del_pick",
    )
    if _edel_pick and _edel_btn.button("🗑 Delete entry", key="pf_entry_del_btn", type="primary", width="stretch"):
        _del_pos = int(_edel_pick.split("·")[0].replace("#", "").strip()) - 1
        _orig_del_idx = _entries[_del_pos][0]
        _okd, _msgd = _delete_history_entry(int(_orig_del_idx))
        st.session_state.pop(f"pf_entries_excel_{_tick}", None)
        st.session_state.pop("pf_entry_del_pick", None)
        st.session_state["_trade_flash"] = _msgd if _okd else f"⚠ {_msgd}"
        st.rerun(scope="app")

    # Panel band karna ho to is ek button se
    if st.button("✕ Close editor", key="pf_editor_close", width="stretch"):
        st.session_state.pf_edit_ticker = None
        st.session_state.pf_del_pending = None
        st.session_state["pf_edit_pick"] = ""
        st.rerun(scope="app")


if selected_section == "Portfolio":
    # Search shares the "Find stocks" heading row (heading left, search box
    # right) instead of taking its own full-width row below it -- saves
    # vertical space so the portfolio table starts higher on the page.
    _find_col, _search_col = st.columns([1.15, 1.85], gap="small", vertical_alignment="bottom")
    with _find_col:
        st.subheader("Find stocks")
        st.caption("Type at least 3 characters to find matching NSE/BSE stocks.")
    with _search_col:
        st.text_input(
            "Company or ticker",
            placeholder="e.g. Reliance, TCS, INFY — search stock",
            key="stock_search",
            on_change=update_stock_search,
        )

    if st.session_state.stock_search_error:
        st.info(st.session_state.stock_search_error)

    search_results = st.session_state.stock_search_results
    if search_results:
        result_labels = {
            f"{item['name']} · {item['symbol']} · {item['exch']}": item
            for item in search_results
        }
        chosen_label = st.selectbox(
            "Search results",
            list(result_labels),
            key="stock_search_result",
        )
        st.session_state.selected_stock = result_labels[chosen_label]

selected = st.session_state.selected_stock
selected_data = None
if selected and selected_section == "Portfolio":
    ticker = selected["symbol"]
    try:
        selected_data = get_live_quotes((ticker,)).get(ticker)
    except Exception as exc:
        st.warning(f"Fresh quote unavailable ({type(exc).__name__}).")
    if not selected_data:
        try:
            selected_data = get_market_snapshot(ticker)
        except Exception as exc:
            st.warning(f"Latest market price unavailable ({type(exc).__name__}).")

    # Compact selected-stock card: name+ticker, price, day change and the
    # watchlist button share one row; the trade form is a single row below
    # (no separate heading/caption lines), so the card takes ~half the
    # vertical space it used to.
    with st.container(border=True):
        # 6 named watchlists: stock ko kis list mein add karna hai, yahi se chuno.
        _wl_names_all = list(st.session_state.watchlist_names) or list(WATCHLIST_DEFAULT_NAMES)
        _wl_default_idx = st.session_state.active_watchlist_idx
        if not (0 <= _wl_default_idx < len(_wl_names_all)):
            _wl_default_idx = 0
        _wl_target_col, _wl_info_col = st.columns([2.2, 3], gap="small", vertical_alignment="bottom")
        with _wl_target_col:
            wl_target_name = st.selectbox(
                "Watchlist",
                _wl_names_all,
                index=_wl_default_idx,
                key=f"wl_target_{ticker}",
            )
        _wl_in_target = any(
            i.get("symbol") == ticker
            for i in st.session_state.watchlists.get(wl_target_name, [])
        )
        _wl_owner_now = [
            _n for _n in _wl_names_all
            if any(i.get("symbol") == ticker for i in st.session_state.watchlists.get(_n, []))
        ]
        with _wl_info_col:
            if _wl_owner_now:
                st.caption(f"✓ Is stock in watchlist(s): {', '.join(_wl_owner_now)}")
            else:
                st.caption("Not in any watchlist yet — add it below.")
        _name_col, _price_col, _chg_col, _wl_col = st.columns(
            [3, 1.15, 1.15, 1.35], gap="small", vertical_alignment="bottom",
        )
        with _name_col:
            st.markdown(
                f"#### {_html.escape(str(selected['name']))} "
                f"<span style='font-size:0.78rem;color:#64748b;font-weight:500'>"
                f"{_html.escape(ticker)} · {_html.escape(str(selected['exch']))}</span>",
                unsafe_allow_html=True,
            )
        with _price_col:
            if selected_data:
                _price_col.metric("Price", f"₹{selected_data['price']:,.2f}")
            else:
                _price_col.caption("Price unavailable")
        with _chg_col:
            if selected_data:
                _chg_col.metric(
                    "Today", f"{selected_data['change_pct']:+.2f}%",
                    f"₹{selected_data['change']:+,.2f}",
                )
            else:
                _chg_col.caption("—")
        with _wl_col:
            _wl_btn_label = (
                "✕ Remove"
                if _wl_in_target
                else "➕ Add"
            )
            if st.button(_wl_btn_label, key=f"add_watchlist_{ticker}", width="stretch"):
                _lst = st.session_state.watchlists.setdefault(wl_target_name, [])
                if _wl_in_target:
                    _lst[:] = [i for i in _lst if i.get("symbol") != ticker]
                elif all(i.get("symbol") != ticker for i in _lst):
                    _lst.append(dict(selected))
                _sync_personal_watchlist()
                try:
                    persist_stock_profile()
                except (sqlite3.Error, OSError) as exc:
                    print(f"Stock profile save error: {type(exc).__name__}")
                    st.error("Could not save your watchlist. Please retry.")
                else:
                    st.success(
                        f"{ticker} {'✕' if _wl_in_target else '✓'} {wl_target_name}"
                    )
                    st.rerun()

        if selected_data:
            st.caption(
                f"{selected_data['interval']} · "
                f"{format_india_time(selected_data['timestamp'])} · "
                "manual portfolio entry only — no broker order"
            )
            trade_price_key = f"trade_price_{ticker}"
            if trade_price_key not in st.session_state:
                st.session_state[trade_price_key] = float(selected_data["price"])
            _held_now = next((int(h.get("shares", 0)) for h in st.session_state.custom_holdings
                              if h.get("ticker") == ticker), 0)
            st.caption(f"{ticker}: current holding = {_held_now} share(s) — sell quantity cannot exceed this. "
                       f"The latest quote is pre-filled in the price field; adjust it if needed.")
            with st.form(f"trade_form_{ticker}"):
                _side_col, quantity_col, price_col, submit_col = st.columns(
                    [1.3, 1, 1.3, 1], vertical_alignment="bottom",
                )
                side = _side_col.radio(
                    "Action",
                    ["Buy", "Sell"],
                    horizontal=True,
                    key=f"trade_side_{ticker}",
                    label_visibility="collapsed",
                )
                quantity = quantity_col.number_input(
                    "Shares",
                    min_value=1,
                    max_value=100000,
                    value=1,
                    step=1,
                    key=f"trade_qty_{ticker}",
                )
                trade_price = price_col.number_input(
                    "Price per share (₹)",
                    min_value=0.01,
                    step=0.05,
                    key=trade_price_key,
                )
                trade_submitted = submit_col.form_submit_button(
                    f"Record {side.lower()}",
                    type="primary",
                    width="stretch",
                )
            # ✕ tab-band button: bina trade kiye selected-stock card band karo
            if st.button("✕ Close tab", key=f"trade_close_{ticker}"):
                st.session_state.selected_stock = None
                st.session_state.stock_search_results = []
                st.session_state.pop("stock_search_result", None)
                st.rerun(scope="app")
            if trade_submitted:
                _now_str = datetime.now().strftime("%Y-%m-%d %H:%M")
                _sig = (ticker, side, int(quantity), round(float(trade_price), 2), _now_str)
                _last_sig = st.session_state.get("_last_trade_sig")
                if _last_sig == _sig:
                    # Double-click / double-submit within the same minute:
                    # tab pehle hi band ho chuka hota hai, yeh safety net hai
                    # taaki dusri duplicate entry na bane.
                    st.warning("This trade was just recorded — duplicate entry blocked.")
                else:
                    updated, realized, error = apply_portfolio_trade(
                        st.session_state.custom_holdings,
                        ticker,
                        selected["name"],
                        int(quantity),
                        float(trade_price),
                        side,
                    )
                    if error:
                        st.error(error)
                    else:
                        st.session_state.custom_holdings = updated
                        st.session_state.realized_pnl += realized
                        st.session_state.trade_history.insert(0, {
                            "Time": _now_str,
                            "Side": side,
                            "Ticker": ticker,
                            "Quantity": int(quantity),
                            "Price": float(trade_price),
                            "Realized P&L": realized,
                            "Company": selected.get("name", ticker),
                        })
                        st.session_state["_last_trade_sig"] = _sig
                        try:
                            persist_stock_profile()
                        except (sqlite3.Error, OSError) as exc:
                            print(f"Stock profile save error: {type(exc).__name__}")
                            st.error("Transaction recorded for this session, but could not be saved to your account.")
                        else:
                            # ✅ Save confirm + tab auto-close: user ko turant
                            # pata chalega trade save hui, aur dobara click
                            # karke double entry nahi banegi. Naya stock
                            # click/search karne par nayi tab khulegi.
                            st.session_state["_trade_flash"] = (
                                f"✅ {side} recorded: {int(quantity)} × {ticker} "
                                f"@ ₹{float(trade_price):,.2f}"
                                + (f" · Realized ₹{realized:+,.2f}" if side == "Sell" else "")
                            )
                            st.session_state.selected_stock = None
                            st.session_state.stock_search_results = []
                            st.session_state.pop("stock_search_result", None)
                            st.rerun(scope="app")
        else:
            st.warning(
                "No market quote is available for this stock right now. "
                "Try refreshing before recording a transaction."
            )


def _entry_plan(price, atr, support, resistance, horizon):
    """Rule-based entry/exit plan from ATR + support/resistance.

    Entry zone near current price, stop beyond support (or 1.5x ATR),
    targets at 2R and 3R. Returns dict with verdict-ready numbers.
    """
    price = float(price or 0)
    atr = float(atr or 0) or price * 0.02
    if horizon == "short":
        risk = max(atr * 0.9, price * 0.008)
        hold = "1–3 sessions"
    else:
        risk = max(atr * 1.5, price * 0.015)
        hold = "2–8 weeks"
    stop = round(max(0.05, price - risk), 2)
    if support and support > 0:
        # Use support only if it is within the ATR risk budget; otherwise
        # keep the ATR stop (~1.5x ATR long / 0.9x short) so risk stays sane.
        support_stop = float(support) * 0.995
        if price - support_stop <= risk * 1.15:
            stop = round(max(0.05, support_stop), 2)
    risk_per = max(0.05, price - stop)
    t1 = round(price + risk_per * 2.0, 2)
    t2 = round(price + risk_per * 3.0, 2)
    if resistance and resistance > 0:
        # cap targets near known resistance so they stay realistic
        t1 = round(min(t1, float(resistance)), 2) if float(resistance) > price else t1
    return {
        "entry": round(price, 2),
        "stop": stop,
        "target1": t1,
        "target2": t2,
        "risk_pct": round(risk_per / price * 100, 1) if price else 0.0,
        "target1_pct": round((t1 - price) / price * 100, 1) if price else 0.0,
        "target2_pct": round((t2 - price) / price * 100, 1) if price else 0.0,
        "hold": hold,
    }


def _entry_verdict(score, qualifies, direction, rsi, news_score, horizon):
    """Decide ENTRY NOW / WAIT / AVOID for a candidate. Returns (label, reason)."""
    if direction == "SELL":
        return "⛔ AVOID (downtrend)", "Setup is bearish — avoid entry in the short term."
    if horizon == "short":
        if qualifies and score >= 55:
            return "✅ ENTRY NOW", f"Volume-backed breakout (score {score}) — momentum looks strong."
        if qualifies:
            return "👀 WAIT — pullback entry", f"Setup is valid but score ({score}) is low; enter near VWAP on a dip."
        return "⏳ WAIT", "Threshold not crossed yet — consolidation phase; wait for the trigger."
    # long horizon
    if score >= 62 and news_score >= -10 and not (rsi and rsi >= 78):
        return "✅ ENTRY NOW", f"Trend + score ({score}) is strong — build a position with a stop-loss."
    if score >= 52:
        return "👀 WAIT — on a dip", f"Trend is fine (score {score}); RSI {rsi} is overextended, so wait for a pullback." if rsi and rsi >= 70 else f"Score {score} is borderline — entry near the 50-day average would be better."
    return "⏳ WAIT", "Long-term setup not confirmed yet — mixed zone."


def _exit_verdict(holding, snap, news_score):
    """Sell / Trim / Hold check for an EXISTING holding. Returns (label, reason)."""
    live = float(snap.get("live") or 0)
    cost = float(holding.get("avg_cost") or 0)
    if live <= 0 or cost <= 0:
        return "⏳ HOLD / CHECK", "Live price unavailable — refresh the data."
    pnl_pct = (live - cost) / cost * 100
    support = float(snap.get("support_20d") or 0)
    signal = str(snap.get("rule_signal", ""))
    rsi = float(snap.get("rsi") or 50)
    if support and live < support * 0.995:
        return "🔴 EXIT / SELL", f"Price broke below the 20-day support of ₹{support:,.2f} (P&L {pnl_pct:+.1f}%) — trend is weakening; consider an exit."
    if "Bearish" in signal and news_score <= -15:
        return "🔴 EXIT / SELL", f"Bearish technicals + negative news ({news_score:+d}) — both weak; consider an exit (P&L {pnl_pct:+.1f}%)."
    if rsi >= 78 and pnl_pct >= 25:
        return "🟡 TRIM / BOOK PROFIT", f"RSI {rsi:.0f} is overbought and profit is {pnl_pct:+.1f}% — book partial profit and reduce the position."
    if "Bearish" in signal:
        return "🟡 CAUTION / HOLD", f"Technicals are bearish but news is stable — hold, and exit below the stop-loss (support) (P&L {pnl_pct:+.1f}%)."
    if pnl_pct <= -18:
        return "🟡 REVIEW", f"P&L {pnl_pct:+.1f}% is in deep loss — recheck fundamentals/news; average only when the trend turns up again."
    return "🟢 HOLD", f"Trend/news are stable (P&L {pnl_pct:+.1f}%) — hold and trail the stop-loss."


@st.cache_data(ttl=600, show_spinner=False)
def _opportunity_universe(holdings_tickers, watchlist_tickers):
    """Wide scan universe: top market caps + scan defaults + user lists."""
    names = {}
    try:
        groups = get_top_market_caps()
        for rows in groups.values():
            for row in rows:
                names[row["Ticker"]] = row["Company"]
    except Exception:
        pass
    tickers = list(names)
    for t in list(DEFAULT_SCAN_UNIVERSE) + list(holdings_tickers) + list(watchlist_tickers):
        if t and t not in tickers:
            tickers.append(t)
    return tuple(tickers[:150]), names


@st.cache_data(ttl=86400, show_spinner=False)
def swing_backtest_pf(ticker):
    """3-year walk-forward PF for the v3 Pullback strategy on ONE ticker.

    Same params as the offline report (CNC, risk 1.5%, alloc 25%, warmup 200,
    hold 30d, 5d SL cooldown, net of charges+slippage). Two cache layers:
    RAM (@st.cache_data, 24h) + SQLite disk (7 days, survives restarts).
    Returns (profit_factor, n_trades, net_pnl); PF is None when the ticker
    has no valid history/trades.
    """
    import disk_cache

    cached = disk_cache.get_pf(ticker)
    if cached:
        pf_val, n_tr, net_val = cached
        return (
            None if pf_val is None else float(pf_val),
            int(n_tr),
            float(net_val),
        )
    try:
        from walk_forward_backtest import backtest_ticker, summarize
        hist = _history_from_disk_or_download(ticker, "3y")
        if hist is None or hist.empty or len(hist) < 210:
            disk_cache.set_pf(ticker, (None, 0, 0.0))
            return (None, 0, 0.0)
        trades = backtest_ticker(
            ticker, hist, capital=100000.0, max_risk_pct=1.5, max_alloc_pct=25.0,
            product="CNC", warmup_days=200, max_hold_days=30,
            slippage_pct=0.1, sl_cooldown_days=5,
        )
        s = summarize(trades, capital=100000.0)
        result = (float(s["profit_factor"]), int(s["trades"]), float(s["net_pnl"]))
        disk_cache.set_pf(ticker, result)
        return result
    except Exception:
        return (None, 0, 0.0)


def long_term_value_scan(ticker_list, names):
    """Long-Term Value picks: ROE>15%, D/E<0.8 (yfinance debtToEquity is in %),
    positive earnings growth, AND (15-35% below 52w high OR weekly EMA50/RSI<38
    oversold zone). Hold-time = median trading days to +15% over 5y history."""
    # --- Parallel prefetch: batch-download NOT available for 5y per-ticker
    # histories via one call cheaply across 150 names, so histories come from
    # the disk-cache layer (yf.download per ticker, threaded) and .info calls
    # run in a 10-worker pool. Both were previously fully sequential.
    from concurrent.futures import ThreadPoolExecutor

    def _load_hist(t):
        try:
            return _history_from_disk_or_download(t, "5y")
        except Exception:
            return pd.DataFrame()

    hist_by_ticker = {}
    with ThreadPoolExecutor(max_workers=10) as _pool:
        for _t, _h in zip(ticker_list, _pool.map(_load_hist, ticker_list)):
            hist_by_ticker[_t] = _h

    info_by_ticker = {}
    with ThreadPoolExecutor(max_workers=10) as _pool:
        for _t, _info in zip(ticker_list, _pool.map(_fetch_info_cached, ticker_list)):
            info_by_ticker[_t] = _info or {}

    rows = []
    for ticker in ticker_list:
        hist = hist_by_ticker.get(ticker)
        if hist is None or hist.empty or "Close" not in hist or len(hist) < 260:
            continue
        info = info_by_ticker.get(ticker) or {}
        if not info:
            continue
        roe = _number(info.get("returnOnEquity"))
        de = _number(info.get("debtToEquity"))
        eg = _number(info.get("earningsGrowth"))
        if roe is None or de is None or eg is None:
            continue
        if not (roe > 0.15 and de < 80.0 and eg > 0):
            continue
        close = hist["Close"].dropna().astype(float)
        if len(close) < 260:
            continue
        live = float(close.iloc[-1])
        hi52 = float(close.tail(252).max())
        below52 = (1.0 - live / hi52) * 100.0 if hi52 > 0 else 0.0
        weekly = close.resample("W").last().dropna()
        w_ema50 = float(weekly.ewm(span=50, adjust=False).mean().iloc[-1]) if len(weekly) >= 50 else live
        _wd = weekly.diff()
        _wg = _wd.clip(lower=0).rolling(14).mean()
        _wl = (-_wd.clip(upper=0)).rolling(14).mean()
        _wrs = _wg / _wl.replace(0, np.nan)
        w_rsi = float((100 - 100 / (1 + _wrs)).iloc[-1]) if len(weekly) >= 15 else 50.0
        discount_ok = 15.0 <= below52 <= 35.0
        oversold_ok = (live < w_ema50) and (w_rsi < 38.0)
        if not (discount_ok or oversold_ok):
            continue
        # --- Event-based hold time (FIXED) ---
        # Old logic measured time-to-+15% from EVERY random day (1,000+
        # overlapping samples) — meaningless. Correct approach: only measure
        # from past ENTRY TRIGGER events (the same conditions that make this
        # stock a pick today: 15-35% below its then-52w high, OR weekly RSI<38
        # while below weekly EMA50), non-overlapping: after an event resolves
        # (+15% touched, or 252 trading days pass = censored), the next event
        # search starts after that resolution.
        roll_hi = close.rolling(252).max()
        below_hist = (1.0 - close / roll_hi) * 100.0
        disc_hist = ((below_hist >= 15.0) & (below_hist <= 35.0)).fillna(False)
        # Weekly RSI/EMA50 mapped back onto each daily bar (last completed week).
        _wk_close = close.resample("W").last().dropna()
        _wk_ema50 = _wk_close.ewm(span=50, adjust=False).mean()
        _wkd = _wk_close.diff()
        _wkl = (-_wkd.clip(upper=0)).rolling(14).mean()
        _wkr = _wkd.clip(lower=0).rolling(14).mean() / _wkl.replace(0, np.nan)
        _wk_rsi = 100 - 100 / (1 + _wkr)
        _wk_over = ((_wk_close < _wk_ema50) & (_wk_rsi < 38.0)).fillna(False)
        # Map each week-label to the first daily bar on/after it (no look-ahead:
        # an event on day i only uses weekly data whose week ended <= day i).
        over_hist = pd.Series(False, index=close.index)
        if len(_wk_over):
            wk_labels = _wk_over.index
            pos = close.index.searchsorted(wk_labels)
            for _wi, _p in enumerate(pos):
                if _p < len(close) and bool(_wk_over.iloc[_wi]):
                    over_hist.iloc[_p:] = True if _p == 0 else over_hist.iloc[_p:]
                    # set from this bar until next week label is handled below
            # forward-fill the mapped oversold flag weekly:
            _map = pd.Series(np.nan, index=close.index, dtype=float)
            for _wi, _p in enumerate(pos):
                if _p < len(close):
                    _map.iloc[_p] = 1.0 if bool(_wk_over.iloc[_wi]) else 0.0
            over_hist = _map.ffill().fillna(0.0).astype(bool)
        trigger = (disc_hist | over_hist).fillna(False)
        vals = close.values
        trig = trigger.values if hasattr(trigger, "values") else np.asarray(trigger)
        days_list = []
        n_hist = len(vals)
        i = 252  # rolling 52w high needs a year of warmup
        while i < n_hist - 1:
            if not trig[i]:
                i += 1
                continue
            lvl = vals[i] * 1.15
            resolved = None
            for j in range(i + 1, min(n_hist, i + 1 + 252)):
                if vals[j] >= lvl:
                    resolved = j
                    break
            if resolved is None:
                # censored: never reached +15% within a year — skip this
                # event (do not count it as a fast success); move past window
                i = min(n_hist - 1, i + 252)
                continue
            days_list.append(resolved - i)
            i = resolved + 1  # non-overlapping: next event after resolution
        if len(days_list) >= 3:
            med_days = int(np.median(days_list))
            hold_label = (f"~{med_days // 21} mo ({len(days_list)} past events)" if med_days >= 21
                          else f"~{med_days} trading days ({len(days_list)} past events)")
        elif days_list:
            med_days = None
            hold_label = f"Insufficient history ({len(days_list)} past event(s), need 3)"
        else:
            med_days = None
            hold_label = "Insufficient history (no past entry-trigger events)"
        rows.append({
            "Company": names.get(ticker) or ticker,
            "Ticker": ticker,
            "Price (₹)": round(live, 2),
            "ROE %": round(roe * 100, 1),
            "Debt/Eq": round(de / 100.0, 2),
            "Earn Growth %": round(eg * 100, 1),
            "Below 52w High %": round(below52, 1),
            "Weekly RSI": round(w_rsi, 1),
            "Est Hold (days)": med_days if med_days is not None else np.nan,
            "Past Events": len(days_list),
            "Est Hold (approx)": hold_label,
            "Entry Zone": ("Discount zone (15-35% below 52w high)" if discount_ok else "Oversold zone (below weekly EMA50, RSI<38)"),
        })
    rows.sort(key=lambda r: (r["Est Hold (days)"] if pd.notna(r["Est Hold (days)"]) else 9999))
    return rows[:20]


@st.cache_data(ttl=600, show_spinner=False)
def scan_opportunities(tickers, names_json):
    """Score a wide universe for breakouts, news catalysts and records.

    Short score = intraday momentum/volume (existing scanner).
    Long score = trend (SMA50/200, MACD, RSI) + news sentiment + 52w position.
    Returns (short_df, long_df) as lists of dicts (cache-friendly).
    """
    names = json.loads(names_json or "{}")
    ticker_list = list(tickers)

    # --- Short-term: intraday momentum/volume scanner (existing engine) ---
    try:
        mom_rows, _note = scan_momentum_and_volume(
            ticker_list, interval="5m", min_vol_ratio=1.2, min_move_pct=0.4,
        )
    except Exception:
        mom_rows = []
    mom_by_ticker = {r["Ticker"]: r for r in mom_rows}

    # --- Long-term + news + records: full detail per ticker ---
    long_rows = []
    for ticker in ticker_list:
        try:
            data = get_stock_full(ticker)
        except Exception:
            continue
        if data.get("error"):
            continue
        try:
            snap = compute_technical_snapshot(data)
        except Exception:
            snap = {}
        hist = data.get("history")
        ret_1m = ret_3m = dist_52w = np.nan
        try:
            closes = hist["Close"].dropna() if hist is not None and "Close" in hist else pd.Series(dtype=float)
            if len(closes) >= 22:
                ret_1m = float((closes.iloc[-1] / closes.iloc[-22] - 1) * 100)
            if len(closes) >= 64:
                ret_3m = float((closes.iloc[-1] / closes.iloc[-64] - 1) * 100)
            if len(closes) >= 250:
                hi52, lo52 = float(closes.tail(252).max()), float(closes.tail(252).min())
                dist_52w = float((closes.iloc[-1] - lo52) / (hi52 - lo52) * 100) if hi52 > lo52 else np.nan
        except Exception:
            pass
        # News sentiment from already-fetched headlines (rule-based, no AI cost)
        try:
            from trading_agents import _rule_based_news_sentiment
            news_rep = _rule_based_news_sentiment(data.get("news") or [], data.get("name") or ticker)
            news_score = int(news_rep.get("sentiment_score", 0))
            catalyst = (news_rep.get("key_catalysts") or [""])[0]
        except Exception:
            news_score, catalyst = 0, ""
        trend_score = int(snap.get("setup_score", 50))
        long_score = int(round(
            trend_score * 0.55
            + max(-25, min(25, news_score)) * 0.8
            + (12 if pd.notna(ret_1m) and ret_1m > 5 else 0)
            + (10 if pd.notna(dist_52w) and dist_52w > 85 else 0)
        ))
        long_score = max(0, min(100, long_score))
        triggers = []
        if data.get("positives"):
            triggers.append(f"Trend: {data['positives'][0]}")
        if pd.notna(ret_1m) and ret_1m >= 5:
            triggers.append(f"1M +{ret_1m:.1f}%")
        if pd.notna(dist_52w) and dist_52w >= 85:
            triggers.append(f"Near 52w high ({dist_52w:.0f}%)")
        if news_score >= 20:
            triggers.append(f"News {news_score:+d}: {str(catalyst)[:70]}")
        plan = _entry_plan(
            float(data.get("live") or 0), snap.get("atr"),
            snap.get("support_20d"), snap.get("resistance_20d"), "long",
        )
        verdict, verdict_reason = _entry_verdict(
            long_score, False, "BUY", float(data.get("rsi") or 0), news_score, "long",
        )
        long_rows.append({
            "Company": names.get(ticker) or data.get("name") or ticker,
            "Ticker": ticker,
            "Price (₹)": round(float(data.get("live") or 0), 2),
            "Day %": round(float(data.get("pct") or 0), 2),
            "Signal": data.get("signal", ""),
            "RSI": round(float(data.get("rsi") or 0), 1) if data.get("rsi") else np.nan,
            "1M %": round(ret_1m, 1) if pd.notna(ret_1m) else np.nan,
            "3M %": round(ret_3m, 1) if pd.notna(ret_3m) else np.nan,
            "52w Pos %": round(dist_52w, 0) if pd.notna(dist_52w) else np.nan,
            "Trend Score": trend_score,
            "News Score": news_score,
            "Long Score": long_score,
            "Verdict": verdict,
            "Entry ₹": plan["entry"],
            "Stop ₹": plan["stop"],
            "Target1 ₹": plan["target1"],
            "Target1 %": plan["target1_pct"],
            "Target2 ₹": plan["target2"],
            "Target2 %": plan["target2_pct"],
            "Risk %": plan["risk_pct"],
            "Hold": plan["hold"],
            "Why": " · ".join(triggers) or "No strong trigger yet",
            "Verdict Reason": verdict_reason,
        })
    long_rows.sort(key=lambda r: r["Long Score"], reverse=True)

    # --- Short-Term Swing: Trend Pullback (live twin of backtest v3) ---
    swing_rows = []
    for ticker in ticker_list:
        try:
            _sd = get_stock_full(ticker, include_details=False)
        except Exception:
            continue
        _hist = _sd.get("history") if isinstance(_sd, dict) else None
        if _hist is None:
            continue
        try:
            _sig = swing_pullback_signal(_hist)
        except Exception:
            _sig = None
        if not _sig:
            continue
        _net_rr = 2.5
        try:
            _ct = roundtrip_costs(side="BUY", entry=_sig["entry"], exit_price=_sig["target"], qty=1, product="CNC")
            _cs = roundtrip_costs(side="BUY", entry=_sig["entry"], exit_price=_sig["stop_loss"], qty=1, product="CNC")
            _nr = (_sig["target"] - _sig["entry"]) - _ct["total_cost"]
            _nri = (_sig["entry"] - _sig["stop_loss"]) + _cs["total_cost"]
            _net_rr = round(_nr / _nri, 2) if _nri > 0 else 0.0
        except Exception:
            pass
        # --- Backtest gate (PF>=1.20 with >=8 trades; small samples are noise) ---
        try:
            _pf, _pf_trades, _pf_net = swing_backtest_pf(ticker)
        except Exception:
            _pf, _pf_trades, _pf_net = None, 0, 0.0
        _fit = (_pf is not None and _pf >= 1.20 and _pf_trades >= 8)
        swing_rows.append({
            "Company": names.get(ticker) or _sd.get("name") or ticker,
            "Ticker": ticker,
            "Price (₹)": _sig["entry"],
            "Entry ₹": _sig["entry"],
            "Stop ₹": _sig["stop_loss"],
            "Target ₹": _sig["target"],
            "BE Level ₹": _sig["be_level"],
            "Risk %": round((_sig["entry"] - _sig["stop_loss"]) / _sig["entry"] * 100, 1) if _sig["entry"] else 0.0,
            "Net R:R": _net_rr,
            "ADX": _sig["adx"],
            "RSI": _sig["rsi"],
            "EMA20 ₹": _sig["ema20"],
            "Hold": "Up to 30 sessions (CNC)",
            "Hist PF (3y)": round(_pf, 2) if _pf is not None else np.nan,
            "Hist Trades": _pf_trades,
            "Status": "✅ ACTIVE BUY" if _fit else "⛔ Strategy Unfit (PF < 1.2)",
        })
    swing_rows.sort(key=lambda r: r.get("Net R:R") or 0, reverse=True)

    short_rows = []
    for r in mom_rows:
        price = float(r["Price"] or 0)
        vwap = float(r["VWAP"] or price)
        plan = _entry_plan(price, price * 0.01, vwap, None, "short")
        verdict, verdict_reason = _entry_verdict(
            int(r["Momentum Score"]), bool(r["Qualifies"]), r["Direction"],
            float(r["RSI (14)"] or 50), 0, "short",
        )
        short_rows.append({
            "Company": names.get(r["Ticker"]) or r["Ticker"],
            "Ticker": r["Ticker"],
            "Price (₹)": r["Price"],
            "Day %": r["Day %"],
            "VWAP": r["VWAP"],
            "Above VWAP": "Yes" if r["Above VWAP"] else "No",
            "Vol x": r["Vol Ratio"],
            "RSI": r["RSI (14)"],
            "Setup": r["Breakout"],
            "Direction": r["Direction"],
            "Score": r["Momentum Score"],
            "Qualifies": "✅" if r["Qualifies"] else "—",
            "Verdict": verdict,
            "Entry ₹": plan["entry"],
            "Stop ₹": plan["stop"],
            "Target1 ₹": plan["target1"],
            "Target1 %": plan["target1_pct"],
            "Target2 ₹": plan["target2"],
            "Target2 %": plan["target2_pct"],
            "Risk %": plan["risk_pct"],
            "Hold": plan["hold"],
            "Verdict Reason": verdict_reason,
        })
    return short_rows, long_rows[:40], swing_rows


def _recompute_portfolio_from_history():
    """Rebuild holdings + realized P&L from trade_history (chronological).

    A Sell whose matching Buy comes later in the (newest-first) history is
    tolerated as an opening short position instead of aborting the whole
    rebuild — this is exactly what happens when the user flips a Buy entry
    to Sell in the editor (the entry sits at its original chronological
    position, before/without a preceding Buy). The short position carries
    avg_cost = sell price so a later Buy closes it and books realized P&L.
    Real oversells of an existing long still error via apply_portfolio_trade.
    """
    holdings, realized_total = [], 0.0
    for entry in reversed(st.session_state.trade_history):
        updated, realized, error = apply_portfolio_trade(
            holdings, entry["Ticker"], entry.get("Company", entry["Ticker"]),
            int(entry["Quantity"]), float(entry["Price"]), entry["Side"],
        )
        if error and entry.get("Side") == "Sell":
            _held = next((h for h in holdings if h["ticker"] == entry["Ticker"]), None)
            if _held is None:
                # No position at all for this ticker at this point in the
                # replay -> opening short. (A partially-covered sell against
                # an existing long still errors above and is NOT tolerated.)
                updated = [dict(h) for h in holdings]
                updated.append({
                    "ticker": entry["Ticker"], "shares": -int(entry["Quantity"]),
                    "avg_cost": float(entry["Price"]), "asset_type": "Stock",
                    "name": entry.get("Company", entry["Ticker"]),
                })
                error, realized = "", 0.0
        if error:
            return None, None, f"Cannot rebuild portfolio: {error}"
        holdings, realized_total = updated, realized_total + realized
        entry["Realized P&L"] = realized
    # Drop orphaned opening shorts (flipped-Buy leftovers): a negative
    # holding in the portfolio table looks like a sold stock that never
    # settled. The Sell entry itself stays in history (and in the Sell
    # ledger below, flagged), it just stops polluting holdings.
    holdings = [h for h in holdings if int(h.get("shares", 0)) > 0]
    return holdings, realized_total, ""


def _apply_inline_qty_cost(ticker, new_shares, new_avg):
    """Inline row edit save: holding ke Shares + Average cost badlo.

    trade_history ke Buy entries ko proportionally scale karta hai taaki
    total cost (qty x avg) naya ho jaye aur chronological rebuild
    (_recompute_portfolio_from_history) sahi holding banaye. Agar Buy
    entries ka total qty naye target se kam hai, ek synthetic Buy entry
    difference ke liye add hoti hai (sabse recent Buy ke baad, taaki
    Sell ledger FIFO match na toote). Returns (ok, message)."""
    try:
        new_shares = int(new_shares)
        new_avg = float(new_avg)
    except (TypeError, ValueError):
        return False, "Qty/Cost sahi nahi hai."
    if new_shares <= 0 or new_avg <= 0:
        return False, "Qty aur Average cost zero se zyada hona chahiye."
    hist = st.session_state.trade_history
    holding = next((h for h in st.session_state.custom_holdings
                    if h.get("ticker") == ticker), None)
    if holding is None:
        return False, f"{ticker} holding nahi mili."
    old_shares = int(holding.get("shares", 0) or 0)
    old_cost_total = old_shares * float(holding.get("avg_cost") or 0)
    new_cost_total = new_shares * new_avg
    if new_shares == old_shares and abs(new_cost_total - old_cost_total) < 0.01:
        return True, "Koi change nahi."
    buy_idx = [i for i, e in enumerate(hist)
               if e.get("Ticker") == ticker and e.get("Side") == "Buy"]
    total_buy_qty = sum(int(hist[i].get("Quantity") or 0) for i in buy_idx)
    snapshot = [dict(e) for e in hist]
    if buy_idx and total_buy_qty > 0:
        factor_qty = new_shares / total_buy_qty
        factor_price = (new_cost_total / old_cost_total) if old_cost_total > 0 else 1.0
        remaining = new_shares
        for pos, i in enumerate(buy_idx):
            _q = int(hist[i].get("Quantity") or 0)
            _p = float(hist[i].get("Price") or 0)
            if pos == len(buy_idx) - 1:
                _new_q = remaining
            else:
                _new_q = max(0, min(remaining, int(round(_q * factor_qty))))
            remaining -= _new_q
            hist[i]["Quantity"] = int(_new_q)
            hist[i]["Price"] = round(_p * factor_price, 2) if _p > 0 else _p
        if remaining > 0:
            _last = hist[buy_idx[-1]]
            _synth = dict(_last)
            _synth["Quantity"] = int(remaining)
            _synth["Price"] = round(new_avg, 2)
            hist.insert(buy_idx[-1] + 1, _synth)
    elif new_shares > 0:
        hist.insert(0, {
            "Time": datetime.now().strftime("%Y-%m-%d %H:%M"), "Side": "Buy",
            "Ticker": ticker, "Quantity": int(new_shares),
            "Price": round(new_avg, 2),
            "Company": holding.get("name", ticker)})
    # Entries newer-first rakho (purana convention) phir chronological rebuild
    def _sortkey(e):
        return _parse_entry_time(e.get("Time")) or datetime.max
    st.session_state.trade_history = sorted(hist, key=_sortkey, reverse=True)
    _holdings, _realized, _error = _recompute_portfolio_from_history()
    if _error or _holdings is None:
        st.session_state.trade_history = snapshot
        return False, _error or "Rebuild fail — kuch save nahi hua."
    # Sirf isi ticker ki holding naye values par set karo (baki tickers rebuild se)
    _mine = next((h for h in _holdings if h.get("ticker") == ticker), None)
    if _mine is None:
        if new_shares > 0:
            st.session_state.trade_history = snapshot
            return False, "Rebuild ke baad holding gayab ho gayi — kuch save nahi hua."
    else:
        _mine["shares"] = int(new_shares)
        _mine["avg_cost"] = round(new_avg, 2)
    st.session_state.custom_holdings = _holdings
    st.session_state.realized_pnl = _realized
    try:
        persist_stock_profile()
    except (sqlite3.Error, OSError):
        return False, "Saved in this session, but could not be saved to account. Please retry."
    return True, f"✅ {ticker} updated: {new_shares} shares @ ₹{new_avg:,.2f}."



def _parse_entry_time(s):
    try:
        return datetime.strptime(str(s or ""), "%Y-%m-%d %H:%M")
    except (TypeError, ValueError):
        return None

def _book_sell_at_latest(ticker, qty, latest_price):
    """Sell Qty > 0 par Latest price (ya avg fallback) par sell book karo.
    Returns (ok, message). _close_position jaisa hi path."""
    holding = next((h for h in st.session_state.custom_holdings
                    if h.get("ticker") == ticker), None)
    if holding is None:
        return False, f"{ticker} holding nahi mili."
    qty = int(qty)
    if qty <= 0:
        return False, "Sell quantity zero se zyada hona chahiye."
    if qty > int(holding.get("shares", 0)):
        return False, f"Sell quantity ({qty}) exceeds held shares ({holding.get('shares')})."
    try:
        price = float(latest_price)
    except (TypeError, ValueError):
        price = 0.0
    if not price or (isinstance(price, float) and pd.isna(price)):
        price = float(holding.get("avg_cost") or 0.01)
    updated, realized, error = apply_portfolio_trade(
        st.session_state.custom_holdings, ticker,
        holding.get("name", ticker), qty, float(price), "Sell")
    if error:
        return False, error
    st.session_state.custom_holdings = updated
    st.session_state.realized_pnl = float(
        st.session_state.get("realized_pnl", 0.0)) + realized
    st.session_state.trade_history.insert(0, {
        "Time": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "Side": "Sell", "Ticker": ticker, "Quantity": qty,
        "Price": float(price), "Realized P&L": realized,
        "Company": holding.get("name", ""),
    })
    try:
        persist_stock_profile()
    except (sqlite3.Error, OSError):
        return False, "Sold in this session, but could not be saved. Please retry."
    return True, (f"✅ Sold {qty} × {ticker} @ ₹{float(price):,.2f} "
                  f"(realized ₹{realized:+,.2f}).")



@st.dialog("Sell Stock")
def _sell_stock_dialog():
    """Sell modal: sirf Quantity + Sell Price. pf_sell_ticker se holding
    uthata hai; Book sell par apply_portfolio_trade + history insert."""
    _tick = st.session_state.get("pf_sell_ticker")
    _hold = next((h for h in st.session_state.custom_holdings
                  if h.get("ticker") == _tick), None) if _tick else None
    if _hold is None or int(_hold.get("shares", 0)) <= 0:
        st.caption("No holding selected.")
        return
    st.markdown(
        f"**{_tick}** · held: {int(_hold['shares'])} shares · "
        f"avg cost ₹{float(_hold.get('avg_cost') or 0):,.2f}")
    _dq = st.number_input("Quantity", min_value=1,
                          max_value=int(_hold["shares"]),
                          value=int(_hold["shares"]), step=1,
                          key=f"pf_dlg_qty_{_tick}")
    _dp = st.number_input("Sell Price (₹)", min_value=0.01, step=0.05,
                          value=float(_hold.get("avg_cost") or 0.01),
                          key=f"pf_dlg_price_{_tick}")
    if st.button("💰 Book sell", key="pf_dlg_book", type="primary",
                 width="stretch"):
        _upd, _real, _err = apply_portfolio_trade(
            st.session_state.custom_holdings, _tick,
            _hold.get("name", _tick), int(_dq), float(_dp), "Sell")
        if _err:
            st.error(_err)
        else:
            st.session_state.custom_holdings = _upd
            st.session_state.realized_pnl = (
                float(st.session_state.get("realized_pnl", 0.0)) + _real)
            st.session_state.trade_history.insert(0, {
                "Time": datetime.now().strftime("%Y-%m-%d %H:%M"),
                "Side": "Sell", "Ticker": _tick,
                "Quantity": int(_dq), "Price": float(_dp),
                "Realized P&L": _real, "Company": _hold.get("name", ""),
            })
            try:
                persist_stock_profile()
            except (sqlite3.Error, OSError):
                st.error("Sold in this session, but could not be saved. Please retry.")
            else:
                st.session_state["pf_sell_ticker"] = None
                st.session_state.pop("pf_dlg_qty_" + _tick, None)
                st.session_state.pop("pf_dlg_price_" + _tick, None)
                st.session_state["_trade_flash"] = (
                    f"✅ Sold {int(_dq)} × {_tick} @ ₹{float(_dp):,.2f} "
                    f"(realized ₹{_real:+,.2f}).")
                st.rerun(scope="app")



def _sell_ledger_rows():
    """One row per Sell in trade_history (newest first), enriched FIFO-style:
    each Sell is matched against the oldest unmatched Buy lots of the same
    ticker that come earlier in time. Gives buy rate/date, realized P&L and
    holding days even for entries whose stored 'Realized P&L' is stale/0.
    Unmatched sells (flipped entries / opening shorts) are flagged."""
    history = st.session_state.get("trade_history") or []
    lots = {}  # ticker -> list of [qty_left, price, time_dt, time_str]
    _consumed_buys = set()  # history indices consumed by the later-buy fallback
    rows = []
    for _pos, entry in enumerate(reversed(history)):  # chronological replay
        _hist_idx = len(history) - 1 - _pos  # index in newest-first trade_history
        ticker = entry.get("Ticker", "")
        side = entry.get("Side", "")
        try:
            qty = int(entry.get("Quantity") or 0)
            price = float(entry.get("Price") or 0)
        except (TypeError, ValueError):
            continue
        if side == "Buy":
            lots.setdefault(ticker, []).append([qty, price, _parse_entry_time(entry.get("Time")), entry.get("Time", "")])
        elif side == "Sell":
            remaining, matched_qty, cost_sum, buy_time = qty, 0, 0.0, None
            queue = lots.setdefault(ticker, [])
            while remaining > 0 and queue:
                lot_qty, lot_price, lot_dt, lot_time = queue[0]
                take = min(remaining, lot_qty)
                cost_sum += take * lot_price
                matched_qty += take
                remaining -= take
                lot_qty -= take
                if lot_qty <= 0:
                    queue.pop(0)
                else:
                    queue[0][0] = lot_qty
                if buy_time is None:
                    buy_time = (lot_dt, lot_time)
            sell_dt = _parse_entry_time(entry.get("Time"))
            if matched_qty == 0 and sell_dt is not None:
                # Fallback (user repair case): the matching Buy sits AFTER
                # the sell in chronological replay (added later via Add
                # Matching Buy with a recent date). It is not in the queue
                # yet at this point, so scan the full history for the
                # nearest later Buy lot of this ticker and match against it
                # (marked consumed locally so it is never double-counted).
                _best = None
                for _hi, _he in enumerate(history):
                    if _he.get("Ticker") != ticker or _he.get("Side") != "Buy":
                        continue
                    if _hi in _consumed_buys:
                        continue
                    _bdt = _parse_entry_time(_he.get("Time"))
                    if _bdt is None or _bdt < sell_dt:
                        continue
                    if _best is None or _bdt < _best[0]:
                        _best = (_bdt, _hi)
                if _best is not None:
                    _he = history[_best[1]]
                    take = min(qty, int(_he.get("Quantity") or 0))
                    if take > 0:
                        cost_sum += take * float(_he.get("Price") or 0)
                        matched_qty += take
                        remaining -= take
                        _consumed_buys.add(_best[1])
                        buy_time = (_best[0], _he.get("Time", ""))
            hold_days = ""
            if (buy_time and buy_time[0] and sell_dt
                    and buy_time[0] <= sell_dt):
                hold_days = (sell_dt.date() - buy_time[0].date()).days
            if matched_qty > 0:
                buy_rate = cost_sum / matched_qty
                # Realized on the matched part; pro-rate if partially matched.
                realized = (price - buy_rate) * matched_qty
                matched_label = "✓ matched" if remaining == 0 else "⚠ partial"
            else:
                buy_rate, realized, matched_label = None, 0.0, "⚠ no matching Buy"
            rows.append({
                "Date": entry.get("Time", ""),
                "Company": entry.get("Company") or ticker,
                "Ticker": ticker,
                "Qty": qty,
                # Numeric NaN (formatter renders it as "—"; never the text "None").
                "Buy rate (₹)": (round(buy_rate, 2) if buy_rate is not None else np.nan),
                "Buy date": buy_time[1] if buy_time else "—",
                "Sell rate (₹)": price,
                "Realized P&L (₹)": round(realized, 2),
                "P&L %": (round((price - buy_rate) / buy_rate * 100, 2) if buy_rate else np.nan),
                "Hold (days)": hold_days,
                "Status": matched_label,
                "History Index": _hist_idx,
            })
    rows.reverse()  # newest first
    return rows


def _delete_ticker_holding(ticker):
    """Ek ticker ki saari entries (Buy+Sell) trade_history se hatao aur
    holdings/P&L dobara calculate karo. Row Delete button ke liye."""
    hist = st.session_state.trade_history
    before = len(hist)
    removed = [e for e in hist if e.get("Ticker") == ticker]
    if not removed:
        return False, f"{ticker} ki koi entry nahi mili."
    st.session_state.trade_history = [e for e in hist if e.get("Ticker") != ticker]
    holdings, realized, error = _recompute_portfolio_from_history()
    if error:
        st.session_state.trade_history = hist  # rollback
        return False, error + " Kuch bhi delete nahi hua."
    st.session_state.custom_holdings = holdings
    st.session_state.realized_pnl = realized
    try:
        persist_stock_profile()
    except (sqlite3.Error, OSError) as exc:
        print(f"Stock profile save error: {type(exc).__name__}")
        return False, "Deleted in this session, but could not be saved. Please retry."
    return True, (f"✅ Deleted {ticker} ({len(removed)} entries removed, "
                  f"holdings/P&L recalculated).")


def _delete_history_entry(hist_idx):
    """trade_history se ek entry (galti se bani Sell/Buy) hatao aur
    holdings/P&L dobara calculate karo. Galat sell undo karne ke liye."""
    hist = st.session_state.trade_history
    if hist_idx is None or not (0 <= int(hist_idx) < len(hist)):
        return False, "Entry not found (stale index) — refresh the page and try again."
    removed = hist.pop(int(hist_idx))
    holdings, realized, error = _recompute_portfolio_from_history()
    if error:
        hist.insert(int(hist_idx), removed)  # rollback
        return False, error + " The entry was not deleted."
    st.session_state.custom_holdings = holdings
    st.session_state.realized_pnl = realized
    try:
        persist_stock_profile()
    except (sqlite3.Error, OSError) as exc:
        print(f"Stock profile save error: {type(exc).__name__}")
        return False, "Deleted in this session, but could not be saved. Please retry."
    return True, (f"✅ Deleted {removed.get('Side','')} "
                  f"{removed.get('Quantity','')} × {removed.get('Ticker','')} "
                  f"@ ₹{float(removed.get('Price') or 0):,.2f}. "
                  f"Holdings/P&L dobara calculate ho gaye.")


def _apply_sell_edit(hist_idx, qty, price, when_str, company=""):
    """Inline-edit one Sell entry by its trade_history index, then rebuild
    holdings/P&L. Used by the Sell History data_editor so the user edits
    the row right in the table — no separate editor panel opens below.
    Returns (ok, message)."""
    hist = st.session_state.trade_history
    if hist_idx is None or not (0 <= int(hist_idx) < len(hist)):
        return False, "Sell entry not found (stale index) — refresh the page and try again."
    if int(qty) <= 0 or float(price) <= 0:
        return False, "Quantity and sell rate must both be greater than zero."
    if _parse_entry_time(when_str) is None:
        return False, "Invalid date — use YYYY-MM-DD HH:MM format."
    old = dict(hist[int(hist_idx)])
    hist[int(hist_idx)] = {**old, "Side": "Sell", "Quantity": int(qty),
                            "Price": float(price), "Time": when_str,
                            "Company": company or old.get("Company", "")}
    hist.sort(key=lambda e: _parse_entry_time(e.get("Time")) or datetime.min,
              reverse=True)
    holdings, realized, error = _recompute_portfolio_from_history()
    if error:
        # rollback: restore old entry and original order is good enough
        # (sort is stable enough for display; rebuild uses reversed order)
        hist[int(hist_idx)] = old if int(hist_idx) < len(hist) else old
        return False, error + " The row was left unchanged."
    st.session_state.custom_holdings = holdings
    st.session_state.realized_pnl = realized
    try:
        persist_stock_profile()
    except (sqlite3.Error, OSError) as exc:
        print(f"Stock profile save error: {type(exc).__name__}")
        return False, "The sell edit applied in this session but could not be saved — please save again."
    return True, f"✅ Sell row saved ({old.get('Ticker','')} @ ₹{float(price):,.2f})."


def _apply_sell_edits(changes):
    """Apply several inline Sell edits at once (from the Sell History
    data_editor). `changes` = list of dicts with keys hist_idx, qty, price,
    when, company. All-or-nothing: entries are mutated in place, history is
    re-sorted once, holdings/P&L recomputed once; on any error the original
    history list is restored. Returns (ok, message)."""
    hist = st.session_state.trade_history
    if not changes:
        return False, "No changes found — edit a cell first, then click Save."
    snapshot = [dict(e) for e in hist]
    for ch in changes:
        idx = int(ch["hist_idx"])
        if not (0 <= idx < len(snapshot)):
            return False, "Sell entry not found (stale index) — refresh the page and try again."
        if int(ch["qty"]) <= 0 or float(ch["price"]) <= 0:
            st.session_state.trade_history = snapshot
            return False, "Quantity and sell rate must both be greater than zero."
        if _parse_entry_time(ch["when"]) is None:
            st.session_state.trade_history = snapshot
            return False, f"Invalid date: '{ch['when']}' — use YYYY-MM-DD HH:MM format."
        hist[idx] = {**snapshot[idx], "Side": "Sell", "Quantity": int(ch["qty"]),
                     "Price": float(ch["price"]), "Time": ch["when"],
                     "Company": ch.get("company") or snapshot[idx].get("Company", "")}
    hist.sort(key=lambda e: _parse_entry_time(e.get("Time")) or datetime.min,
              reverse=True)
    holdings, realized, error = _recompute_portfolio_from_history()
    if error:
        st.session_state.trade_history = snapshot
        return False, error + " No rows were saved — everything was left unchanged."
    st.session_state.custom_holdings = holdings
    st.session_state.realized_pnl = realized
    try:
        persist_stock_profile()
    except (sqlite3.Error, OSError) as exc:
        print(f"Stock profile save error: {type(exc).__name__}")
        return False, "Edits applied in this session but could not be saved — please save again."
    return True, f"✅ {len(changes)} sell row(s) saved."


def _close_position(ticker, price):
    """Append a Sell entry that closes the full current holding of `ticker`
    at `price`. Returns (ok, message). Used by the editor's Close position
    button so closing never mutates an old Buy entry (which breaks the
    chronological replay)."""
    holding = next((h for h in st.session_state.custom_holdings
                    if h.get("ticker") == ticker), None)
    if holding is None or int(holding.get("shares", 0)) <= 0:
        return False, f"No open position in {ticker} to close."
    qty = int(holding["shares"])
    updated, realized, error = apply_portfolio_trade(
        st.session_state.custom_holdings, ticker,
        holding.get("name", ticker), qty, float(price), "Sell",
    )
    if error:
        return False, error
    st.session_state.custom_holdings = updated
    st.session_state.realized_pnl = float(st.session_state.get("realized_pnl", 0.0)) + realized
    st.session_state.trade_history.insert(0, {
        "Time": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "Side": "Sell", "Ticker": ticker, "Quantity": qty,
        "Price": float(price), "Realized P&L": realized,
        "Company": holding.get("name", ""),
    })
    try:
        persist_stock_profile()
    except (sqlite3.Error, OSError) as exc:
        print(f"Stock profile save error: {type(exc).__name__}")
        return False, "Closed in this session, but could not be saved. Please retry."
    return True, f"Closed {qty} × {ticker} @ ₹{float(price):,.2f} (realized ₹{realized:+,.2f})."


def _add_matching_buy(ticker, qty, price, date_str, company=""):
    """Insert a missing Buy entry into trade_history (chronological slot
    before its Sell) so an orphaned Sell gets matched in the ledger/rebuild.
    Returns (ok, message)."""
    hist = st.session_state.trade_history
    buy_dt = _parse_entry_time(date_str)
    if buy_dt is None:
        return False, "Invalid date format — use YYYY-MM-DD HH:MM."
    if int(qty) <= 0 or float(price) <= 0:
        return False, "Quantity and price must both be greater than zero."
    new_entry = {
        "Time": date_str, "Side": "Buy", "Ticker": ticker,
        "Quantity": int(qty), "Price": float(price),
        "Realized P&L": 0.0, "Company": company or ticker,
    }
    # Find the earliest Sell of this ticker at/after the buy date; insert the
    # Buy just older than it (history is newest-first).
    insert_at = len(hist)
    for i, e in enumerate(hist):
        if e.get("Ticker") == ticker and e.get("Side") == "Sell":
            sell_dt = _parse_entry_time(e.get("Time"))
            if sell_dt is not None and buy_dt <= sell_dt:
                insert_at = i + 1
                break
    hist.insert(insert_at, new_entry)
    holdings, realized, error = _recompute_portfolio_from_history()
    if error:
        del hist[insert_at]
        return False, error + " The Buy entry was not added."
    st.session_state.custom_holdings = holdings
    st.session_state.realized_pnl = realized
    try:
        persist_stock_profile()
    except (sqlite3.Error, OSError) as exc:
        print(f"Stock profile save error: {type(exc).__name__}")
        return False, "Buy added in this session but could not be saved — please save again."
    return True, (f"Buy added: {int(qty)} × {ticker} @ ₹{float(price):,.2f} on {date_str}. "
                  f"The matching Buy rate/P&L will now show in the Sell History.")


@st.fragment(run_every="300s")
def render_portfolio():
    holdings_df = portfolio_df(st.session_state.custom_holdings)
    if holdings_df.attrs.get("quote_warning"):
        st.warning(holdings_df.attrs["quote_warning"])
    if not holdings_df.empty:
        st.caption("Portfolio values refresh every 60 seconds while this page is open.")
    def _pos_green(v):
        try:
            num = float(v)
        except (TypeError, ValueError):
            return ""
        if pd.isna(num):
            return ""
        color = "#15803d" if num >= 0 else "#b91c1c"
        return f"color: {color}; font-weight: 600"

    # Metrics row is ALWAYS shown (even when every position is sold) so
    # Realized P&L never disappears after selling the last holding.
    _ledger_rows = _sell_ledger_rows()
    _ledger_realized = sum(r["Realized P&L (₹)"] for r in _ledger_rows)
    _shown_realized = float(st.session_state.get("realized_pnl", 0.0) or 0.0)
    if abs(_shown_realized) < 0.005 and _ledger_realized:
        _shown_realized = _ledger_realized
    # (Sirf neeche wali ek metrics row dikhti hai — upar wali duplicate
    # Realized P&L / Positions row hata di gayi hai.)
    if holdings_df.empty:
        st.info("No open positions yet. Search and record a Buy — "
                "stocks sold earlier will appear in Sell History below.")
    else:
        priced = holdings_df.dropna(subset=["Market value"])
        total_value = priced["Market value"].sum()
        unrealized = priced["Unrealized P&L"].sum()
        day_pnl = priced["Day P&L (₹)"].sum() if "Day P&L (₹)" in priced.columns else 0.0
        day_pnl_pct = (day_pnl / (total_value - day_pnl) * 100) if (total_value - day_pnl) else 0.0
        col1, col2, col3, col4, col5 = st.columns(5)
        col1.metric("Market value", f"₹{total_value:,.2f}")
        col2.metric("Unrealized P&L", f"₹{unrealized:,.2f}")
        col3.metric(
            "Today's P&L (Day)",
            f"{'▲' if day_pnl >= 0 else '▼'} ₹{day_pnl:+,.2f}",
            f"{day_pnl_pct:+.2f}% today",
            delta_color="normal" if day_pnl >= 0 else "inverse",
        )
        col4.metric("Realized P&L", f"₹{st.session_state.realized_pnl:,.2f}",
                    f"{len(_ledger_rows)} sell(s) booked")
        col5.metric("Positions", str(len(holdings_df)))

        def _pos_green(v):
            try:
                num = float(v)
            except (TypeError, ValueError):
                return ""
            if pd.isna(num):
                return ""
            color = "#15803d" if num >= 0 else "#b91c1c"
            return f"color: {color}; font-weight: 600"

        def _styled_highlight(s):
            # Styler.map may call this per-element (float) or per-Series
            if isinstance(s, (pd.Series, pd.Index)):
                return [_pos_green(v) for v in s]
            return _pos_green(s)

        # Compact font dono editors ke liye (canvas inherit karta hai)
        st.markdown(
            """
            <style>
            .st-key-pf_portfolio_editor,
            .st-key-pf_sell_excel_editor {
                font-size: 10px !important;
            }
            .st-key-pf_portfolio_editor [data-testid="stDataFrame"],
            .st-key-pf_sell_excel_editor [data-testid="stDataFrame"] {
                font-size: 10px !important;
            }
            .st-key-pf_portfolio_save_all button,
            .st-key-pf_sell_save_all button {
                min-height: 28px !important;
                padding: 2px 12px !important;
                font-size: 13px !important;
            }
            </style>
            """,
            unsafe_allow_html=True,
        )

        # Native st.data_editor table: saare 16 data columns + Sell Qty +
        # 🗑️ checkbox. Shares/Average cost double-click se inline edit,
        # Sell Qty > 0 = Latest price par sell, 🗑️ checked = delete.
        # Ek hi 💾 Save button (Sell History wala pattern) — koi external
        # box/dropdown nahi. width="stretch" = naya naam use_container_width
        # ka; height=500 se vertical scroll + sticky header milta hai.
        # Ticker (=Company naam ka code) aur Quantity in portfolio
        # (=Shares ki copy) duplicate the — display se hata diye, data
        # holdings_df me waise hi hai (save logic use karti hai).
        _pf_view = holdings_df.drop(
            columns=[c for c in ("Ticker", "Quantity in portfolio")
                     if c in holdings_df.columns]).copy()
        _pf_view["Sell Qty"] = 0
        _pf_view["🗑️"] = False
        _pf_key = "pf_portfolio_editor"
        _prev_pf_state = st.session_state.get(_pf_key) or {}
        _pf_edited_rows = (_prev_pf_state.get("edited_rows") or {}) if isinstance(_prev_pf_state, dict) else {}

        _pf_hdr, _pf_save = st.columns([6, 0.8], gap="small", vertical_alignment="bottom")
        with _pf_hdr:
            st.caption("Double-click Shares / Average cost to edit · Sell Qty > 0 = sell at Latest price · 🗑️ = delete row")
        _pf_save_clicked = False
        with _pf_save:
            if st.button("💾 Save", key="pf_portfolio_save_all", type="primary"):
                _pf_save_clicked = True

        _pf_enabled = ["Shares", "Average cost", "Sell Qty", "🗑️"]
        _pf_height = int(min(45 + 10 * 24, 45 + len(_pf_view) * 24))  # ~10 rows visible, baaki scroll
        _pf_edited = st.data_editor(
            _pf_view,
            width="stretch", height=_pf_height, hide_index=True,
            num_rows="fixed",
            disabled=[c for c in _pf_view.columns if c not in _pf_enabled],
            key=_pf_key,
            column_config={
                "Company": st.column_config.TextColumn("Company", width=150, help="Company — lambe naam par hover karo"),
                "Shares": st.column_config.NumberColumn("Shares", width=66, min_value=1, step=1, format="%d", help="Double-click to edit"),
                "Average cost": st.column_config.NumberColumn("Avg cost", width=96, min_value=0.01, step=0.05, format="₹%.2f", help="Average cost — double-click to edit"),
                "Invested amount": st.column_config.NumberColumn("Invested", width=92, format="₹%.2f"),
                "Latest price": st.column_config.NumberColumn("Latest", width=86, format="₹%.2f", help="Latest price"),
                "Day change %": st.column_config.NumberColumn("Day %", width=64, format="%+.2f%%"),
                "Week %": st.column_config.NumberColumn("Week %", width=64, format="%+.2f%%"),
                "Month %": st.column_config.NumberColumn("Month %", width=68, format="%+.2f%%"),
                "Day P&L (₹)": st.column_config.NumberColumn("Day P&L", width=92, format="₹%+.2f", help="Day P&L (₹)"),
                "Quote time": st.column_config.TextColumn("Quote time", width=118),
                "Market value": st.column_config.NumberColumn("Mkt value", width=94, format="₹%.2f", help="Market value"),
                "Unrealized P&L": st.column_config.NumberColumn("Unrealized", width=98, format="₹%+.2f", help="Unrealized P&L"),
                "Return %": st.column_config.NumberColumn("Return %", width=70, format="%+.2f%%"),
                "Technical view": st.column_config.TextColumn("Technical view", width=128),
                "Sell Qty": st.column_config.NumberColumn("Sell Qty", width=68, min_value=0, step=1, format="%d", help="> 0 = sell this many at Latest price"),
                "🗑️": st.column_config.CheckboxColumn("🗑️", width=46, help="Check = delete this holding row"),
            },
        )

        if _pf_save_clicked:
            _msgs = []
            _any = False
            for _rkey, _cells in ((_pf_edited_rows or {}).items() if isinstance(_pf_edited_rows, dict) else []):
                if not isinstance(_cells, dict) or not _cells:
                    continue
                _pos = int(_rkey)
                if not (0 <= _pos < len(_pf_view)):
                    continue
                _tick_s = str(holdings_df.iloc[_pos]["Ticker"])
                _new_row = _pf_edited.iloc[_pos]
                # 1) Delete checkbox sabse pehle (row gayab ho jayegi)
                if _cells.get("🗑️"):
                    _okd2, _msgd2 = _delete_ticker_holding(_tick_s)
                    _msgs.append(_msgd2 if _okd2 else f"⚠ {_msgd2}")
                    _any = True
                    continue
                # 2) Shares / Average cost inline edit
                if "Shares" in _cells or "Average cost" in _cells:
                    _ok_s, _msg_s = _apply_inline_qty_cost(
                        _tick_s, int(float(_new_row["Shares"])),
                        float(_new_row["Average cost"]))
                    _msgs.append(_msg_s if _ok_s else f"⚠ {_msg_s}")
                    _any = True
                # 3) Sell Qty > 0 -> Latest price par sell
                _sqty = _cells.get("Sell Qty")
                if _sqty is not None and int(float(_sqty)) > 0:
                    _ok_q, _msg_q = _book_sell_at_latest(
                        _tick_s, int(float(_sqty)),
                        holdings_df.iloc[_pos].get("Latest price"))
                    _msgs.append(_msg_q if _ok_q else f"⚠ {_msg_q}")
                    _any = True
            st.session_state.pop(_pf_key, None)
            st.session_state["editing_ticker"] = None
            st.session_state.pop("pf_del_ticker", None)
            st.session_state["_trade_flash"] = (
                " · ".join(_msgs) if _any else
                "No changes found — edit a cell or tick 🗑️ first, then Save.")
            st.rerun(scope="app")

    # ---- Sell History: har sell ka record (date/qty/rate/P&L/hold) ----
    # User asked for this explicitly: after selling, which stock was sold at
    # what rate/date and how much P&L was booked must stay visible so the
    # trading style can be tracked.
    st.markdown("#### 💰 Sell History — booked trades")
    if _ledger_rows:
        # Single table, single save path:
        #  • Cells are editable right in this grid (hover/click a cell).
        #  • The ONLY save control is the 💾 Save button in the Action
        #    column of that same row. No buttons below the table at all.
        # ButtonColumn clicks arrive as an "edited_rows" entry for the
        # Action column in widget state — we read the previous state BEFORE
        # rendering so the just-edited cell values are saved.
        # Edit/Save INSIDE this table only (no buttons below it):
        #  • Normal: every row shows ✏️ Edit in the Action column.
        #  • Click Edit -> only that row becomes editable in the grid below
        #    (compact single table) and its Action cell becomes 💾 Save.
        #  • Click 💾 Save (in-cell button) -> that row is saved. No Cancel,
        #    no separate form, no popup.
        # NOTE: do NOT touch pf_edit_ticker here — that is the Portfolio
        # holdings editor state; clearing it here instantly closed that
        # editor ("Portfolio Edit button not working").
        # Excel-jaisa inline editing (koi popup nahi): poori table yahin
        # editable hai — Date/Company/Qty/Sell rate cell par double-click
        # karke wahin likho, phir ek hi 💾 Save button dabao. (Grid ke
        # andar ButtonColumn ka click Streamlit me server tak pahunchta
        # hi nahi, isiliye Save grid ke bahar ek asli button hai.)
        _ledger_df = pd.DataFrame(_ledger_rows)
        _edit_cols = ["Date", "Company", "Qty", "Sell rate (₹)", "🗑️"]
        _view_df = _ledger_df.drop(columns=["History Index"]).copy()
        _view_df["🗑️"] = False
        _sell_widget_key = "pf_sell_excel_editor"
        _prev_sell_state = st.session_state.get(_sell_widget_key) or {}
        _edited_rows = (_prev_sell_state.get("edited_rows") or {}) if isinstance(_prev_sell_state, dict) else {}

        _hdr_col, _save_col = st.columns([6, 0.8], gap="small", vertical_alignment="bottom")
        with _hdr_col:
            st.caption("Double-click a cell to edit · Date / Company / Qty / Sell rate · tick 🗑️ to delete")
        _save_clicked = False
        with _save_col:
            if st.button("💾 Save", key="pf_sell_save_all", type="primary"):
                _save_clicked = True

        _sell_height = int(min(500, 45 + len(_view_df) * 24))
        _edited = st.data_editor(
            _view_df,
            width="stretch", height=_sell_height, hide_index=True,
            num_rows="fixed",
            disabled=[c for c in _view_df.columns if c not in _edit_cols],
            key=_sell_widget_key,
            column_config={
                "Date": st.column_config.TextColumn("Date", help="YYYY-MM-DD HH:MM"),
                "Sell rate (₹)": st.column_config.NumberColumn("Sell rate (₹)", format="₹%.2f"),
                "Qty": st.column_config.NumberColumn("Qty", format="%d"),
                "Buy rate (₹)": st.column_config.NumberColumn("Buy rate (₹)", format="₹%.2f"),
                "P&L %": st.column_config.NumberColumn("P&L %", format="%+.1f%%"),
                "🗑️": st.column_config.CheckboxColumn("🗑️", help="Check = delete this sell entry"),
            },
        )

        if _save_clicked:
            # 🗑️ checked rows pehle delete karo (indices stale na hon),
            # phir bachi hui cell edits apply karo.
            _del_msgs = []
            for _rkey, _cells in ((_edited_rows or {}).items() if isinstance(_edited_rows, dict) else []):
                if not isinstance(_cells, dict) or not _cells.get("🗑️"):
                    continue
                _pos = int(_rkey)
                if not (0 <= _pos < len(_ledger_df)):
                    continue
                _orig = _ledger_df.iloc[_pos]
                _okd3, _msgd3 = _delete_history_entry(int(_orig["History Index"]))
                _del_msgs.append(_msgd3 if _okd3 else f"⚠ {_msgd3}")
            if _del_msgs:
                st.session_state.pop(_sell_widget_key, None)
                st.session_state["_trade_flash"] = " · ".join(_del_msgs)
                st.rerun(scope="app")
            _changes = []
            for _rkey, _cells in ((_edited_rows or {}).items() if isinstance(_edited_rows, dict) else []):
                if not isinstance(_cells, dict) or not _cells:
                    continue
                _pos = int(_rkey)
                if not (0 <= _pos < len(_ledger_df)):
                    continue
                _orig = _ledger_df.iloc[_pos]
                _new = _edited.iloc[_pos]
                _changes.append({
                    "hist_idx": int(_orig["History Index"]),
                    "qty": int(float(_new["Qty"])),
                    "price": float(_new["Sell rate (₹)"]),
                    "when": str(_new["Date"]).strip(),
                    "company": str(_new["Company"]).strip(),
                })
            if _changes:
                _ok6, _msg6 = _apply_sell_edits(_changes)
            else:
                _ok6, _msg6 = False, "No changes found — edit a cell first, then Save."
            st.session_state.pop(_sell_widget_key, None)
            st.session_state["_trade_flash"] = _msg6 if _ok6 else f"⚠ {_msg6}"
            st.rerun(scope="app")

        # NOTE: purana "Remove a sell" dropdown hata diya — delete ab
        # table ke andar 🗑️ checkbox column se hota hai (upar Save par).
        st.caption(
            f"Total booked: **₹{_ledger_realized:+,.2f}** · {len(_ledger_rows)} sell(s)"
            + (" · ⚠ The 'no matching Buy' row lost its Buy entry — "
               "add the matching Buy from Holdings Edit to match its P&L."
               if any(r.get("Status") == "⚠ no matching Buy" for r in _ledger_rows) else "")
        )
    else:
        st.info("No sell records yet. When you sell a stock "
                "(via the trade form or Close position), it will appear here "
                "with date, quantity, rate and realized P&L.")
    if st.session_state.trade_history:
        with st.expander("Recent portfolio entries (sab Buy/Sell)"):
            st.dataframe(
                pd.DataFrame(st.session_state.trade_history),
                width="stretch",
                hide_index=True,
                alt="Recent manually recorded portfolio transactions",
            )



if selected_section == "Portfolio":
    st.subheader("Your portfolio")
    _flash = st.session_state.pop("_trade_flash", None)
    if _flash:
        st.success(_flash)
    render_portfolio()
    # NOTE: purana "_render_portfolio_ticker_editor()" (Edit entries box)
    # hata diya — Edit ab table ke andar inline hai (editing_ticker).

elif selected_section == "AI Trading Desk":
    render_ai_trading_desk(
        selected=selected,
        get_stock_full_fn=get_stock_full,
        apply_paper_trade_fn=apply_portfolio_trade,
        persist_profile_fn=persist_stock_profile,
    )

elif selected_section == "Settings":
    render_settings_page()

elif selected_section == "Opportunities":
    st.subheader("Opportunities — stocks that can move next")
    holdings_tickers = tuple(item["ticker"] for item in st.session_state.custom_holdings)
    watchlist_tickers = tuple(s.get("symbol", "") for s in st.session_state.personal_watchlist if s.get("symbol"))
    universe, opp_names = _opportunity_universe(holdings_tickers, watchlist_tickers)
    import disk_cache as _dc_opp
    _scan_key = "opportunities:" + ",".join(sorted(universe))
    if st.button("🔄 Rescan now", key="opportunities_refresh"):
        _opportunity_universe.clear()
        scan_opportunities.clear()
        get_stock_full.clear()
        _dc_opp.clear_prefix("scan:opportunities:")
        st.rerun()
    # Instant render: last completed scan snapshot from disk (survives
    # restarts); heavy live scan only on Rescan / first-ever visit.
    _snap = _dc_opp.get_scan(_scan_key)
    if _snap:
        short_rows, long_rows, swing_rows = _snap["short"], _snap["long"], _snap["swing"]
        st.caption(f"Cached scan · {_snap.get('at', '')}")
    else:
        with st.spinner("Scanning opportunities…"):
            short_rows, long_rows, swing_rows = scan_opportunities(universe, json.dumps(opp_names))
        try:
            _dc_opp.set_scan(_scan_key, {
                "short": short_rows, "long": long_rows, "swing": swing_rows,
                "at": datetime.now().strftime("%d %b %I:%M %p"),
            })
        except Exception:
            pass

    st.markdown("#### ⚡ Short-term — aaj ke breakout / volume setups")
    if short_rows:
        short_df = pd.DataFrame(short_rows)
        qualified = short_df[short_df["Qualifies"] == "✅"] if "Qualifies" in short_df else short_df
        shown_short = qualified if not qualified.empty else short_df
        st.dataframe(
            shown_short.style.format({
                "Price (₹)": "₹{:,.2f}", "Day %": "{:+.2f}%", "VWAP": "₹{:,.2f}",
                "Vol x": "{:.2f}x", "RSI": "{:.1f}",
                "Entry ₹": "₹{:,.2f}", "Stop ₹": "₹{:,.2f}",
                "Target1 ₹": "₹{:,.2f}", "Target1 %": "{:+.1f}%",
                "Target2 ₹": "₹{:,.2f}", "Target2 %": "{:+.1f}%",
                "Risk %": "{:.1f}%",
            }, na_rep="—"),
            width="stretch", hide_index=True,
            alt="Short-term momentum and volume breakout opportunities with entry plan",
        )
        st.caption(
            "✅ ENTRY NOW = volume-backed breakout, abhi entry banti hai · 👀 WAIT = dip/pullback par lo · "
            "⏳ WAIT = trigger ka wait · ⛔ AVOID = downtrend. "
            "Target1/2 = risk ke 2x/3x levels (stop-loss distance se). Hold: short = 1–3 sessions."
        )
    else:
        st.info("No short-term setup found yet (market closed or no volume spike). Please try again during market hours.")

    st.divider()
    st.markdown("#### 🌊 Short-Term Swing — Trend Pullback (backtested v3, CNC long-only)")
    st.caption(
        "Uptrend (Close > EMA200, EMA50 > EMA200) + ADX>22 with pullback within 2% of EMA20, "
        "RSI 40–58, bullish candle. SL = 1.5×ATR, Target = 2.5R, BE trail at +1.5R. "
        "These rules earned +₹26,945 / PF 1.101 in the walk-forward backtest (24 stocks, 3y, net of costs) — "
        "the edge is thin, so Net R:R is shown after charges + slippage. "
        "The backtest used a 5-day cooldown after SL hits; in live trading, recheck the previous SL if the same stock signals again. "
        "BACKTEST GATE: every signal shows that stock's 3-year walk-forward PF (cached 24h) — "
        "only stocks with PF ≥ 1.20 and ≥8 trades are ACTIVE BUY; others appear in a separate table with the 'Strategy Unfit' badge "
        "(small samples are noisy, hence the trade-count guard)."
    )
    if swing_rows:
        swing_df = pd.DataFrame(swing_rows)
        _fit_df = swing_df[swing_df["Status"].str.startswith("✅")] if "Status" in swing_df else swing_df
        _unfit_df = swing_df[~swing_df.index.isin(_fit_df.index)] if "Status" in swing_df else swing_df.iloc[0:0]
        _swing_fmt = {
            "Price (₹)": "₹{:,.2f}", "Entry ₹": "₹{:,.2f}", "Stop ₹": "₹{:,.2f}",
            "Target ₹": "₹{:,.2f}", "BE Level ₹": "₹{:,.2f}", "EMA20 ₹": "₹{:,.2f}",
            "Risk %": "{:.1f}%", "Net R:R": "{:.2f}:1", "ADX": "{:.1f}", "RSI": "{:.1f}",
            "Hist PF (3y)": "{:.2f}",
        }
        if not _fit_df.empty:
            st.markdown("**✅ ACTIVE BUY — Strategy Fit (PF ≥ 1.20, ≥8 trades)**")
            st.dataframe(
                _fit_df.style.format(_swing_fmt, na_rep="—"),
                width="stretch", hide_index=True,
                alt="Trend Pullback swing setups that pass the 3-year backtest profit-factor gate",
            )
        else:
            st.info("No stock passes the BACKTEST GATE yet (PF ≥ 1.20 ∧ ≥8 trades) — see unfit signals below; do not trade them.")
        if not _unfit_df.empty:
            st.markdown("**⛔ Strategy Unfit (PF < 1.2) — signal present, but no historical edge**")
            st.dataframe(
                _unfit_df.style.format(_swing_fmt, na_rep="—"),
                width="stretch", hide_index=True,
                alt="Trend Pullback signals whose 3-year backtest profit factor is below 1.2",
            )
    else:
        st.info("No Trend Pullback setup found yet — the uptrend + ADX>22 + EMA20 pullback combination is rare; checking daily is recommended.")

    st.divider()
    st.markdown("#### 🎯 Long-term — trend + news + 52-week high wale stocks")
    if long_rows:
        long_df = pd.DataFrame(long_rows)
        strong = long_df[long_df["Long Score"] >= 55]
        st.dataframe(
            (strong if not strong.empty else long_df).style.format({
                "Price (₹)": "₹{:,.2f}", "Day %": "{:+.2f}%", "RSI": "{:.1f}",
                "1M %": "{:+.1f}%", "3M %": "{:+.1f}%", "52w Pos %": "{:.0f}%",
                "News Score": "{:+d}",
                "Entry ₹": "₹{:,.2f}", "Stop ₹": "₹{:,.2f}",
                "Target1 ₹": "₹{:,.2f}", "Target1 %": "{:+.1f}%",
                "Target2 ₹": "₹{:,.2f}", "Target2 %": "{:+.1f}%",
                "Risk %": "{:.1f}%",
            }, na_rep="—"),
            width="stretch", hide_index=True,
            alt="Long-term trend, news and 52-week high opportunities with entry plan",
        )
        st.caption(
            "Long Score = trend indicators (55%) + news momentum + 1M run + 52w-high proximity. "
            "52w Pos 100% = the stock is at its yearly high. ✅ For ENTRY NOW picks, building a position "
            "now is reasonable (with stop-loss); 👀 WAIT picks are better on a dip. "
            "Hold: long = 2–8 weeks; booking half profit at Target1 is sensible."
        )
        # Open a pick directly in Company analysis
        pick_labels = {f"{r['Company']} ({r['Ticker']})": r["Ticker"] for r in long_rows}
        picked = st.selectbox("Stock", list(pick_labels), key="opp_pick")
        if st.button("Open in Company analysis", key="opp_open"):
            ticker_pick = pick_labels[picked]
            name_pick = next((r["Company"] for r in long_rows if r["Ticker"] == ticker_pick), ticker_pick)
            _wl_open_stock({"symbol": ticker_pick, "name": name_pick, "exch": "NSE" if ticker_pick.endswith(".NS") else "BSE"})
            st.rerun(scope="app")
    else:
        st.info("No data returned by the long-term scan. Please rescan after a while.")

    st.divider()
    st.markdown("#### 💼 My Holdings — Sell / Hold / Trim check")
    st.caption(
        "Exit check for your existing stocks: support break, bearish trend + negative news = "
        "consider EXIT; overbought + large profit = TRIM (book partial profit); otherwise HOLD."
    )
    if st.session_state.custom_holdings:
        exit_rows = []
        long_by_ticker = {r["Ticker"]: r for r in long_rows}
        for holding in st.session_state.custom_holdings:
            ticker_h = holding["ticker"]
            match = long_by_ticker.get(ticker_h)
            if match:
                news_s = int(match.get("News Score") or 0)
                fake_snap = {
                    "live": float(match.get("Price (₹)") or 0),
                    "support_20d": 0.0,
                    "rule_signal": str(match.get("Signal", "")),
                    "rsi": float(match.get("RSI") or 50) if pd.notna(match.get("RSI")) else 50.0,
                }
                # support not in long row: approximate with entry stop
                fake_snap["support_20d"] = float(match.get("Stop ₹") or 0)
            else:
                news_s = 0
                fake_snap = {"live": 0.0, "support_20d": 0.0, "rule_signal": "", "rsi": 50.0}
                try:
                    d = get_stock_full(ticker_h, include_details=False)
                    if not d.get("error"):
                        s = compute_technical_snapshot(d)
                        fake_snap = {
                            "live": float(d.get("live") or 0),
                            "support_20d": float(s.get("support_20d") or 0),
                            "rule_signal": str(d.get("signal", "")),
                            "rsi": float(d.get("rsi") or 50),
                        }
                except Exception:
                    pass
            verdict_h, reason_h = _exit_verdict(holding, fake_snap, news_s)
            live_h = fake_snap["live"]
            cost_h = float(holding.get("avg_cost") or 0)
            pnl_h = (live_h - cost_h) / cost_h * 100 if cost_h and live_h else np.nan
            exit_rows.append({
                "Company": holding.get("name") or ticker_h,
                "Ticker": ticker_h,
                "Shares": holding.get("shares", ""),
                "Avg Cost (₹)": round(cost_h, 2) if cost_h else np.nan,
                "Live (₹)": round(live_h, 2) if live_h else np.nan,
                "P&L %": round(pnl_h, 1) if pd.notna(pnl_h) else np.nan,
                "Decision": verdict_h,
                "Reason": reason_h,
            })
        exit_df = pd.DataFrame(exit_rows)
        st.dataframe(
            exit_df.style.format({
                "Avg Cost (₹)": "₹{:,.2f}", "Live (₹)": "₹{:,.2f}", "P&L %": "{:+.1f}%",
            }, na_rep="—"),
            width="stretch", hide_index=True,
            alt="Sell, trim or hold decision for each existing holding",
        )
    else:
        st.info("No holdings in the portfolio yet. See the ENTRY NOW picks above — they are your first candidates.")

elif selected_section == "Long-Term Value":
    st.subheader("🏦 Long-Term Value — quality stocks at a discount")
    st.caption(
        "Rules: ROE > 15% + Debt/Equity < 0.8 + positive earnings growth (yfinance fundamentals, "
        "can be incomplete/delayed), AND price 15–35% below 52-week high OR weekly below EMA50 with "
        "weekly RSI < 38 (oversold zone). Est Hold = MEDIAN trading days to +15% measured only from past "
        "ENTRY-TRIGGER events (same discount/oversold conditions, non-overlapping) in 5y history — "
        "not from random days. Stocks with <3 past events show 'Insufficient history'."
    )
    holdings_tickers_lt = tuple(item["ticker"] for item in st.session_state.custom_holdings)
    watchlist_tickers_lt = tuple(s.get("symbol", "") for s in st.session_state.personal_watchlist if s.get("symbol"))
    universe_lt, opp_names_lt = _opportunity_universe(holdings_tickers_lt, watchlist_tickers_lt)
    import disk_cache as _dc_lt
    _lt_key = "ltvalue:" + ",".join(sorted(universe_lt))
    if st.button("🔄 Rescan now", key="lt_value_refresh"):
        _opportunity_universe.clear()
        _dc_lt.clear_prefix("scan:ltvalue:")
        st.rerun()
    _lt_snap = _dc_lt.get_scan(_lt_key)
    if _lt_snap:
        lt_rows = _lt_snap["rows"]
        st.caption(f"Cached scan · {_lt_snap.get('at', '')}")
    else:
        with st.spinner("Scanning long-term value…"):
            lt_rows = long_term_value_scan(list(universe_lt), opp_names_lt)
        try:
            _dc_lt.set_scan(_lt_key, {
                "rows": lt_rows, "at": datetime.now().strftime("%d %b %I:%M %p"),
            })
        except Exception:
            pass
    if lt_rows:
        lt_df = pd.DataFrame(lt_rows)
        st.dataframe(
            lt_df.style.format({
                "Price (₹)": "₹{:,.2f}", "ROE %": "{:.1f}%", "Debt/Eq": "{:.2f}",
                "Earn Growth %": "{:+.1f}%", "Below 52w High %": "{:.1f}%",
                "Weekly RSI": "{:.1f}", "Est Hold (days)": "{:.0f}", "Past Events": "{:.0f}",
            }, na_rep="—"),
            width="stretch", hide_index=True,
            alt="Long-term value picks with ROE, leverage, earnings growth, discount to 52-week high and estimated holding time to +15%",
        )
        st.caption(
            "Sorted by fastest median time-to-+15% first. Fundamentals come from yfinance and can be "
            "incomplete or delayed — verify ROE/debt/earnings growth on NSE/BSE filings before investing. "
            "This is research support, not investment advice; long-term positions still need size discipline."
        )
        # Open a pick directly in Company analysis
        lt_pick_labels = {f"{r['Company']} ({r['Ticker']})": r["Ticker"] for r in lt_rows}
        lt_picked = st.selectbox("Stock", list(lt_pick_labels), key="lt_pick")
        if st.button("Open in Company analysis", key="lt_open"):
            lt_ticker_pick = lt_pick_labels[lt_picked]
            lt_name_pick = next((r["Company"] for r in lt_rows if r["Ticker"] == lt_ticker_pick), lt_ticker_pick)
            _wl_open_stock({"symbol": lt_ticker_pick, "name": lt_name_pick, "exch": "NSE" if lt_ticker_pick.endswith(".NS") else "BSE"})
            st.rerun(scope="app")
    else:
        st.info("No stock passes all three fundamental filters plus a discount/oversold zone yet. This list may fill up during a market correction — please rescan later.")

elif selected_section == "My watchlist":
    st.subheader("👀 My Watchlists")

    def _wl_save():
        _sync_personal_watchlist()
        try:
            persist_stock_profile()
        except (sqlite3.Error, OSError, RuntimeError) as exc:
            print(f"Stock profile save error: {type(exc).__name__}")
            st.error("Could not save your watchlist. Please retry.")
            return False
        return True

    _wl_names = list(st.session_state.watchlist_names) or list(WATCHLIST_DEFAULT_NAMES)
    while len(_wl_names) < WATCHLIST_COUNT:
        _wl_names.append(WATCHLIST_DEFAULT_NAMES[len(_wl_names)])
    _wl_names = _wl_names[:WATCHLIST_COUNT]
    st.session_state.watchlist_names = _wl_names
    for _n in _wl_names:
        st.session_state.watchlists.setdefault(_n, [])

    # --- One-time migration + exact dedupe guard ---
    # Purane top-expander `dynamic_discovery` tickers ko 7th Discovery list
    # me le aao (kabhi overwrite nahi), phir har list se exact duplicate
    # symbols hatao. Sirf tab save hoga jab asal me kuch badla ho.
    _wl_lists_changed = False
    _legacy_disc = list(st.session_state.get("dynamic_discovery") or [])
    if _legacy_disc:
        _disc_items = st.session_state.watchlists.get(DISCOVERY_WATCHLIST_NAME, [])
        _known = {i.get("symbol") for i in _disc_items if isinstance(i, dict)}
        for _sym in _legacy_disc:
            if not isinstance(_sym, str) or not _sym.strip():
                continue
            _clean_sym = _sym.strip().upper()
            if _clean_sym in _known:
                continue
            _disc_items.append({
                "symbol": _clean_sym,
                "name": _clean_sym.replace(".NS", "").replace(".BO", ""),
                "exch": "BSE" if _clean_sym.endswith(".BO") else "NSE",
            })
            _known.add(_clean_sym)
            _wl_lists_changed = True
    for _n in _wl_names:
        _before = st.session_state.watchlists.get(_n, [])
        _after = _dedupe_watchlist_items(_before)
        if len(_after) != len(_before):
            st.session_state.watchlists[_n] = _after
            _wl_lists_changed = True
    if _wl_lists_changed and _wl_save():
        st.session_state["dynamic_discovery"] = []

    _all_symbols = tuple(dict.fromkeys(
        s.get("symbol")
        for _n in _wl_names
        for s in st.session_state.watchlists.get(_n, [])
        if s.get("symbol")
    ))
    # Ek hi batch download: Day/Week/Month % + Pattern (EMA/RSI) sab isse.
    _wl_hist = {}
    if _all_symbols:
        try:
            _dl = yf.download(list(_all_symbols), period="3mo", interval="1d",
                              auto_adjust=False, progress=False, threads=True,
                              timeout=20, group_by="ticker")
            for _t in _all_symbols:
                try:
                    _h = None
                    if _dl is not None and not _dl.empty:
                        if isinstance(_dl.columns, pd.MultiIndex):
                            if _t in _dl.columns.get_level_values(0):
                                _h = _dl[_t]
                        elif len(_all_symbols) == 1:
                            _h = _dl
                        elif "Close" in _dl:
                            _h = _dl
                    _h = _h.dropna(subset=["Close"]) if _h is not None and not _h.empty else None
                    if _h is not None and len(_h) >= 25:
                        _wl_hist[_t] = _h
                except Exception:
                    continue
        except Exception:
            _dl = None
        # Batch me jo na mile (single/flaky ticker) — alag se fetch
        for _t in _all_symbols:
            if _t in _wl_hist:
                continue
            try:
                _h2 = yf.Ticker(_t).history(period="3mo", interval="1d", auto_adjust=False)
                _h2 = _h2.dropna(subset=["Close"]) if _h2 is not None and not _h2.empty else None
                if _h2 is not None and len(_h2) >= 25:
                    _wl_hist[_t] = _h2
            except Exception:
                continue
        if not _wl_hist:
            st.warning("Watchlist data unavailable.")

    def _wl_metrics(_stock):
        """(price, day%, week%, month%, pattern) — history se, warna None."""
        _sym = _stock.get("symbol", "")
        _h = _wl_hist.get(_sym)
        if _h is None:
            return (None, None, None, None, "—")
        _c = _h["Close"].astype(float)
        _live = float(_c.iloc[-1])
        def _pct(_n):
            return (_live / float(_c.iloc[-_n]) - 1) * 100 if len(_c) >= _n else None
        _ema50 = float(_c.ewm(span=50, adjust=False).mean().iloc[-1]) if len(_c) >= 50 else float(_c.mean())
        _ema200 = float(_c.ewm(span=200, adjust=False).mean().iloc[-1]) if len(_c) >= 200 else _ema50
        _d = _c.diff()
        _g = _d.clip(lower=0).rolling(14).mean()
        _l = (-_d.clip(upper=0)).rolling(14).mean()
        _rs = _g / _l.replace(0, np.nan)
        _rsi = float((100 - 100 / (1 + _rs)).iloc[-1]) if len(_c) >= 15 else 50.0
        if _live > _ema50 and _ema50 >= _ema200 and _rsi >= 55:
            _pat = "▲ Bullish"
        elif _live < _ema50 and _ema50 <= _ema200 and _rsi <= 45:
            _pat = "▼ Bearish"
        elif _rsi >= 75:
            _pat = "Overbought"
        elif _rsi <= 30:
            _pat = "Oversold"
        else:
            _pat = "→ Sideways"
        return (_live, _pct(2), _pct(6), _pct(22), _pat)

    def _wl_arrow(_v):
        if _v is None:
            return "—"
        return f"{'▲' if _v > 0 else '▼' if _v < 0 else '●'} {_v:+.2f}%"

    # --- Tab bar: har pill ke andar naam + chhota ✏️ (click = wahin edit) ---
    if "wl_active_idx" not in st.session_state:
        st.session_state.wl_active_idx = 0
    if not (0 <= st.session_state.wl_active_idx < len(_wl_names)):
        st.session_state.wl_active_idx = 0
    _bar = st.columns(len(_wl_names), gap="small", vertical_alignment="center")
    for _bi, _bn in enumerate(_wl_names):
        _cnt = len(st.session_state.watchlists.get(_bn, []))
        _is_active = _bi == st.session_state.wl_active_idx
        _is_editing = st.session_state.get("wl_edit_idx") == _bi
        with _bar[_bi]:
            with st.container(border=True):
                _name_col, _pen_col = st.columns([2.1, 1.1], gap="small", vertical_alignment="center")
                with _name_col:
                    if _is_editing:
                        st.text_input(
                            "Naya naam", value=_bn,
                            key=f"wl_rename_input_{_bi}",
                            label_visibility="collapsed",
                        )
                    elif st.button(
                        f"{_bn} ({_cnt})", key=f"wl_tab_{_bi}", width="stretch",
                        help=_bn,
                        type="primary" if _is_active else "secondary",
                    ):
                        st.session_state.wl_active_idx = _bi
                        st.session_state.wl_edit_idx = None
                        st.session_state.wl_del_pending = None
                        st.rerun()
                with _pen_col:
                    if _is_editing:
                        if st.button("✓", key=f"wl_rename_save_{_bi}"):
                            _nn = (st.session_state.get(f"wl_rename_input_{_bi}") or "").strip()
                            if _nn and _nn != _bn and _nn not in _wl_names:
                                st.session_state.watchlists[_nn] = st.session_state.watchlists.pop(_bn, [])
                                _wl_names[_bi] = _nn
                                st.session_state.watchlist_names = _wl_names
                                st.session_state.wl_edit_idx = None
                                if _wl_save():
                                    st.rerun()
                            elif _nn in _wl_names and _nn != _bn:
                                st.error("Name already in use.")
                        if st.button("✕", key=f"wl_rename_cancel_{_bi}"):
                            st.session_state.wl_edit_idx = None
                            st.rerun()
                    elif st.button("Edit", icon=":material/edit:", key=f"wl_pencil_{_bi}", width="stretch"):
                        st.session_state.wl_active_idx = _bi
                        st.session_state.wl_edit_idx = _bi
                        st.rerun()
    st.divider()
    _active_idx = st.session_state.wl_active_idx
    _wname = _wl_names[_active_idx]
    # Purani session keys saaf (radio wala purana state)
    st.session_state.pop("wl_active_tab", None)
    st.session_state.pop("wl_rename_open", None)
    if True:
        with st.container():
            _items = st.session_state.watchlists.get(_wname, [])

            # --- Active watchlist -> AI Desk (har tab par) ---
            _scan_syms = [i.get("symbol") for i in _items if isinstance(i, dict) and i.get("symbol")]
            if _scan_syms and st.button(
                f"Scan Active Watchlist in AI Desk ({_wname})",
                key="wl_scan_active_ai_desk",
                type="primary",
                icon=":material/smart_toy:",
                width="stretch",
            ):
                st.session_state["ai_desk_universe"] = list(dict.fromkeys(_scan_syms))
                st.session_state["wl_pending_section"] = "AI Trading Desk"
                st.rerun(scope="app")

            # --- Add stock (Portfolio "Find stocks" style, short) ---
            # --- Add stock (Portfolio "Find stocks" style, short) ---
            _find_col, _search_col = st.columns([1.15, 1.85], gap="small", vertical_alignment="bottom")
            with _find_col:
                st.markdown("**Add stock**")
                st.caption("Type at least 3 characters")
            with _search_col:
                _query = st.text_input(
                    "Company or ticker", key=f"wl_search_{_wname}",
                    placeholder="e.g. Reliance, TCS, INFY",
                    label_visibility="collapsed",
                )
            _found = []
            if _query and len(_query.strip()) >= 3:
                try:
                    _found = search_live(_query.strip())[:12]
                except Exception as exc:
                    st.warning(f"Search unavailable ({type(exc).__name__}).")
            _chosen = None
            if _found:
                _labels = {f"{f['name']} ({f['symbol']})": f for f in _found}
                _r_col, _add_col = st.columns([2.4, 0.8], gap="small", vertical_alignment="bottom")
                with _r_col:
                    _pick = st.selectbox("Result", list(_labels), key=f"wl_pick_{_wname}", label_visibility="collapsed")
                    _chosen = _labels.get(_pick)
                with _add_col:
                    if st.button("Add", key=f"wl_add_btn_{_wname}", disabled=_chosen is None, width="stretch"):
                        if all(i.get("symbol") != _chosen["symbol"] for i in _items):
                            _items.append(dict(_chosen))
                            if _wl_save():
                                st.success(f"{_chosen['symbol']} -> {_wname}")
                                st.rerun()
                        else:
                            st.info(f"{_chosen['symbol']} is already in this watchlist.")
            elif _query and len(_query.strip()) >= 3:
                st.caption("No NSE/BSE stock found.")

            # --- Filter + table ek hi bordered box me ---
            with st.container(border=True):
                _csv_rows = []
                for _i in _items:
                    _m = _wl_metrics(_i)
                    _csv_rows.append({
                        "Symbol": _i.get("symbol"), "Company": _i.get("name") or _i.get("symbol"),
                        "Price": _m[0], "Day %": _m[1], "Week %": _m[2],
                        "Month %": _m[3], "Pattern": _m[4],
                    })
                _csv_df = pd.DataFrame(_csv_rows)
                # --- Stock dropdown (filter) | Filter | Sort — ek line ---
                _f_drop, _f_mode, _f_sort, _f_dl = st.columns([1.5, 1.2, 1.2, 0.55], gap="small", vertical_alignment="bottom")
                _stock_opts = ["All"] + [i.get("symbol") for i in _items if i.get("symbol")]
                with _f_drop:
                    _f_pick = st.selectbox(
                        "Stock", _stock_opts, key=f"wl_filter_stock_{_wname}",
                        label_visibility="collapsed",
                    )
                _f_query = "" if _f_pick == "All" else _f_pick
                with _f_mode:
                    _f_filter = st.selectbox(
                        "Filter", ["All", "▲ Gainers (Day+)", "▼ Losers (Day−)", "▲ Bullish pattern"],
                        key=f"wl_filter_mode_{_wname}",
                        label_visibility="collapsed",
                    )
                with _f_sort:
                    _f_sort_by = st.selectbox(
                        "Sort", ["Day % (high→low)", "Week %", "Month %", "Price", "Name A–Z"],
                        key=f"wl_sort_{_wname}",
                        label_visibility="collapsed",
                    )

                with _f_dl:
                    st.download_button(
                        "↓ CSV", data=_csv_df.to_csv(index=False).encode("utf-8"),
                        file_name=f"{_wname.replace(' ', '_').lower()}.csv",
                        mime="text/csv", key=f"wl_csv_{_wname}", width="stretch",
                    )
                # --- Rows data + filter/sort (Table ya Cards dono isi par) ---
                if not _items:
                    st.info("No stocks yet.")
                    _rows = []
                else:
                    _rows = []
                    for _stock in _items:
                        _price, _day, _week, _month, _pat = _wl_metrics(_stock)
                        _rows.append({
                            "stock": _stock, "sym": _stock.get("symbol", ""),
                            "name": _stock.get("name") or _stock.get("symbol", ""),
                            "price": _price, "day": _day, "week": _week,
                            "month": _month, "pattern": _pat,
                        })
                    _fq = (_f_query or "").strip().lower()
                    if _fq:
                        _rows = [r for r in _rows if _fq in r["sym"].lower() or _fq in r["name"].lower()]
                    if _f_filter == "▲ Gainers (Day+)":
                        _rows = [r for r in _rows if r["day"] is not None and r["day"] > 0]
                    elif _f_filter == "▼ Losers (Day−)":
                        _rows = [r for r in _rows if r["day"] is not None and r["day"] < 0]
                    elif _f_filter == "▲ Bullish pattern":
                        _rows = [r for r in _rows if "Bullish" in r["pattern"]]
                    _sort_key = {
                        "Day % (high→low)": lambda r: (r["day"] is None, -(r["day"] or 0)),
                        "Week %": lambda r: (r["week"] is None, -(r["week"] or 0)),
                        "Month %": lambda r: (r["month"] is None, -(r["month"] or 0)),
                        "Price": lambda r: (r["price"] is None, -(r["price"] or 0)),
                        "Name A–Z": lambda r: r["name"].lower(),
                    }.get(_f_sort_by, lambda r: (r["day"] is None, -(r["day"] or 0)))
                    _rows.sort(key=_sort_key)
                    if _fq or _f_filter != "All":
                        st.caption(f"Showing {len(_rows)} of {len(_items)} (filtered)")

                # --- Compact dataframe (Portfolio jaisa) + Open button column + neeche Delete ---
                if _items and _rows:
                    _wl_df = pd.DataFrame([{
                        "Symbol": _r["sym"], "Company": _r["name"],
                        "Price (₹)": _r["price"], "Day %": _r["day"],
                        "Week %": _r["week"], "Month %": _r["month"],
                        "Pattern": _r["pattern"], "Open": "Open",
                    } for _r in _rows])
                    st.dataframe(
                        _wl_df.style.format({
                            "Price (₹)": "₹{:,.2f}",
                            "Day %": "{:+.2f}%", "Week %": "{:+.2f}%", "Month %": "{:+.2f}%",
                        }, na_rep="—"),
                        width="stretch", hide_index=True,
                        alt=f"{_wname} watchlist compact table",
                        column_config={"Open": st.column_config.ButtonColumn("Open", width="small")},
                        on_select="rerun",
                        selection_mode="single-row",
                        key=f"wl_table_{_wname}",
                    )
                    _wl_event = st.session_state.get(f"wl_table_{_wname}") or {}
                    _wl_sel = _wl_event.get("selection", {}).get("rows") if isinstance(_wl_event, dict) else None
                    if _wl_sel:
                        _sel_row = _rows[int(_wl_sel[0])]
                        _wl_open_stock(dict(_sel_row["stock"]))
                        st.rerun()

                    # --- Delete: chhota action row + confirm (galti se nahi katega) ---
                    _wl_syms = [r["sym"] for r in _rows]
                    _dw1, _dw2 = st.columns([3, 1], gap="small", vertical_alignment="bottom")
                    with _dw1:
                        _del_pick = st.selectbox(
                            "Remove stock", _wl_syms,
                            key=f"wl_del_pick_{_wname}",
                            label_visibility="collapsed",
                        )
                    _pending = st.session_state.get("wl_del_pending") == _del_pick
                    with _dw2:
                        if _pending:
                            _dy, _dn = st.columns(2, gap="small")
                            with _dy:
                                if st.button("Yes", key=f"wl_del_yes_{_del_pick}", type="primary", width="stretch"):
                                    _items[:] = [i for i in _items if i.get("symbol") != _del_pick]
                                    st.session_state.wl_del_pending = None
                                    if _wl_save():
                                        st.rerun(scope="app")
                            with _dn:
                                if st.button("No", key=f"wl_del_no_{_del_pick}", width="stretch"):
                                    st.session_state.wl_del_pending = None
                                    st.rerun(scope="app")
                        elif st.button("Delete", key=f"wl_del_btn_{_wname}", width="stretch"):
                            st.session_state.wl_del_pending = _del_pick
                            st.rerun(scope="app")
                    if _pending:
                        st.caption(f"Delete {_del_pick}?")
                elif _items and not _rows:
                    st.info("No stocks match the current filter.")

            # --- Bulk import: table ke neeche, collapsed (Discovery tab) ---
            if _active_idx == WATCHLIST_COUNT - 1:
                with st.expander("Bulk import — paste tickers / Chartink CSV", expanded=False):
                    _imp_file = st.file_uploader(
                        "Chartink CSV",
                        type=["csv", "txt"],
                        key="wl_import_file",
                        label_visibility="collapsed",
                    )
                    _imp_text = st.text_area(
                        "Paste tickers",
                        key="wl_import_text",
                        placeholder="RELIANCE.NS, DIXON.NS\nTCS, INFY...",
                        height=80,
                    )
                    if st.button("Import to  Discovery", key="wl_import_btn", type="primary"):
                        try:
                            from trading_agents import clean_ticker_symbol as _cts
                        except Exception:
                            _cts = lambda x: (str(x or "").strip().upper() + ".NS").replace(".NS.NS", ".NS") if x else ""

                        _raw_parts = []
                        if _imp_text:
                            _raw_parts.append(_imp_text)
                        if _imp_file is not None:
                            try:
                                _raw_parts.append(_imp_file.getvalue().decode("utf-8-sig", errors="ignore"))
                            except Exception:
                                pass

                        _candidate_tokens = []
                        _header_skip = {"symbol", "ticker", "scrip", "company", "name", "price", "close", "open", "high", "low"}
                        for _raw in _raw_parts:
                            if not _raw:
                                continue
                            _lines = [ln.strip() for ln in _raw.replace(";", ",").splitlines() if ln.strip()]
                            _sym_col = None
                            _is_header = False
                            if _lines:
                                _head = [h.strip().strip('"').lower() for h in _lines[0].split(",")]
                                for _ci, _h in enumerate(_head):
                                    if _h in {"symbol", "ticker", "scrip code", "scrip", "nse symbol", "bse symbol"}:
                                        _sym_col = _ci
                                        break
                                _is_header = any(h in _header_skip or "symbol" in h or "ticker" in h or "company" in h for h in _head)
                            for _li, _line in enumerate(_lines):
                                if _li == 0 and _is_header:
                                    continue
                                _cols = [c.strip() for c in _line.split(",")]
                                if _sym_col is not None and _sym_col < len(_cols):
                                    _candidate_tokens.append(_cols[_sym_col])
                                elif _is_header and _cols:
                                    _candidate_tokens.append(_cols[0])
                                else:
                                    _candidate_tokens.extend(_cols)

                        _existing = {i.get("symbol") for i in _items if isinstance(i, dict)}
                        _added, _invalid, _added_syms = [], [], set()
                        for _tok in _candidate_tokens:
                            if not _tok:
                                continue
                            _clean = _cts(_tok)
                            if not _clean or not re.fullmatch(r"[A-Z0-9&.\-]+", _clean) or _clean in {".NS", ".BO"}:
                                if _tok.strip() and _tok.strip().lower() not in _header_skip:
                                    _invalid.append(str(_tok).strip()[:40])
                                continue
                            if _clean in _existing or _clean in _added_syms:
                                continue
                            _added_syms.add(_clean)
                            _added.append({
                                "symbol": _clean,
                                "name": _clean.replace(".NS", "").replace(".BO", ""),
                                "exch": "BSE" if _clean.endswith(".BO") else "NSE",
                            })
                        if _added:
                            _items.extend(_added)
                            if _wl_save():
                                st.success(f"{len(_added)} tickers added to  Discovery.")
                                if _invalid:
                                    st.caption("Skipped invalid tokens: " + ", ".join(list(dict.fromkeys(_invalid))[:10]))
                                st.rerun(scope="app")
                        else:
                            st.warning("No new valid tickers found. Duplicates and invalid tokens were skipped.")
                            if _invalid:
                                st.caption("Invalid: " + ", ".join(list(dict.fromkeys(_invalid))[:10]))

elif selected_section == "Market leaders":
    st.subheader("Market leaders")
    render_market_cap_watchlists()

elif selected_section == "Company analysis":
    st.subheader("Candlestick chart and company fundamentals")
    available_tickers = list(dict.fromkeys(
        [item["ticker"] for item in st.session_state.custom_holdings]
        + ([selected["symbol"]] if selected else [])
    ))
    if not available_tickers:
        st.info("Pick a stock from the Portfolio page to inspect its chart and financials.")
    else:
        analysis_ticker = st.selectbox("Company", available_tickers, key="analysis_ticker")
        try:
            analysis = get_stock_full(analysis_ticker)
        except Exception as exc:
            analysis = {"error": f"Data request failed ({type(exc).__name__})."}
        if analysis.get("error"):
            st.error(analysis["error"])
        else:
            quote_col, signal_col, rsi_col = st.columns(3)
            quote_col.metric("Latest available price", f"₹{analysis['live']:,.2f}",
                             f"{analysis['pct']:+.2f}%")
            signal_col.metric("Technical summary", analysis["signal"])
            rsi_col.metric("14-day RSI", f"{analysis['rsi']:.1f}")
            st.caption(
                f"{analysis['name']} · {analysis['ticker']} · {analysis['sector']} · "
                f"{analysis['quote_label']} · {analysis['quote_timestamp']}"
            )
            st.markdown("#### Live intraday price movement")
            show_intraday_chart(analysis_ticker)
            chart_period = st.selectbox(
                "Candlestick range", ["1 month", "3 months", "6 months", "1 year", "2 years"],
                index=2, key="candle_period",
            )
            show_candlestick_chart(analysis, chart_period)
            st.markdown("#### What the indicators show")
            positive_col, negative_col = st.columns(2)
            with positive_col:
                st.markdown("**Positive technical observations**")
                if analysis["positives"]:
                    for observation in analysis["positives"]:
                        st.write(f"- {observation}")
                else:
                    st.write("No positive checks from the displayed indicators.")
            with negative_col:
                st.markdown("**Risk / negative technical observations**")
                if analysis["negatives"]:
                    for observation in analysis["negatives"]:
                        st.write(f"- {observation}")
                else:
                    st.write("No negative checks from the displayed indicators.")
            st.caption(
                "Signal rules summarize four historical indicators (50/200-day averages, "
                "MACD and RSI). They do not account for your finances, valuation, or risk tolerance."
            )
            st.markdown("#### Fundamentals and reported statements")
            show_statements(analysis)

elif selected_section == "Scenarios & IPOs":
    st.subheader("Short-term historical-volatility scenarios")
    st.caption(
        "Illustrative range only: today's price plus/minus one standard deviation of recent "
        "20-session returns, scaled to five sessions. It does not predict direction."
    )
    scenario_tickers = list(dict.fromkeys(
        ["^NSEI"]
        + [item["ticker"] for item in st.session_state.custom_holdings]
        + ([selected["symbol"]] if selected else [])
    ))
    if scenario_tickers:
        scenario_ticker = st.selectbox("Scenario ticker", scenario_tickers, key="scenario_ticker")
        try:
            scenario = get_stock_full(scenario_ticker)
        except Exception as exc:
            scenario = {"error": f"Data request failed ({type(exc).__name__})."}
        if scenario.get("error"):
            st.error(scenario["error"])
        else:
            returns = scenario["history"]["Close"].pct_change().dropna().tail(20)
            if len(returns) >= 5:
                move = float(returns.std()) * math.sqrt(5)
                low = scenario["live"] * (1 - move)
                high = scenario["live"] * (1 + move)
                low_col, base_col, high_col = st.columns(3)
                low_col.metric("Illustrative lower range", f"₹{low:,.2f}", f"{-move:.1%}")
                base_col.metric("Latest available price", f"₹{scenario['live']:,.2f}")
                high_col.metric("Illustrative upper range", f"₹{high:,.2f}", f"{move:.1%}")
                st.caption(
                    f"Based on {len(returns)} historical daily returns. Actual prices can move "
                    "outside this range, and past volatility does not predict future returns."
                )
            else:
                st.info("Not enough recent price history to calculate a scenario range.")
    else:
        st.info("Pick a stock on the Portfolio page to view a historical-volatility scenario.")

    st.divider()
    st.subheader("Upcoming & Open IPOs — with GMP")
    st.caption(
        "Live IPO table with grey-market premium (GMP) and expected listing price. "
        "GMP is an unofficial grey-market quote and changes frequently — verify dates, "
        "price bands and subscription details on NSE/BSE before acting."
    )
    try:
        ipo_frame = get_indian_ipos_with_gmp()
    except Exception as exc:
        ipo_frame = pd.DataFrame()
        st.warning(f"IPO data unavailable ({type(exc).__name__}); use the official exchange pages below.")
    if ipo_frame is not None and not ipo_frame.empty:
        today = date.today()

        def _ipo_day(cell):
            """Parse a '12-Dec' style cell to a date near today (handles the
            Dec->Jan year rollover, e.g. a late-Dec IPO seen in January)."""
            m = re.search(r"(\d{1,2})-([A-Za-z]{3})", str(cell or ""))
            if not m:
                return None
            try:
                d = datetime.strptime(m.group(0), "%d-%b").replace(year=today.year).date()
            except ValueError:
                return None
            if (d - today).days > 180:
                d = d.replace(year=today.year - 1)
            elif (today - d).days > 180:
                d = d.replace(year=today.year + 1)
            return d

        def _ipo_status(row):
            # Status comes from the actual dates: Open <= today <= Close is
            # OPEN. (The old check looked for a capital "O" inside the Open
            # cell, which never occurs in "10-Dec GMP: 83", so every open
            # IPO was wrongly shown as Upcoming.)
            open_d = _ipo_day(row.get("Open"))
            close_d = _ipo_day(row.get("Close"))
            if open_d and close_d:
                if today < open_d:
                    return "🔵 Upcoming"
                if today > close_d:
                    return "⚪ Closed"
                return "🟢 Open"
            if close_d and close_d < today:
                return "⚪ Closed"
            if open_d and open_d > today:
                return "🔵 Upcoming"
            return "🔵 Upcoming"

        ipo_frame = ipo_frame.assign(Status=ipo_frame.apply(_ipo_status, axis=1))
        status_filter = st.selectbox(
            "Show IPOs", ["All", "🟢 Open", "🔵 Upcoming", "⚪ Closed"], key="ipo_status_filter",
        )
        shown = ipo_frame if status_filter == "All" else ipo_frame[ipo_frame["Status"] == status_filter]
        fmt = {}
        for col in ("Issue Price (₹)", "GMP (₹)", "Expected Listing (₹)"):
            if col in shown.columns:
                fmt[col] = "₹{:,.2f}"
        if "GMP %" in shown.columns:
            fmt["GMP %"] = "{:+.1f}%"
        st.dataframe(
            shown.style.format(fmt, na_rep="—"),
            width="stretch", hide_index=True,
            alt="Upcoming and open Indian IPOs with grey market premium and expected listing price",
        )
        st.caption(
            "Expected Listing = Issue Price + GMP (unofficial grey-market estimate, "
            "not a guaranteed listing price). Source: InvestorGain live GMP report."
        )
    else:
        st.info("No IPO data returned right now. Try the Refresh button at the top, or check the official pages below.")
    st.markdown(
        "- [NSE issue information](https://www.nseindia.com/market-data/issue-information)\n"
        "- [BSE IPO notices](https://www.bseindia.com/markets/MarketInfo/DispNewNoticesCirculars.aspx?page=ipo)\n"
        "- [SEBI public issues](https://www.sebi.gov.in/)\n"
        "- [InvestorGain IPO GMP (source)](https://www.investorgain.com/report/ipo-gmp-live/331/)"
    )

elif selected_section == "News":
    # Market alerts first (NewsNow + Shock + sent-alerts log) so the user
    # sees live updates here even with the phone busy; company news below.
    render_news_alerts_section()
    st.divider()
    st.subheader("Company news and explainable technical signals")
    news_options = {}
    for item in st.session_state.custom_holdings:
        news_options[item["ticker"]] = item.get("name") or item["ticker"]
    if selected and selected.get("symbol"):
        news_options[selected["symbol"]] = selected.get("name") or selected["symbol"]
    for item in st.session_state.personal_watchlist:
        if item.get("symbol"):
            news_options.setdefault(item["symbol"], item.get("name") or item["symbol"])
    if not news_options:
        news_options = {"RELIANCE.NS": "Reliance Industries"}
        st.caption("No holdings yet — showing a default example. Add a stock on the Portfolio page to see its news.")
    news_ticker = st.selectbox("Company news", list(news_options), key="news_ticker")
    company_name = news_options.get(news_ticker, "")
    try:
        news_articles, news_note = get_company_news(news_ticker, company_name)
    except Exception as exc:
        news_articles, news_note = [], f"News unavailable ({type(exc).__name__})."
    try:
        news_data = get_stock_full(news_ticker, include_details=False)
    except Exception as exc:
        news_data = {"error": f"Data request failed ({type(exc).__name__})."}
    if not news_data.get("error"):
        st.metric("Technical summary", news_data["signal"])
    if news_note:
        st.caption(news_note)
    if news_articles:
        news_frame = pd.DataFrame(news_articles)
        news_frame["Headline context"] = news_frame["Title"].map(classify_headline)
        st.dataframe(
            news_frame, width="stretch", hide_index=True,
            column_config={"Link": st.column_config.LinkColumn("Article", display_text="Open")},
        )
    else:
        st.info(news_note or "No company headlines were returned.")


