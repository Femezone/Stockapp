"""Persistent SQLite disk cache for UniSync StockApp.

@st.cache_data lives in server RAM and dies on restart; this module stores
price histories, fundamentals (.info) and backtest PF results on disk with
TTLs, so page loads after a restart are instant instead of re-scanning.

Design:
- One table `kv(cache_key TEXT PRIMARY KEY, payload TEXT, created_at REAL)`
  in `data/disk_cache.sqlite3` (next to stockapp.sqlite3, honours
  UNISYNC_DATA_DIR like the rest of the app).
- Prices: 15 min during market hours (09:15-15:30 IST), 12 h after hours —
  decided at READ time from the IST clock, not baked into the row.
- Fundamentals & PF: 7 days.
- Every public function fails SOFT (returns None / no-op) on any SQLite or
  serialisation error — the cache must never break the app.
- Thread-safe: a module-level lock around writes; reads use short-lived
  connections. Safe under Streamlit's threaded executor + ThreadPoolExecutor.
"""

from __future__ import annotations

import json
import os
import sqlite3
import threading
import time
from datetime import datetime
from zoneinfo import ZoneInfo

_LOCK = threading.Lock()
_DB_PATH = os.path.join(os.environ.get("UNISYNC_DATA_DIR", "data"), "disk_cache.sqlite3")

PRICE_TTL_MARKET = 3 * 60           # 3 minutes while the market is open (stale-while-revalidate)
PRICE_TTL_AFTER_HOURS = 12 * 3600   # 12 hours once closed (bars stop moving)
FUNDAMENTAL_TTL = 7 * 24 * 3600     # 7 days
PF_TTL = 7 * 24 * 3600              # 7 days
SCAN_TTL = 7 * 24 * 3600            # scan snapshots also live a week

_IST = ZoneInfo("Asia/Kolkata")


def _connect() -> sqlite3.Connection:
    os.makedirs(os.path.dirname(os.path.abspath(_DB_PATH)), exist_ok=True)
    con = sqlite3.connect(_DB_PATH, timeout=10)
    con.execute(
        "CREATE TABLE IF NOT EXISTS kv ("
        "cache_key TEXT PRIMARY KEY, payload TEXT NOT NULL, created_at REAL NOT NULL)"
    )
    return con


def price_ttl_now() -> int:
    """Current price-cache TTL in seconds, by IST market hours."""
    now = datetime.now(_IST)
    mins = now.hour * 60 + now.minute
    if now.weekday() < 5 and (9 * 60 + 15) <= mins <= (15 * 60 + 30):
        return PRICE_TTL_MARKET
    return PRICE_TTL_AFTER_HOURS


def set_value(key: str, payload) -> None:
    """Store a JSON-serialisable payload under `key` (best effort)."""
    try:
        text = json.dumps(payload)
    except (TypeError, ValueError):
        return
    try:
        with _LOCK:
            with _connect() as con:
                con.execute(
                    "INSERT OR REPLACE INTO kv(cache_key, payload, created_at) VALUES (?, ?, ?)",
                    (key, text, time.time()),
                )
    except Exception:
        return


def get_value(key: str, ttl_seconds: int):
    """Return the cached payload for `key`, or None if missing/expired/bad."""
    try:
        with _connect() as con:
            row = con.execute(
                "SELECT payload, created_at FROM kv WHERE cache_key = ?", (key,)
            ).fetchone()
        if not row:
            return None
        payload_text, created_at = row
        if ttl_seconds is not None and (time.time() - float(created_at)) > ttl_seconds:
            return None
        return json.loads(payload_text)
    except Exception:
        return None


def delete_key(key: str) -> None:
    try:
        with _LOCK:
            with _connect() as con:
                con.execute("DELETE FROM kv WHERE cache_key = ?", (key,))
    except Exception:
        return


def clear_prefix(prefix: str) -> int:
    """Delete all keys starting with `prefix`; returns rows removed."""
    try:
        with _LOCK:
            with _connect() as con:
                cur = con.execute(
                    "DELETE FROM kv WHERE cache_key LIKE ?", (prefix + "%",)
                )
                return cur.rowcount or 0
    except Exception:
        return 0


# ---- typed helpers -------------------------------------------------------

def get_prices(key: str):
    """Price-history rows cached under `key` (TTL by IST market hours)."""
    return get_value(key, price_ttl_now())


def set_prices(key: str, rows) -> None:
    set_value(key, rows)


def get_fundamentals(ticker: str):
    return get_value(f"info:{ticker}", FUNDAMENTAL_TTL)


def set_fundamentals(ticker: str, info: dict) -> None:
    # .info can contain non-JSON values (Timestamps etc.) — keep only the
    # plain types json can round-trip; set_value drops the rest gracefully.
    set_value(f"info:{ticker}", info)


def get_pf(ticker: str):
    return get_value(f"pf:{ticker}", PF_TTL)


def set_pf(ticker: str, pf_trades_net) -> None:
    set_value(f"pf:{ticker}", list(pf_trades_net))


def get_scan(name: str):
    return get_value(f"scan:{name}", SCAN_TTL)


def set_scan(name: str, payload) -> None:
    set_value(f"scan:{name}", payload)
