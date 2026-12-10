import { classifyMarketNews } from "./classifier.js";

// Headless versions of market_news.py helpers (no Streamlit cache needed).

export const INDEX_TICKERS = {
  "NIFTY 50": "^NSEI",
  "SENSEX": "^BSESN",
  "NIFTY BANK": "^NSEBANK",
};

export const NEWS_QUERIES = [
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
];

// Yahoo chart API (the endpoint yfinance uses internally).
async function fetchYahooSnapshot(ticker) {
  const url = `https://query1.finance.yahoo.com/v8/finance/chart/${encodeURIComponent(ticker)}?range=5d&interval=5m`;
  const resp = await fetch(url, {
    headers: { "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36" },
  });
  if (!resp.ok) throw new Error(`Yahoo HTTP ${resp.status}`);
  const data = await resp.json();
  const result = data?.chart?.result?.[0];
  const closes = (result?.indicators?.quote?.[0]?.close || []).filter((v) => v != null);
  const timestamps = result?.timestamp || [];
  if (closes.length < 2 || timestamps.length < 2) return null;

  const latest = closes[closes.length - 1];
  // Previous close = last close of the previous trading day (matches the
  // Python version, which compares last intraday bar vs prior session).
  const dayOf = (ts) => new Date(ts * 1000).toISOString().slice(0, 10);
  const lastDay = dayOf(timestamps[timestamps.length - 1]);
  let prev = latest;
  for (let i = closes.length - 2; i >= 0; i--) {
    if (dayOf(timestamps[i]) !== lastDay) { prev = closes[i]; break; }
  }
  return { price: latest, change_pct: prev ? ((latest - prev) / prev) * 100 : 0 };
}

export async function fetchIndexSnapshots() {
  const entries = Object.entries(INDEX_TICKERS);
  const results = await Promise.allSettled(entries.map(([, t]) => fetchYahooSnapshot(t)));
  const snaps = {};
  results.forEach((r, i) => {
    if (r.status === "fulfilled" && r.value) snaps[entries[i][0]] = r.value;
  });
  return snaps;
}

// Port of alert_notifier.check_market_shock semantics.
export function checkMarketShock(snapshots, { crashPct = -1.2, spikePct = 1.2 } = {}) {
  let worstLabel = null, worstPct = 0, worstPrice = 0;
  for (const [label, snap] of Object.entries(snapshots || {})) {
    if (!snap) continue;
    const pct = Number(snap.change_pct);
    if (!Number.isFinite(pct)) continue;
    if (Math.abs(pct) > Math.abs(worstPct)) {
      worstLabel = label; worstPct = pct; worstPrice = Number(snap.price || 0);
    }
  }
  if (!worstLabel) return null;
  let kind = null;
  if (worstPct <= crashPct) kind = "CRASH";
  else if (worstPct >= spikePct) kind = "SURGE";
  else return null;
  const all = {};
  for (const [label, s] of Object.entries(snapshots || {})) {
    if (s) all[label] = [Math.round((Number(s.price) || 0) * 100) / 100, Math.round((Number(s.change_pct) || 0) * 100) / 100];
  }
  return {
    kind,
    index: worstLabel,
    change_pct: Math.round(worstPct * 100) / 100,
    price: Math.round(worstPrice * 100) / 100,
    all,
  };
}
