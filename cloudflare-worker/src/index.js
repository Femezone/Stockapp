import {
  formatMarketShockAlert,
  formatNewsAlert,
  formatPremarketBriefing,
  nowIST,
  fmtTime,
} from "./alerts.js";
import { dispatchAlerts, configFromEnv } from "./dispatch.js";
import { fetchIndexSnapshots, checkMarketShock } from "./news.js";
import { fetchGoogleNews, fetchBreakingNews } from "./gnews.js";

// StockApp background alerts on Cloudflare (free plan, no server needed).
// Mirrors trading_autopilot.run_market_alerts: Shock + NewsNow + Pre-Market.
// Route this worker ONLY to a dedicated subdomain, e.g.
//   stockalerts.femezone.com/*
// never to femezone.com/* or www.femezone.com/* — your store stays untouched.

const STATE_KEY = "stockapp:alert-state";
const COOLDOWN_MS = 30 * 60 * 1000;

async function loadState(env) {
  const fallback = { alertLog: [], seenTitles: [], premarketLastSentDate: "", lastRunAt: "", lastSent: [] };
  if (!env.STATE) return fallback;
  try {
    const raw = await env.STATE.get(STATE_KEY);
    if (!raw) return fallback;
    return { ...fallback, ...JSON.parse(raw) };
  } catch {
    return fallback;
  }
}

async function saveState(env, state) {
  if (!env.STATE) return;
  try {
    await env.STATE.put(STATE_KEY, JSON.stringify(state));
  } catch (e) {
    console.log("KV save failed:", e?.message || e);
  }
}

// Same rule as alert_notifier.should_send_alert (ticker+action within cooldown).
function shouldSend(alertLog, ticker, action) {
  const cutoff = Date.now() - COOLDOWN_MS;
  return !alertLog.some((e) => {
    if (e.ticker !== ticker || e.action !== action) return false;
    const t = Date.parse(e.timestamp_iso || "");
    return Number.isFinite(t) && t >= cutoff;
  });
}

async function sendAndRecord(env, config, text, kindLabel, state) {
  const res = await dispatchAlerts(text, config);
  const ok = res.filter((r) => r.ok);
  console.log(`[${kindLabel}] dispatched:`, JSON.stringify(res));
  state.lastSent.push({
    kind: kindLabel,
    at: new Date().toISOString(),
    ok: ok.length > 0,
    channels: ok.map((r) => r.channel),
  });
  state.lastSent = state.lastSent.slice(-20);
  return res;
}

export async function runCycle(env) {
  const config = configFromEnv(env);
  const hasTelegram = !!(config.telegram_bot_token && config.telegram_chat_id);
  const hasWhatsApp = !!(config.whatsapp_to && (config.twilio_account_sid || config.meta_access_token));
  if (!hasTelegram && !hasWhatsApp) {
    console.log("No Telegram/WhatsApp secrets configured, skipping.");
    return { sent: 0, reason: "no-channel" };
  }

  const state = await loadState(env);
  state.lastRunAt = new Date().toISOString();
  let sent = 0;

  const snaps = await fetchIndexSnapshots();
  let breaking = [];

  // --- 1) Market Shock (crash/surge) ---
  const shock = checkMarketShock(snaps, { crashPct: -1.2, spikePct: 1.2 });
  if (shock) {
    const actionKey = `SHOCK_${shock.kind}`;
    if (shouldSend(state.alertLog, "MARKET", actionKey)) {
      let headlines = [];
      try {
        const bf = await fetchBreakingNews(3);
        headlines = bf.slice(0, 3).map((a) => String(a.Title || "").slice(0, 120));
      } catch { headlines = []; }
      breaking = breaking.length ? breaking : [];
      const text = formatMarketShockAlert(shock, headlines);
      await sendAndRecord(env, config, text, `Market ${shock.kind}`, state);
      state.alertLog.push({ ticker: "MARKET", action: actionKey, timestamp_iso: new Date().toISOString() });
      sent++;
    }
  }

  // --- 2) NewsNow breaking news ---
  try {
    breaking = await fetchBreakingNews(8);
  } catch (e) {
    console.log("NewsNow scan failed:", e?.message || e);
    breaking = [];
  }
  if (breaking.length) {
    const seenSet = new Set(state.seenTitles || []);
    const newItems = breaking.filter((it) => !seenSet.has(it.Title || ""));
    for (const item of newItems.slice(0, 2)) {
      const sentiment = item.sentiment || "Neutral";
      if (sentiment === "Neutral") continue;
      const actionKey = `NEWS_${item.topic || "MARKET"}_${sentiment.toUpperCase()}`;
      if (!shouldSend(state.alertLog, "MARKET", actionKey)) continue;
      const classified = {
        topic: item.topic || "Market News",
        sentiment,
        impact: item.impact || "",
        action: item.action || "",
      };
      const text = formatNewsAlert(classified, item.Title || "", item.Publisher || "");
      await sendAndRecord(env, config, text, `NewsNow ${item.topic || ""}`, state);
      state.alertLog.push({ ticker: "MARKET", action: actionKey, timestamp_iso: new Date().toISOString() });
      sent++;
    }
    const merged = [...new Set([...breaking.map((a) => a.Title || ""), ...(state.seenTitles || [])])].slice(0, 200);
    state.seenTitles = merged;
  }

  // --- 3) Pre-market briefing (08:30-09:15 IST, once/day) ---
  const now = nowIST();
  const todayKey = now.toISOString().slice(0, 10);
  const day = now.getUTCDay();
  const mins = now.getUTCHours() * 60 + now.getUTCMinutes();
  const inPremarket = day >= 1 && day <= 5 && mins >= 8 * 60 + 30 && mins < 9 * 60 + 15;
  if (inPremarket && state.premarketLastSentDate !== todayKey) {
    if (!breaking.length) {
      try { breaking = await fetchBreakingNews(8); } catch { breaking = []; }
    }
    const text = formatPremarketBriefing(snaps, breaking);
    await sendAndRecord(env, config, text, "Pre-Market Briefing", state);
    state.alertLog.push({ ticker: "MARKET", action: "PREMARKET_BRIEFING", timestamp_iso: new Date().toISOString() });
    state.premarketLastSentDate = todayKey;
    sent++;
  }

  // Trim old log entries (keep last 7 days)
  const cutoff = Date.now() - 7 * 24 * 3600 * 1000;
  state.alertLog = state.alertLog.filter((e) => (Date.parse(e.timestamp_iso || "") || 0) >= cutoff);
  await saveState(env, state);
  return { sent };
}

// Small status page so you can see at a glance when the last alert went out.
// NOTE: fmtTime() expects an IST-shifted date (nowIST()); state timestamps
// are stored as UTC ISO strings, so they must go through nowIST() first --
// otherwise the page shows times 5.5h behind (UTC shown as IST).
function statusPage(state) {
  const rows = (state.lastSent || []).slice().reverse().map((e) => {
    const at = e.at ? fmtTime(nowIST(new Date(e.at))) : "";
    return `<tr><td>${at}</td><td>${e.kind || ""}</td><td>${e.ok ? "✅" : "❌"} ${(e.channels || []).join(", ")}</td></tr>`;
  }).join("");
  return `<!doctype html><html><head><meta charset="utf-8"><title>Stock Alerts — status</title>
<style>body{font-family:system-ui,sans-serif;margin:2rem;color:#1e293b}table{border-collapse:collapse}td,th{border:1px solid #e2e8f0;padding:.4rem .8rem}</style>
</head><body><h2>📊 Stock Alerts (Cloudflare)</h2>
<p>Last check: <b>${state.lastRunAt ? fmtTime(nowIST(new Date(state.lastRunAt))) : "—"}</b> · Pre-market last sent: <b>${state.premarketLastSentDate || "—"}</b></p>
<table><tr><th>Time</th><th>Kind</th><th>Delivered</th></tr>${rows || '<tr><td colspan="3">No alerts sent yet.</td></tr>'}</table>
<p style="color:#64748b">Cron: every 5 min, Mon–Fri 08:30–15:30 IST. Shock + NewsNow + Pre-Market briefing.</p>
</body></html>`;
}

export default {
  async scheduled(controller, env, ctx) {
    ctx.waitUntil(
      runCycle(env)
        .then((r) => console.log("cycle done:", JSON.stringify(r)))
        .catch((e) => console.log("cycle error:", e?.stack || e)),
    );
  },

  async fetch(request, env) {
    const url = new URL(request.url);
    const config = configFromEnv(env);

    if (url.pathname === "/health") {
      return Response.json({ ok: true, telegramConfigured: !!config.telegram_bot_token });
    }

    if (url.pathname === "/run-test" || url.pathname === "/__run") {
      // Manual trigger (JWT-less: keep this route's existence quiet, or
      // disable by removing it after first test). Sends only if a shock/news
      // trigger actually fires; used to verify deployment end-to-end.
      const r = await runCycle(env);
      return Response.json({ ok: true, ...r });
    }

    const state = await loadState(env);
    return new Response(statusPage(state), {
      headers: { "Content-Type": "text/html; charset=utf-8" },
    });
  },
};

// Re-export for local node tests (wrangler ignores unused exports).
export { fetchGoogleNews };

