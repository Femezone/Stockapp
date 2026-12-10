// Alert formatting + dispatch — ported from alert_notifier.py.
// Time formatting is IST (UTC+5:30), same as the Python version.

export function nowIST(date = new Date()) {
  return new Date(date.getTime() + 5.5 * 3600 * 1000);
}

export function fmtTime(d) {
  const p = (n) => String(n).padStart(2, "0");
  const months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"];
  return `${p(d.getUTCDate())} ${months[d.getUTCMonth()]} ${d.getUTCFullYear()}, ${p(d.getUTCHours())}:${p(d.getUTCMinutes())} IST`;
}

function fmtPct(n) {
  return n > 0 ? `+${n.toFixed(2)}` : n.toFixed(2);
}

export function formatMarketShockAlert(shock, headlines = []) {
  const kind = shock.kind || "MOVE";
  const emoji = kind === "CRASH" ? "🔴" : "🟢";
  const title = kind === "CRASH" ? "MARKET CRASH ALERT" : "MARKET SURGE ALERT";
  const lines = [
    `${emoji} ${title} | ${shock.index || ""} ${fmtPct(shock.change_pct)}%`,
    `Time: ${fmtTime(nowIST())}`,
    "",
    "Indices now:",
  ];
  for (const [label, [price, p2]] of Object.entries(shock.all || {})) {
    lines.push(`- ${label}: ${price.toLocaleString("en-IN")} (${fmtPct(p2)}%)`);
  }
  if (headlines && headlines.length) {
    lines.push("", "Top headlines:");
    for (const h of headlines.slice(0, 3)) lines.push(`- ${h}`);
  }
  lines.push("");
  lines.push(kind === "CRASH"
    ? "Decision hint: naya buy roko, existing holdings ke support/stop-loss check karo. Panic me sell bhi mat karo — pehle support aur news verify karo."
    : "Decision hint: momentum strong hai — sirf confirmed breakouts me hi entry socho, overextended stocks chase mat karo.");
  return lines.join("\n");
}

export function formatNewsAlert(classified, title, publisher = "") {
  const sentiment = classified.sentiment || "Neutral";
  const emoji = { Negative: "🔴", Positive: "🟢" }[sentiment] || "🟡";
  const lines = [
    `${emoji} BREAKING (${sentiment.toUpperCase()}) | ${classified.topic || "Market News"}`,
    `Time: ${fmtTime(nowIST())}`,
    "",
    `Khabar: ${title}`,
  ];
  if (publisher) lines.push(`Source: ${publisher}`);
  lines.push(
    "",
    `Asar (Impact): ${classified.impact || ""}`,
    `Action hint: ${classified.action || ""}`,
    "",
    "Note: ye rule-based early flag hai — khabar verify karke, chart/support dekh ke hi decision lo.",
  );
  return lines.join("\n");
}

export function formatPremarketBriefing(indices, breaking, topMovers = []) {
  const lines = [
    "🌅 PRE-MARKET BRIEFING — aaj market khulne se pehle",
    `Time: ${fmtTime(nowIST())}`,
    "",
    "Indices (kal ke close / aaj ke cues):",
  ];
  for (const [label, snap] of Object.entries(indices || {})) {
    if (snap) {
      const chg = snap.change_pct;
      lines.push(`- ${label}: ${Number(snap.price || 0).toLocaleString("en-IN")} (${chg != null ? fmtPct(chg) + "%" : "—"})`);
    } else {
      lines.push(`- ${label}: data unavailable`);
    }
  }
  lines.push("", "Badi khabrein (raat bhar ki):");
  let shown = 0;
  for (const item of (breaking || []).slice(0, 6)) {
    const sent = item.sentiment || "";
    const emoji = { Negative: "🔴", Positive: "🟢" }[sent] || "🟡";
    lines.push(`${emoji} [${item.topic || "News"}/${sent}] ${item.Title || ""} — ${item.Publisher || ""}`);
    shown++;
  }
  if (!shown) lines.push("- Koi badi market-moving khabar nahi mili.");
  if (topMovers && topMovers.length) {
    lines.push("", "Kal ke top movers (watchlist):");
    for (const row of topMovers.slice(0, 5)) {
      lines.push(`- ${row.Ticker || ""}: ${Number(row.Price || 0).toLocaleString("en-IN")} (${fmtPct(Number(row["Day %"] || 0))}%) — ${row.Setup || ""}`);
    }
  }
  lines.push("", "Plan: khabar wale sectors pehle check karo → support/VWAP dekho → tabhi entry/exit. Panic decision mat lo.");
  return lines.join("\n");
}
