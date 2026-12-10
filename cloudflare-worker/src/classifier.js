import { NEWS_TOPICS, STRONG_NEG, STRONG_POS } from "./topics.js";

// Port of alert_notifier.classify_market_news (Python). India-specific topics
// win over generic Fed matches: "Sensex crash amid RBI rate hike" is an RBI
// story, not a Fed story.
const PRIORITY_TOPICS = ["RBI / India Policy", "Govt Policy", "Threats & Probes"];

export function classifyMarketNews(title) {
  const text = (title || "").toLowerCase();
  if (!text) return null;

  let matchedTopic = null;
  let matchedKw = "";
  for (const topic of PRIORITY_TOPICS) {
    const kw = NEWS_TOPICS[topic].keywords.find((k) => text.includes(k));
    if (kw) { matchedTopic = topic; matchedKw = kw; break; }
  }
  if (!matchedTopic) {
    for (const [topic, rule] of Object.entries(NEWS_TOPICS)) {
      const kw = rule.keywords.find((k) => text.includes(k));
      if (kw) { matchedTopic = topic; matchedKw = kw; break; }
    }
  }
  if (!matchedTopic) return null;

  const rule = NEWS_TOPICS[matchedTopic];
  let negHits = [...STRONG_NEG].filter((w) => text.includes(w)).length;
  let posHits = [...STRONG_POS].filter((w) => text.includes(w)).length;

  if (matchedTopic === "Fed / US Rates" && (text.includes("hike") || text.includes("increase"))) {
    const tmp = posHits; posHits = negHits; negHits = tmp + 1;
  }
  if (matchedTopic === "Crude Oil") {
    // crude up = negative for India importers; crude down = positive
    const upWords = ["surge", "jump", "rally", "rise", "rises", "jumped", "spike", "above"];
    const downWords = ["fall", "falls", "drop", "drops", "decline", "crash", "eases"];
    if (upWords.some((w) => text.includes(w))) negHits += 1;
    else if (downWords.some((w) => text.includes(w))) posHits += 1;
  } else if (matchedTopic === "Threats & Probes") {
    if (!["cleared", "relief", "no fraud", "clean chit"].some((w) => text.includes(w))) negHits += 1;
  } else if (matchedTopic === "Govt Policy") {
    if (["approves", "approved", "subsidy", "relief", "boost", "cut"].some((w) => text.includes(w))) posHits += 1;
    else if (["ban", "tighten", "hike", "increase", "curb"].some((w) => text.includes(w))) negHits += 1;
  }

  let sentiment, impact;
  if (negHits > posHits) { sentiment = "Negative"; impact = rule.impact_neg; }
  else if (posHits > negHits) { sentiment = "Positive"; impact = rule.impact_pos; }
  else { sentiment = "Neutral"; impact = "Impact clear nahi — headline verify karke chart dekho."; }

  return {
    topic: matchedTopic, keyword: matchedKw, sentiment,
    impact, action: rule.action, strength: Math.abs(posHits - negHits),
  };
}
