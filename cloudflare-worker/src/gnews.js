import { classifyMarketNews } from "./classifier.js";
import { NEWS_QUERIES } from "./news.js";

// ---------- Google News RSS (regex parse; Workers has no DOMParser) ----------

export function xmlDecode(s) {
  return (s || "")
    .replace(/&lt;/g, "<").replace(/&gt;/g, ">").replace(/&quot;/g, '"')
    .replace(/&apos;/g, "'").replace(/&#39;/g, "'")
    .replace(/&#x([0-9a-fA-F]+);/g, (_, h) => String.fromCodePoint(parseInt(h, 16)))
    .replace(/&#(\d+);/g, (_, d) => String.fromCodePoint(parseInt(d, 10)))
    .replace(/&amp;/g, "&");
}

function stripTags(s) {
  return xmlDecode((s || "").replace(/<[^>]*>/g, ""));
}

export async function fetchGoogleNews(query, limit = 15) {
  if (!query || !String(query).trim()) return [];
  const url = new URL("https://news.google.com/rss/search");
  url.searchParams.set("q", String(query).trim());
  url.searchParams.set("hl", "en-IN");
  url.searchParams.set("gl", "IN");
  url.searchParams.set("ceid", "IN:en");
  let text;
  try {
    const resp = await fetch(url.toString(), {
      headers: { "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36" },
    });
    if (!resp.ok) return [];
    text = await resp.text();
  } catch {
    return [];
  }
  const articles = [];
  const itemRe = /<item>([\s\S]*?)<\/item>/g;
  let m;
  while ((m = itemRe.exec(text)) && articles.length < limit) {
    const block = m[1];
    const getTag = (tag) => {
      const mm = block.match(new RegExp(`<${tag}>([\\s\\S]*?)</${tag}>`));
      return mm ? mm[1] : "";
    };
    let title = stripTags(getTag("title")).trim();
    const pubDateRaw = stripTags(getTag("pubDate")).trim();
    const link = stripTags(getTag("link")).trim();
    let publisher = "";
    const srcMatch = block.match(/<source[^>]*>([\s\S]*?)<\/source>/);
    if (srcMatch) publisher = stripTags(srcMatch[1]).trim();
    if (publisher && title.endsWith(` - ${publisher}`)) {
      title = title.slice(0, -(publisher.length + 3)).trim();
    }
    articles.push({
      Title: title || "News article",
      Publisher: publisher,
      Published: pubDateRaw,
      Link: link,
    });
  }
  return articles;
}

export async function fetchBreakingNews(limitPerQuery = 8) {
  const seen = new Set();
  const out = [];
  for (const q of NEWS_QUERIES) {
    const arts = await fetchGoogleNews(q, limitPerQuery);
    for (const art of arts) {
      const title = art.Title || "";
      const key = title.toLowerCase().replace(/[^a-z0-9 ]/g, "").slice(0, 80);
      if (!key || seen.has(key)) continue;
      seen.add(key);
      const cls = classifyMarketNews(title);
      if (!cls) continue;
      out.push({ ...art, ...cls });
    }
  }
  return out;
}
