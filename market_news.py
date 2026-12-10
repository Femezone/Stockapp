"""Market news fetching helpers used by both stockapp.py and ai_desk_ui.py.

Kept in a separate module on purpose: ai_desk_ui fragments must NOT do
``from stockapp import ...`` because stockapp.py is the Streamlit main
script — importing it re-executes the whole UI (page config, snapshot
strip, Refresh button, ...) a second time inside the fragment run, which
crashes with duplicate widget key/ID errors.
"""

import re
import xml.etree.ElementTree as ET

import requests
import streamlit as st


@st.cache_data(ttl=900, show_spinner=False)
def fetch_google_news(query, limit=15):
    """Fallback news source: Google News RSS (Yahoo news is down in yfinance 1.7)."""
    if not query or not str(query).strip():
        return []
    try:
        resp = requests.get(
            "https://news.google.com/rss/search",
            params={"q": str(query).strip(), "hl": "en-IN", "gl": "IN", "ceid": "IN:en"},
            headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120 Safari/537.36"},
            timeout=15,
        )
        resp.raise_for_status()
        root = ET.fromstring(resp.content)
    except Exception:
        return []
    articles = []
    for item in root.findall(".//item")[:limit]:
        title = (item.findtext("title") or "").strip()
        pub_date = (item.findtext("pubDate") or "").strip()
        link = (item.findtext("link") or "").strip()
        source_el = item.find("source")
        publisher = (source_el.text or "").strip() if source_el is not None and source_el.text else ""
        # Google appends " - Publisher" to titles; drop it (we show Publisher column)
        if publisher and title.endswith(" - " + publisher):
            title = title[: -(len(publisher) + 3)].strip()
        articles.append({
            "Title": title or "News article",
            "Publisher": publisher,
            "Published": pub_date,
            "Link": link,
        })
    return articles


@st.cache_data(ttl=300, show_spinner=False)
def fetch_market_breaking_news(limit_per_query=8):
    """Fetch market-moving headlines from Google News (multi-topic).

    Returns deduped [{Title, Publisher, Published, Link, Topic, Sentiment,
    Impact, Action}] sorted newest-first. Used by NewsNow monitor.
    """
    from alert_notifier import classify_market_news

    queries = [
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
    ]
    seen, out = set(), []
    for q in queries:
        for art in fetch_google_news(q, limit=limit_per_query):
            title = art.get("Title", "")
            key = re.sub(r"[^a-z0-9 ]", "", title.lower())[:80]
            if not key or key in seen:
                continue
            seen.add(key)
            cls = classify_market_news(title)
            if not cls:
                continue
            out.append({**art, **cls})
    return out
