"""Tests for strict anti-fake/anti-stale news filters in alert_notifier.py."""
from __future__ import annotations
import sys, tempfile, unittest
from datetime import datetime, timedelta
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "stockapp"))
import alert_notifier as an

IST = an.IST
TUE_1045 = datetime(2026, 12, 8, 10, 45, tzinfo=IST)   # Tuesday, in window
SAT_1100 = datetime(2026, 12, 12, 11, 0, tzinfo=IST)   # Saturday

def item(title, age_min=10, now=TUE_1045, publisher="ET", link="https://x/1"):
    pub = now - timedelta(minutes=age_min)
    return {"Title": title, "Publisher": publisher, "Link": link,
            "Published": pub.strftime("%a, %d %b %Y %H:%M:%S GMT") if False else pub.isoformat()}

class GateTests(unittest.TestCase):
    def setUp(self):
        self.store = an.SeenNewsStore(Path(tempfile.mkdtemp()) / "seen_news.json")
    def run_gate(self, items, now=TUE_1045):
        return an.filter_alertable_news(items, current=now, seen_store=self.store)

    def test_fresh_passes_stale_previousday_unparseable_dropped(self):
        items = [item("Federal Reserve rate hike triggers Sensex crash selloff", 30),
                 item("crude oil prices surge fall Brent", 180),
                 item("RBI repo rate monetary policy held", 10, now=TUE_1045)]
        items[2]["Published"] = "not-a-date"
        out = self.run_gate(items)
        self.assertEqual([o["Title"] for o in out], ["Federal Reserve rate hike triggers Sensex crash selloff"])
        prev = item("crude oil prices surge", 10, now=TUE_1045)
        prev["Published"] = (TUE_1045 - timedelta(days=1)).isoformat()
        self.assertEqual(self.run_gate([prev]), [])

    def test_rfc822_and_epoch_parsing(self):
        self.assertIsNotNone(an.parse_published_at("Tue, 08 Dec 2026 05:15:00 GMT"))
        ep = datetime(2026, 12, 8, 10, 30, tzinfo=IST).timestamp()
        self.assertEqual(an.parse_published_at(ep), datetime(2026, 12, 8, 10, 30, tzinfo=IST))
        self.assertEqual(an.parse_published_at(str(int(ep))), datetime(2026, 12, 8, 10, 30, tzinfo=IST))
        self.assertIsNone(an.parse_published_at("yesterday"))
        self.assertIsNone(an.parse_published_at(None))

    def test_rumor_blocked_unless_official(self):
        rum = item("Promoter sources say likely to offload stake inblock deal", 5)
        self.assertEqual(self.run_gate([rum]), [])
        off = item("Promoter sources say likely to offload stake in block deal", 5,
                   publisher="NSE", link="https://www.nseindia.com/x")
        # official exempt from rumor filter; sentence is Block Deal topic
        self.assertEqual(len(self.run_gate([off])), 1)

    def test_weekend_blocks_intraday_and_nonofficial_official_today_ok(self):
        price = item("Share Price Falls 5% amid plunge", 10, now=SAT_1100)
        self.assertEqual(self.run_gate([price], now=SAT_1100), [])
        gen = item("crude oil prices surge fall Brent", 10, now=SAT_1100)
        self.assertEqual(self.run_gate([gen], now=SAT_1100), [])
        filing = item("Company wins order worth Rs 500 crore contract", 90, now=SAT_1100,
                      publisher="BSE", link="https://www.bseindia.com/x")
        # official: same-day allowed, no 2h cap (90 min anyway), no classify issue
        self.assertEqual(len(self.run_gate([filing], now=SAT_1100)), 1)

    def test_dedupe_persistent_and_fuzzy(self):
        t = "Federal Reserve rate hike sparks Sensex crash and heavy selloff today"
        out = self.run_gate([item(t, 5)])
        self.assertEqual(len(out), 1)
        self.store.mark_seen(t, "https://x/1", "ET", out[0]["published_at"])
        # new store instance on same file = restart persistence
        store2 = an.SeenNewsStore(self.store.path)
        self.assertTrue(store2.contains(t, "https://other"))
        self.assertTrue(store2.contains("Totally different headline here", "https://x/1"))
        fuzzy = "Federal Reserve rate hike sparks Sensex crash and heavy selloff"
        self.assertTrue(store2.contains(fuzzy, ""))
        self.assertEqual(an.filter_alertable_news([item(t, 5)], current=TUE_1045, seen_store=store2), [])

class ClassificationTests(unittest.TestCase):
    def test_stake_sale_not_deal_cancel(self):
        cls = an.classify_market_news("PE firm block deal stake sale in company shares")
        self.assertIsNotNone(cls)
        self.assertEqual(cls["topic"], "Block Deal / Stake Sale")
        self.assertNotIn("Deal cancel", cls["impact"])

    def test_negative_never_gapup_positive_keeps_vwap(self):
        neg = an.classify_market_news("SEBI probe fraud penalty ban company shares fall")
        self.assertEqual(neg["sentiment"], "Negative")
        self.assertNotIn("gap-up", neg["action"].lower()); self.assertNotIn("dip-buy", neg["action"].lower())
        self.assertIn("support breakdown", neg["action"])
        pos = an.classify_market_news("Company wins order worth Rs 900 crore deal growth")
        self.assertEqual(pos["sentiment"], "Positive")
        self.assertIn("VWAP", pos["action"])

    def test_alert_shows_real_published_time(self):
        pub = TUE_1045 - timedelta(minutes=25)
        text = an.format_news_alert(
            {"topic": "Threats & Probes", "sentiment": "Negative", "impact": "x",
             "action": "gap-up dip-buy karo"}, "SEBI probe fraud penalty headline",
            "ET", pub, current=TUE_1045)
        self.assertIn("Published:", text); self.assertIn("25 min old", text)
        self.assertIn("10:20 AM", text)
        self.assertNotIn("dip-buy", text.split("Action:")[-1].lower() if "Action:" in text else "")
        self.assertNotIn("gap-up", text.lower().split("action:")[-1])

if __name__ == "__main__":
    unittest.main()
