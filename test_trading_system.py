"""Unit tests for kite_broker.py and trading_agents.py."""

from __future__ import annotations

from datetime import datetime
import hashlib
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd

import alert_notifier
import kite_broker
import trading_agents


class KiteBrokerTests(unittest.TestCase):
    def test_ticker_to_kite_symbol(self):
        self.assertEqual(kite_broker.ticker_to_kite_symbol("reliance.ns"), ("NSE", "RELIANCE"))
        self.assertEqual(kite_broker.ticker_to_kite_symbol("TCS.BO"), ("BSE", "TCS"))
        with self.assertRaises(ValueError):
            kite_broker.ticker_to_kite_symbol("^NSEI")

    def test_extract_request_token_from_url_and_raw(self):
        url = "http://localhost:8502/?action=login&status=success&request_token=abc123XYZ"
        self.assertEqual(kite_broker.extract_request_token(url), "abc123XYZ")
        self.assertEqual(kite_broker.extract_request_token("  raw_tok_99  "), "raw_tok_99")

    def test_exchange_request_token_sends_sha256_checksum(self):
        fake_resp = MagicMock()
        fake_resp.status_code = 200
        fake_resp.json.return_value = {
            "status": "success",
            "data": {"access_token": "tok_live_123", "user_id": "AB1234"},
        }
        with patch("kite_broker.requests.post", return_value=fake_resp) as mock_post:
            data = kite_broker.exchange_request_token("mykey", "mysecret", "req999")

        self.assertEqual(data["access_token"], "tok_live_123")
        expected_checksum = hashlib.sha256(b"mykeyreq999mysecret").hexdigest()
        _, kwargs = mock_post.call_args
        self.assertEqual(kwargs["headers"]["X-Kite-Version"], "3")
        self.assertEqual(kwargs["data"]["checksum"], expected_checksum)

    def test_place_order_validates_and_submits(self):
        client = kite_broker.KiteClient("mykey", "mytoken")
        with self.assertRaises(ValueError):
            client.place_order(
                exchange="NSE",
                tradingsymbol="INFY",
                transaction_type="BUY",
                quantity=1,
                order_type="LIMIT",
                price=None,
            )

        fake_resp = MagicMock()
        fake_resp.status_code = 200
        fake_resp.json.return_value = {"status": "success", "data": {"order_id": "2612080001"}}
        with patch("kite_broker.requests.request", return_value=fake_resp) as mock_req:
            out = client.place_order(
                exchange="NSE",
                tradingsymbol="INFY",
                transaction_type="BUY",
                quantity=2,
                product="CNC",
                order_type="LIMIT",
                price=1850.5,
                tag="UNISYNC_AI_LONG_TAG",
            )
        self.assertEqual(out["order_id"], "2612080001")
        _, kwargs = mock_req.call_args
        self.assertEqual(kwargs["headers"]["Authorization"], "token mykey:mytoken")
        self.assertEqual(kwargs["data"]["tag"], "UNISYNCA")

    def test_kite_api_error_raised_on_failure(self):
        client = kite_broker.KiteClient("mykey", "mytoken")
        fake_resp = MagicMock()
        fake_resp.status_code = 403
        fake_resp.json.return_value = {
            "status": "error",
            "message": "Invalid token",
            "error_type": "TokenException",
        }
        with patch("kite_broker.requests.request", return_value=fake_resp):
            with self.assertRaises(kite_broker.KiteAPIError) as ctx:
                client.get_margins()
        self.assertEqual(ctx.exception.error_type, "TokenException")


class TradingAgentsTests(unittest.TestCase):
    def _sample_stock_data(self):
        dates = pd.date_range("2026-09-01", periods=30, freq="B")
        closes = np.linspace(1400.0, 1520.0, 30)
        history = pd.DataFrame(
            {
                "Open": closes - 5,
                "High": closes + 15,
                "Low": closes - 12,
                "Close": closes,
                "Volume": np.full(30, 1000000.0),
            },
            index=dates,
        )
        return {
            "ticker": "INFY.NS",
            "name": "Infosys Limited",
            "sector": "Technology",
            "live": 1520.0,
            "pct": 1.4,
            "rsi": 58.0,
            "macd": 12.5,
            "macd_signal": 9.1,
            "sma50": 1450.0,
            "sma200": 1390.0,
            "signal": "Bullish technical setup",
            "positives": [
                "Price is above the 50-day average",
                "Price is above the 200-day average",
                "MACD is above its signal line",
            ],
            "negatives": [],
            "history": history,
            "news": [
                {
                    "Title": "Infosys wins record multi-year growth contract",
                    "Publisher": "Economic Times",
                    "Published": "2026-12-08",
                },
                {
                    "Title": "Brokerage upgrades IT major on strong profit outlook",
                    "Publisher": "Mint",
                    "Published": "2026-12-08",
                },
            ],
        }

    def test_news_agent_rule_fallback_and_ai_mock(self):
        stock = self._sample_stock_data()
        fallback = trading_agents.run_news_sentiment_agent(stock, use_ai=False)
        self.assertEqual(fallback["mode"], "rule_fallback")
        self.assertEqual(fallback["sentiment_label"], "Bullish")
        self.assertGreater(fallback["sentiment_score"], 0)

        mocked_ai = {
            "sentiment_label": "Bullish",
            "sentiment_score": 78,
            "confidence": 84,
            "key_catalysts": ["Multi-year deal win", "Brokerage upgrade"],
            "headline_risks": ["Client IT budget sensitivity"],
            "summary": "Positive deal momentum supports near-term upside.",
            "headline_breakdown": [],
        }
        with patch("trading_agents.call_gemini_json", return_value=mocked_ai):
            ai_res = trading_agents.run_news_sentiment_agent(stock, api_key="fake-key", use_ai=True)
        self.assertEqual(ai_res["mode"], "gemini_ai")
        self.assertEqual(ai_res["sentiment_score"], 78)

    def test_technical_risk_and_strategist_pipeline(self):
        stock = self._sample_stock_data()
        news_res = trading_agents.run_news_sentiment_agent(stock, use_ai=False)
        tech_res = trading_agents.run_technical_agent(stock, use_ai=False)
        self.assertEqual(tech_res["bias"], "Bullish")
        self.assertGreater(tech_res["atr"], 0)

        risk_res = trading_agents.run_risk_manager_agent(
            stock,
            news_res,
            tech_res,
            capital=100000.0,
            max_risk_pct=1.5,
            max_allocation_pct=25.0,
            product="CNC",
            use_ai=False,
        )
        self.assertEqual(risk_res["verdict"], "APPROVED")
        self.assertGreaterEqual(risk_res["recommended_qty"], 1)
        self.assertLess(risk_res["stop_loss"], stock["live"])
        self.assertGreater(risk_res["target_price"], stock["live"])

        plan = trading_agents.run_strategist_agent(
            stock, news_res, tech_res, risk_res, use_ai=False
        )
        self.assertEqual(plan["action"], "BUY")
        self.assertEqual(plan["exchange"], "NSE")
        self.assertEqual(plan["tradingsymbol"], "INFY")

    def test_risk_rejects_insufficient_capital_and_holds_index(self):
        stock = self._sample_stock_data()
        stock["ticker"] = "^NSEI"
        news_res = trading_agents.run_news_sentiment_agent(stock, use_ai=False)
        tech_res = trading_agents.run_technical_agent(stock, use_ai=False)
        risk_res = trading_agents.run_risk_manager_agent(
            stock,
            news_res,
            tech_res,
            capital=1000.0,
            max_risk_pct=1.0,
            max_allocation_pct=25.0,
            use_ai=False,
        )
        self.assertEqual(risk_res["verdict"], "REJECTED")
        self.assertEqual(risk_res["recommended_qty"], 0)

        plan = trading_agents.run_strategist_agent(
            stock, news_res, tech_res, risk_res, use_ai=False
        )
        self.assertEqual(plan["action"], "HOLD")
        self.assertFalse(plan["tradable"])

    def test_momentum_and_volume_scanner_detects_breakout(self):
        idx = pd.date_range("2026-12-08 09:15", periods=25, freq="5min")
        closes = np.linspace(100.0, 102.0, 25)
        closes[-1] = 106.5
        vols = np.full(25, 10000.0)
        vols[-1] = 28000.0
        intraday = pd.DataFrame(
            {
                "Open": closes - 0.3,
                "High": closes + 0.4,
                "Low": closes - 0.5,
                "Close": closes,
                "Volume": vols,
            },
            index=idx,
        )
        daily = pd.DataFrame(
            {"Close": [99.0, 100.0, 106.5]},
            index=pd.date_range("2026-12-04", periods=3, freq="B"),
        )

        rows, _ = trading_agents.scan_momentum_and_volume(
            ["RELIANCE.NS"],
            fetch_bars_fn=lambda _t, _i: (intraday, daily),
            min_vol_ratio=1.5,
            min_move_pct=0.5,
        )
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertTrue(row["Qualifies"])
        self.assertEqual(row["Direction"], "BUY")
        self.assertEqual(row["Breakout"], "20-Bar High Breakout")
        self.assertGreater(row["Vol Ratio"], 2.0)

        bundles = trading_agents.evaluate_risk_execution_candidates(
            rows,
            {},
            lambda _t: self._sample_stock_data(),
            capital=100000.0,
            max_risk_pct=1.5,
            max_allocation_pct=25.0,
            use_ai=False,
        )
        self.assertEqual(len(bundles), 1)
        self.assertEqual(bundles[0]["strategist"]["action"], "BUY")


class AlertNotifierTests(unittest.TestCase):
    def test_ist_market_windows(self):
        t_prep = datetime(2026, 12, 8, 8, 45, tzinfo=alert_notifier.IST)  # Tuesday 08:45 IST
        s_prep = alert_notifier.market_session_status(t_prep)
        self.assertTrue(s_prep["in_news_window"])
        self.assertFalse(s_prep["in_live_market"])

        t_live = datetime(2026, 12, 8, 10, 30, tzinfo=alert_notifier.IST)
        s_live = alert_notifier.market_session_status(t_live)
        self.assertTrue(s_live["in_news_window"])
        self.assertTrue(s_live["in_live_market"])

        t_after = datetime(2026, 12, 8, 16, 0, tzinfo=alert_notifier.IST)
        s_after = alert_notifier.market_session_status(t_after)
        self.assertFalse(s_after["in_news_window"])
        self.assertFalse(s_after["in_live_market"])

    def test_telegram_and_whatsapp_dispatch_and_cooldown(self):
        tg_resp = MagicMock(status_code=200, content=b"{}")
        tg_resp.json.return_value = {"ok": True, "result": {"message_id": 42}}
        tw_resp = MagicMock(status_code=201, content=b"{}")
        tw_resp.json.return_value = {"sid": "SM123"}

        cfg = {
            "telegram_bot_token": "bot123",
            "telegram_chat_id": "999",
            "whatsapp_provider": "Twilio",
            "twilio_account_sid": "AC123",
            "twilio_auth_token": "tok",
            "twilio_whatsapp_from": "+14155238886",
            "whatsapp_to": "+919876543210",
        }
        with patch("alert_notifier.requests.post", side_effect=[tg_resp, tw_resp]):
            results = alert_notifier.dispatch_alerts("Test alert", cfg)
        self.assertTrue(all(r["ok"] for r in results))

        now = datetime(2026, 12, 8, 11, 0, tzinfo=alert_notifier.IST)
        log = [{"ticker": "INFY.NS", "action": "BUY", "timestamp_iso": now.isoformat()}]
        self.assertFalse(
            alert_notifier.should_send_alert(log, "INFY.NS", "BUY", cooldown_minutes=30, current=now)
        )
        self.assertTrue(
            alert_notifier.should_send_alert(log, "INFY.NS", "SELL", cooldown_minutes=30, current=now)
        )


if __name__ == "__main__":
    unittest.main()
