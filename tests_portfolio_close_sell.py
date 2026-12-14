"""Regression tests for Close-position / Sell bugs in stockapp.py.

Screenshot bug: editing the only Buy entry of SANSERA.NS (1 share) to
"Sell" and pressing Save failed with "Cannot rebuild portfolio: Sell
quantity cannot exceed the shares in this portfolio." (replay hits the
Sell before any Buy exists). Also pinned: the editor panel vanishing when
the table selection cleared, and edits/deletes leaving broken entries in
the history on error (no rollback).
"""
from __future__ import annotations
import ast
import sqlite3
import sys
import unittest
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
# This repo keeps stockapp.py at the root; the Unisync monorepo keeps it under
# stockapp/. Accept both layouts.
_CANDIDATES = [ROOT / "stockapp.py", ROOT / "stockapp" / "stockapp.py",
               ROOT.parent / "stockapp" / "stockapp.py"]
SRC_PATH = next((p for p in _CANDIDATES if p.exists()), _CANDIDATES[0])
SRC = SRC_PATH.read_text(encoding="utf-8")


def _load(name):
    for node in ast.parse(SRC).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return node
    raise AssertionError(f"{name} not found")


class _FakeState(dict):
    """dict that also allows attribute access like st.session_state."""

    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name, value):
        self[name] = value


def _env(holdings=None, history=None):
    g = {"sqlite3": sqlite3, "datetime": datetime}
    g["st"] = type("S", (), {"session_state": _FakeState(
        custom_holdings=list(holdings or []),
        trade_history=list(history or []), realized_pnl=0.0)})()
    g["persist_stock_profile"] = lambda: None
    for fname in ("apply_portfolio_trade", "_recompute_portfolio_from_history",
                  "_close_position"):
        exec(compile(ast.Module(body=[_load(fname)], type_ignores=[]),
                     "<stockapp>", "exec"), g)
    return g


def buy(t, q, p):
    return {"Time": "2026-12-10 11:29", "Side": "Buy", "Ticker": t,
            "Quantity": q, "Price": p, "Company": t}


class ApplyTradeTests(unittest.TestCase):
    def test_buy_then_sell_closes_and_books_realized(self):
        g = _env()
        apt = g["apply_portfolio_trade"]
        h, _, err = apt([], "SANSERA.NS", "", 1, 4986.20, "Buy")
        self.assertEqual(err, "")
        h, realized, err = apt(h, "SANSERA.NS", "", 1, 5371.0, "Sell")
        self.assertEqual((h, err), ([], ""))
        self.assertAlmostEqual(realized, 384.80, places=2)

    def test_oversell_error_names_held_quantity(self):
        g = _env()
        apt = g["apply_portfolio_trade"]
        h, _, _ = apt([], "X.NS", "", 2, 100.0, "Buy")
        _, _, err = apt(h, "X.NS", "", 5, 110.0, "Sell")
        self.assertIn("held: 2", err)


class RebuildTests(unittest.TestCase):
    def test_entry_flipped_buy_to_sell_no_longer_aborts(self):
        flipped = dict(buy("SANSERA.NS", 1, 4986.20), Side="Sell")
        g = _env(history=[flipped])
        holdings, realized, error = g["_recompute_portfolio_from_history"]()
        self.assertEqual(error, "")
        self.assertEqual(holdings[0]["ticker"], "SANSERA.NS")
        self.assertEqual(holdings[0]["shares"], -1)  # opening short

    def test_real_oversell_still_errors(self):
        # trade_history is newest-first: Sell(9) is the newest entry, Buy(5)
        # is older. Chronological replay applies Buy first, then the Sell
        # oversells the 5-share long -> must still error.
        hist = [{"Time": "2026-12-11 10:00", "Side": "Sell", "Ticker": "X.NS",
                 "Quantity": 9, "Price": 110.0, "Company": "X.NS"},
                dict(buy("X.NS", 5, 100.0))]
        g = _env(history=hist)
        _, _, error = g["_recompute_portfolio_from_history"]()
        self.assertIn("Sell quantity (9)", error)
        self.assertIn("held: 5", error)

    def test_screenshot_scenario_close_via_new_sell(self):
        # The exact screenshot flow, done the supported way: keep the Buy,
        # append the Sell (what the new "Close position" button does).
        hist = [{"Time": "2026-12-14 15:25", "Side": "Sell", "Ticker": "SANSERA.NS",
                 "Quantity": 1, "Price": 5371.0, "Company": "SANSERA.NS"},
                dict(buy("SANSERA.NS", 1, 4986.20))]
        g = _env(history=hist)
        holdings, realized, error = g["_recompute_portfolio_from_history"]()
        self.assertEqual((holdings, error), ([], ""))
        self.assertAlmostEqual(realized, 384.80, places=2)


class ClosePositionTests(unittest.TestCase):
    def test_close_appends_sell_and_clears_holding(self):
        g = _env(holdings=[{"ticker": "SANSERA.NS", "shares": 1,
                            "avg_cost": 4986.20, "name": "SANSERA.NS"}],
                 history=[buy("SANSERA.NS", 1, 4986.20)])
        ok, msg = g["_close_position"]("SANSERA.NS", 5371.0)
        self.assertTrue(ok, msg)
        self.assertEqual(g["st"].session_state["custom_holdings"], [])
        self.assertAlmostEqual(g["st"].session_state["realized_pnl"], 384.80, places=2)
        newest = g["st"].session_state["trade_history"][0]
        self.assertEqual((newest["Side"], newest["Quantity"]), ("Sell", 1))

    def test_close_without_position_is_clean_error(self):
        g = _env()
        ok, msg = g["_close_position"]("NOPE.NS", 100.0)
        self.assertFalse(ok)
        self.assertIn("No open position", msg)


class SourceGuardsTests(unittest.TestCase):
    def test_editor_not_auto_closed_on_selection_clear(self):
        self.assertNotIn('elif st.session_state.get("pf_edit_ticker"):\n            st.session_state.pf_edit_ticker = None',
                         SRC)

    def test_save_and_delete_have_rollback(self):
        self.assertIn("_hist[_idx] = _old_entry", SRC)
        self.assertIn("_hist.insert(_idx, _removed)", SRC)
        self.assertIn('"Close position"', SRC)


if __name__ == "__main__":
    unittest.main()
