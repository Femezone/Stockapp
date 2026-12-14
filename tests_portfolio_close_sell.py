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
    import numpy as _np
    g = {"sqlite3": sqlite3, "datetime": datetime, "np": _np}
    g["st"] = type("S", (), {"session_state": _FakeState(
        custom_holdings=list(holdings or []),
        trade_history=list(history or []), realized_pnl=0.0)})()
    g["persist_stock_profile"] = lambda: None
    for fname in ("apply_portfolio_trade", "_recompute_portfolio_from_history",
                  "_close_position", "_parse_entry_time", "_sell_ledger_rows",
                  "_add_matching_buy", "_apply_sell_edit", "_apply_sell_edits"):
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
        # Orphaned short is dropped from holdings display (stays in the
        # Sell ledger, flagged "no matching Buy"), not shown as -1 share.
        self.assertEqual(holdings, [])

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



class SellLedgerTests(unittest.TestCase):
    def test_matched_sell_gets_buy_rate_pnl_and_hold_days(self):
        hist = [
            {"Time": "2026-12-14 15:25", "Side": "Sell", "Ticker": "SANSERA.NS",
             "Quantity": 1, "Price": 5371.0, "Company": "Sansera"},
            buy("SANSERA.NS", 1, 4986.20),
        ]
        hist[1]["Company"] = "Sansera"
        g = _env(history=hist)
        rows = g["_sell_ledger_rows"]()
        self.assertEqual(len(rows), 1)
        r = rows[0]
        self.assertEqual(r["Buy rate (₹)"], 4986.20)
        self.assertEqual(r["Buy date"], "2026-12-10 11:29")
        self.assertAlmostEqual(r["Realized P&L (₹)"], 384.80, places=2)
        self.assertEqual(r["Hold (days)"], 4)
        self.assertEqual(r["Status"], "✓ matched")

    def test_flipped_sell_flagged_no_matching_buy(self):
        hist = [dict(buy("SANSERA.NS", 1, 5332.20), Side="Sell")]
        g = _env(history=hist)
        rows = g["_sell_ledger_rows"]()
        self.assertEqual(rows[0]["Status"], "⚠ no matching Buy")
        import math
        self.assertTrue(math.isnan(rows[0]["Buy rate (₹)"]))  # renders as —, never "None"

    def test_partial_sell_matches_part_you_bought(self):
        hist = [
            {"Time": "2026-12-12 10:00", "Side": "Sell", "Ticker": "X.NS",
             "Quantity": 10, "Price": 120.0, "Company": "X"},
            {"Time": "2026-12-10 10:00", "Side": "Buy", "Ticker": "X.NS",
             "Quantity": 4, "Price": 100.0, "Company": "X"},
        ]
        g = _env(history=hist)
        rows = g["_sell_ledger_rows"]()
        self.assertEqual(rows[0]["Status"], "⚠ partial")
        self.assertAlmostEqual(rows[0]["Realized P&L (₹)"], 80.0, places=2)

    def test_covering_short_buy_books_realized(self):
        g = _env()
        apt = g["apply_portfolio_trade"]
        short = [{"ticker": "S.NS", "shares": -1, "avg_cost": 5332.20,
                  "asset_type": "Stock", "name": "S"}]
        updated, realized, err = apt(short, "S.NS", "S", 1, 4986.20, "Buy")
        self.assertEqual((updated, err), ([], ""))
        self.assertAlmostEqual(realized, 346.0, places=2)

    def test_recompute_drops_orphaned_short_from_holdings(self):
        flipped = dict(buy("SANSERA.NS", 1, 5332.20), Side="Sell")
        g = _env(history=[flipped])
        holdings, _, error = g["_recompute_portfolio_from_history"]()
        self.assertEqual(error, "")
        self.assertEqual(holdings, [])  # -1 short must not pollute holdings


class SourceGuardsTests2(unittest.TestCase):
    def test_sell_history_section_present(self):
        self.assertIn("Sell History", SRC)
        self.assertIn("_sell_ledger_rows()", SRC)
        self.assertIn("Realized P&L (booked)", SRC)



class AddMatchingBuyTests(unittest.TestCase):
    def test_add_buy_repairs_orphan_sell_ledger(self):
        hist = [dict(buy("SANSERA.NS", 1, 5332.20), Side="Sell")]
        g = _env(history=hist)
        ok, msg = g["_add_matching_buy"]("SANSERA.NS", 1, 4986.20,
                                         "2026-12-10 11:29", company="Sansera")
        self.assertTrue(ok, msg)
        rows = g["_sell_ledger_rows"]()
        self.assertEqual(rows[0]["Status"], "✓ matched")
        self.assertEqual(rows[0]["Buy rate (₹)"], 4986.20)
        self.assertAlmostEqual(rows[0]["Realized P&L (₹)"], 346.0, places=2)

    def test_sell_row_has_history_index_for_edit(self):
        hist = [{"Time": "2026-12-14 15:25", "Side": "Sell", "Ticker": "SANSERA.NS",
                 "Quantity": 1, "Price": 5371.0, "Company": "Sansera"},
                buy("SANSERA.NS", 1, 4986.20)]
        g = _env(history=hist)
        rows = g["_sell_ledger_rows"]()
        self.assertEqual(rows[0]["History Index"], 0)

    def test_source_has_edit_and_date_controls(self):
        self.assertIn("pf_sell_table", SRC)
        self.assertIn("Add matching Buy", SRC)


class AutoCloseTabTests(unittest.TestCase):
    """User concern: after recording Buy/Sell the selected-stock tab stayed
    open, causing confusion (saved or not?) and double entries on repeated
    clicks. Expected: successful save auto-closes the tab, shows a flash,
    and a same-signature resubmit is blocked."""

    def test_success_path_closes_tab_and_flashes(self):
        self.assertIn('st.session_state.selected_stock = None', SRC)
        self.assertIn('st.session_state.stock_search_results = []', SRC)
        self.assertIn('st.session_state["_trade_flash"]', SRC)

    def test_flash_banner_rendered_on_portfolio(self):
        self.assertIn('st.session_state.pop("_trade_flash", None)', SRC)
        self.assertIn("st.success(_flash)", SRC)

    def test_double_submit_guard_present(self):
        self.assertIn("_last_trade_sig", SRC)
        self.assertIn("duplicate entry blocked", SRC)

    def test_manual_close_tab_button_present(self):
        self.assertIn("✕ Close tab", SRC)


class InlineSellEditTests(unittest.TestCase):
    def test_inline_edit_updates_rate_and_pnl(self):
        hist = [
            {"Time": "2026-12-14 15:25", "Side": "Sell", "Ticker": "SANSERA.NS",
             "Quantity": 1, "Price": 5371.0, "Company": "Sansera"},
            buy("SANSERA.NS", 1, 4986.20),
        ]
        g = _env(history=hist)
        ok, msg = g["_apply_sell_edit"](0, 1, 5500.0, "2026-12-14 15:25", "Sansera")
        self.assertTrue(ok, msg)
        rows = g["_sell_ledger_rows"]()
        self.assertEqual(rows[0]["Sell rate (₹)"], 5500.0)
        self.assertAlmostEqual(rows[0]["Realized P&L (₹)"], 513.80, places=2)

    def test_inline_edit_stale_index_rejected(self):
        g = _env(history=[buy("X.NS", 1, 100.0)])
        ok, msg = g["_apply_sell_edit"](99, 1, 120.0, "2026-12-14 10:00", "X")
        self.assertFalse(ok)

    def test_inline_edit_bad_date_rejected(self):
        hist = [{"Time": "2026-12-14 15:25", "Side": "Sell", "Ticker": "X.NS",
                 "Quantity": 1, "Price": 120.0, "Company": "X"},
                buy("X.NS", 1, 100.0)]
        g = _env(history=hist)
        ok, _ = g["_apply_sell_edit"](0, 1, 130.0, "14-12-2026", "X")
        self.assertFalse(ok)



class InlineGridTests(unittest.TestCase):
    def test_batch_edits_apply_all_and_rebuild(self):
        hist = [
            {"Time": "2026-12-14 15:25", "Side": "Sell", "Ticker": "SANSERA.NS",
             "Quantity": 1, "Price": 5371.0, "Company": "Sansera"},
            buy("SANSERA.NS", 1, 4986.20),
        ]
        g = _env(history=hist)
        ok, msg = g["_apply_sell_edits"]([
            {"hist_idx": 0, "qty": 1, "price": 5500.0,
             "when": "2026-12-14 15:25", "company": "Sansera"},
        ])
        self.assertTrue(ok, msg)
        rows = g["_sell_ledger_rows"]()
        self.assertAlmostEqual(rows[0]["Realized P&L (₹)"], 513.80, places=2)

    def test_batch_edit_is_all_or_nothing_on_bad_date(self):
        hist = [
            {"Time": "2026-12-14 15:25", "Side": "Sell", "Ticker": "X.NS",
             "Quantity": 1, "Price": 120.0, "Company": "X"},
            {"Time": "2026-12-12 10:00", "Side": "Sell", "Ticker": "Y.NS",
             "Quantity": 2, "Price": 50.0, "Company": "Y"},
            buy("X.NS", 1, 100.0),
            buy("Y.NS", 2, 40.0),
        ]
        g = _env(history=hist)
        ok, _ = g["_apply_sell_edits"]([
            {"hist_idx": 0, "qty": 1, "price": 130.0,
             "when": "2026-12-14 15:25", "company": "X"},
            {"hist_idx": 1, "qty": 2, "price": 55.0,
             "when": "bad-date", "company": "Y"},
        ])
        self.assertFalse(ok)
        # nothing was mutated
        self.assertEqual(g["st"].session_state["trade_history"][0]["Price"], 120.0)

    def test_source_same_table_inline_editor(self):
        # User's exact ask (final): NO separate table/form/popup — Edit/Save
        # live in an Action column INSIDE the Sell History table itself.
        # Edit click -> that row cells editable (data_editor) -> 💾 Save in
        # the same Action column of that row.
        self.assertIn("st.data_editor(", SRC)
        self.assertIn("pf_sell_edit_pos", SRC)
        self.assertIn('"💾 Save"', SRC)
        self.assertIn("💾 Save row", SRC)
        self.assertNotIn("pf_sell_inline_", SRC)
        self.assertNotIn("💾 Save edits", SRC)  # old confusing bottom button gone
        self.assertIn("pfe_date_", SRC)  # holdings editor date fields kept


    def test_selection_guard_present_for_edit_click(self):
        # ButtonColumn selection persists; guard prevents the Edit click
        # being re-read as Save on the rerun (row stays in edit mode).
        self.assertIn("pf_sell_sel_prev", SRC)
        self.assertIn("_is_new_click", SRC)
