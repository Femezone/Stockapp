"""Regression tests for IPO table cleaning in stockapp.py.

Live InvestorGain names carry a trailing status tag (``BSE SMEU`` /
``BSE SMEO`` / ``IPOO`` / ``IPOCT`` / ``IPOC``) and date cells carry a
``GMP: n`` suffix. Recorded live rows pin the name/segment/date cleaning,
the Upcoming/Open/Closed status logic and GMP % rounding.
"""
from __future__ import annotations
import ast
import re
import unittest
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd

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
    raise AssertionError(f"{name} not found in stockapp.py")


class _FakeSt:
    @staticmethod
    def cache_data(*a, **k):
        return lambda f: f


def _get_ipos():
    g = {"re": re, "np": np, "pd": pd, "st": _FakeSt()}
    for fname in ("_parse_inr_amount", "get_indian_ipos_with_gmp"):
        exec(compile(ast.Module(body=[_load(fname)], type_ignores=[]),
                     "<stockapp>", "exec"), g)
    return g["get_indian_ipos_with_gmp"]


COLS = ["Name▲▼", "GMP▲▼", "🔥Rating▲▼", "Sub", "Price (₹)▲▼", "IPO Size▲▼", "Lot",
        "Open", "Close", "BoA Dt▲▼", "Listing", "Updated-On▲▼", "Anchor▲▼"]
# Company, GMP, Rating, Sub, Price, Size, Lot, Open, Close, BoA, Listing, Updated, Anchor
RAW = pd.DataFrame([
    ["Paptech Corp BSE SMEU", "₹-- (0.00%) 0 ↓ / 0 ↑", "🔥", "-", "100", "₹39.96 Cr", "1200",
     "15-Dec", "17-Dec", "18-Dec", "22-Dec", "14-Dec 17:37", "🔵 Upcoming"],
    ["Govindah Nutrition BSE SMEO", "₹34 (19.10%) 10 ↓ / 34 ↑", "🔥🔥🔥", "0.66x", "178",
     "₹72.08 Cr", "800", "11-Dec GMP: 20", "15-Dec", "16-Dec", "18-Dec", "14-Dec 17:37", "🔵 Upcoming"],
    ["Atomberg Technologies IPOO", "₹58 (45.67%) 25.50 ↓ / 65 ↑", "🔥", "15.73x", "127",
     "₹1329.26 Cr", "118", "11-Dec GMP: 50", "15-Dec", "16-Dec", "18-Dec", "14-Dec 17:37", "🔵 Upcoming"],
    ["OYO IPOO", "₹0.25 (1.92%) 0.25 ↓ / 0.25 ↑", "🔥", "0.87x", "13", "₹3350.00 Cr", "1153",
     "11-Dec", "15-Dec", "16-Dec", "18-Dec", "14-Dec 17:32", "🔵 Upcoming"],
    ["Lalbaba Engineering IPOCT", "₹94 (22.27%) 29 ↓ / 94 ↑", "🔥🔥🔥🔥", "66.16x", "422",
     "₹967.00 Cr", "35", "10-Dec GMP: 83", "14-Dec GMP: 94", "15-Dec", "17-Dec", "14-Dec 17:37", "🔵 Upcoming"],
    ["Social Worth Technologies IPOCT", "₹1.8 (1.01%) 1.80 ↓ / 8 ↑", "🔥", "2.85x", "179",
     "₹1418.39 Cr", "83", "10-Dec GMP: 2", "14-Dec GMP: 1.8", "15-Dec", "17-Dec", "14-Dec 17:37", "🔵 Upcoming"],
    ["InCred Holdings IPOC", "₹0.5 (0.38%) 0.50 ↓ / 4 ↑", "🔥", "4.5x", "130", "₹3000.00 Cr", "115",
     "9-Dec GMP: 2", "11-Dec GMP: 0.85", "12-Dec", "15-Dec", "14-Dec 17:37", "✅"],
    ["Gujarat Victory Forging IPO[email protected] (0%)", "₹0.5 (0.33%) 0.50 ↓ / 19 ↑", "🔥", "2.98x",
     "152", "₹281.20 Cr", "98", "7-Dec GMP: 8", "9-Dec GMP: 0.5", "10-Dec", "14-Dec GMP: 0.5",
     "14-Dec 9:37", "✅"],
    ["Name", "GMP", "🔥Rating", "Sub", "Price (₹)", "IPO Size", "Lot", "Open", "Close",
     "BoA Dt", "Listing", "Updated-On", "Anchor"],
    [None] * 13,
], columns=COLS)



class IpoCleaningTests(unittest.TestCase):
    def _run_offline(self):
        import requests as requests_mod
        get_ipos = _get_ipos()
        orig_get, orig_read = requests_mod.get, pd.read_html

        class _Resp:
            text = "<table></table>"
            def raise_for_status(self):
                pass

        requests_mod.get = lambda *a, **k: _Resp()
        pd.read_html = lambda *a, **k: [RAW.copy()]
        get_ipos.__globals__["requests"] = requests_mod
        get_ipos.__globals__["io"] = __import__("io")
        try:
            return get_ipos()
        finally:
            requests_mod.get, pd.read_html = orig_get, orig_read

    def test_names_cleaned_and_segment_extracted(self):
        df = self._run_offline()
        by_name = dict(zip(df["Company"], df["Segment"]))
        self.assertEqual(by_name["Paptech Corp"], "BSE SME")            # was "Paptech Corp BSE SMEU"
        self.assertEqual(by_name["Govindah Nutrition"], "BSE SME")      # was "...BSE SMEO"
        self.assertEqual(by_name["Atomberg Technologies"], "Mainboard")  # was "...IPOO"
        self.assertEqual(by_name["OYO"], "Mainboard")                   # was "OYO IPOO"
        self.assertEqual(by_name["Lalbaba Engineering"], "Mainboard")   # was "...IPOCT"
        self.assertEqual(by_name["Social Worth Technologies"], "Mainboard")
        self.assertEqual(by_name["InCred Holdings"], "Mainboard")       # was "...IPOC"
        self.assertEqual(by_name["Gujarat Victory Forging"], "Mainboard")  # was "...IPO[email protected] (0%)"
        for bad in df["Company"]:
            self.assertNotRegex(bad, r"(IPO|SME)[OUCT]+\s*$")
            self.assertNotIn("[email protected]", bad)

    def test_header_and_blank_rows_dropped(self):
        df = self._run_offline()
        self.assertNotIn("Name", set(df["Company"]))
        self.assertTrue((df["Company"].str.strip() != "").all())
        self.assertEqual(len(df), 8)

    def test_dates_have_gmp_suffix_removed(self):
        df = self._run_offline()
        lal = df[df["Company"] == "Lalbaba Engineering"].iloc[0]
        self.assertEqual((lal["Open"], lal["Close"]), ("10-Dec", "14-Dec"))
        gov = df[df["Company"] == "Govindah Nutrition"].iloc[0]
        self.assertEqual(gov["Open"], "11-Dec")

    def test_gmp_percent_rounded_and_listing_math(self):
        df = self._run_offline()
        gov = df[df["Company"] == "Govindah Nutrition"].iloc[0]
        self.assertAlmostEqual(gov["GMP %"], 19.1, places=1)  # was 19.101123595505616
        self.assertEqual(gov["Expected Listing (₹)"], 212.0)  # 178 + 34
        self.assertEqual(gov["GMP (₹)"], 34.0)


class IpoStatusTests(unittest.TestCase):
    def _status(self):
        wanted = {}
        for node in ast.walk(ast.parse(SRC)):
            if isinstance(node, ast.FunctionDef) and node.name in ("_ipo_day", "_ipo_status"):
                wanted[node.name] = node
        self.assertEqual(set(wanted), {"_ipo_day", "_ipo_status"})
        g = {"re": re, "datetime": datetime, "today": date(2026, 12, 14)}
        for fname in ("_ipo_day", "_ipo_status"):
            exec(compile(ast.Module(body=[wanted[fname]], type_ignores=[]),
                         "<stockapp>", "exec"), g)
        return g["_ipo_status"]

    def test_open_upcoming_closed_by_dates(self):
        status = self._status()  # today = 14-Dec-2026
        self.assertEqual(status({"Open": "15-Dec", "Close": "17-Dec"}), "🔵 Upcoming")  # Paptech
        self.assertEqual(status({"Open": "11-Dec", "Close": "15-Dec"}), "🟢 Open")       # Govindah/Atomberg/OYO
        self.assertEqual(status({"Open": "10-Dec", "Close": "14-Dec"}), "🟢 Open")       # closes today
        self.assertEqual(status({"Open": "9-Dec", "Close": "11-Dec"}), "⚪ Closed")       # InCred
        self.assertEqual(status({"Open": "14-Dec", "Close": "16-Dec"}), "🟢 Open")       # opens today


if __name__ == "__main__":
    unittest.main()
