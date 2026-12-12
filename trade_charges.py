"""Exact-ish Indian (Zerodha) round-trip charges + slippage calculator.

Shared by the live Risk Manager (trading_agents.run_risk_manager_agent)
and the walk-forward backtest (walk_forward_backtest.py) so both always
use identical cost assumptions.

Rates (Zerodha published schedule, equity):
  Brokerage   MIS: 0.03% or Rs 20 per executed order, whichever lower
              CNC: Rs 0 (free delivery)
  STT         MIS: 0.025% on sell side only
              CNC: 0.1% on both buy and sell
  Exchange txn (NSE): 0.00297% of turnover, both sides
  SEBI fee    Rs 10 per crore of turnover (0.0001%)
  Stamp duty  MIS: 0.003% on buy | CNC: 0.015% on buy
  GST         18% on (brokerage + exchange txn + SEBI fee)
  DP charge   CNC sell only: Rs 15.93 per scrip (approx; actual is per
              scrip per day, modelled here per round-trip exit)

Slippage is modelled separately from statutory charges: an adverse
0.1% (default) is applied to each leg's traded price.
"""

from __future__ import annotations

GST_RATE = 0.18
SEBI_RATE = 0.000001          # Rs 10 / crore = 0.0001%
EXCHANGE_RATE = 0.0000297     # 0.00297%
STT_MIS_SELL = 0.00025        # 0.025%
STT_CNC = 0.001               # 0.1% both sides
STAMP_MIS_BUY = 0.00003       # 0.003%
STAMP_CNC_BUY = 0.00015       # 0.015%
DP_CHARGE_CNC = 15.93         # Rs per scrip on sell (CNC only)
BROKERAGE_MIS_PCT = 0.0003    # 0.03%
BROKERAGE_MIS_CAP = 20.0      # Rs per executed order
DEFAULT_SLIPPAGE_PCT = 0.1    # % per leg, adverse


def _norm_product(product: str) -> str:
    p = str(product or "CNC").strip().upper()
    return "MIS" if p == "MIS" else "CNC"


def leg_charges(*, side: str, price: float, qty: int, product: str) -> dict[str, float]:
    """Charges for ONE executed leg. side: 'BUY' or 'SELL'."""
    prod = _norm_product(product)
    turnover = float(price) * int(qty)
    if turnover <= 0 or qty <= 0:
        return {"brokerage": 0.0, "stt": 0.0, "exchange": 0.0, "sebi": 0.0,
                "stamp": 0.0, "gst": 0.0, "dp": 0.0, "total": 0.0}

    is_buy = str(side).upper().startswith("B")
    brokerage = min(BROKERAGE_MIS_CAP, turnover * BROKERAGE_MIS_PCT) if prod == "MIS" else 0.0
    if prod == "MIS":
        stt = 0.0 if is_buy else turnover * STT_MIS_SELL
        stamp = turnover * STAMP_MIS_BUY if is_buy else 0.0
    else:
        stt = turnover * STT_CNC
        stamp = turnover * STAMP_CNC_BUY if is_buy else 0.0
    exchange = turnover * EXCHANGE_RATE
    sebi = turnover * SEBI_RATE
    gst = (brokerage + exchange + sebi) * GST_RATE
    dp = DP_CHARGE_CNC if (prod == "CNC" and not is_buy) else 0.0
    total = brokerage + stt + exchange + sebi + stamp + gst + dp
    return {
        "brokerage": brokerage, "stt": stt, "exchange": exchange,
        "sebi": sebi, "stamp": stamp, "gst": gst, "dp": dp, "total": total,
    }


def roundtrip_costs(
    *,
    side: str,
    entry: float,
    exit_price: float,
    qty: int,
    product: str,
    slippage_pct: float = DEFAULT_SLIPPAGE_PCT,
) -> dict[str, float]:
    """All-in round-trip cost for one completed trade.

    side = position direction ('BUY' long / 'SELL' short). entry/exit are
    the *intended* (pre-slippage) prices. Returns statutory charges,
    slippage cost in Rs, and combined total cost in Rs.
    """
    prod = _norm_product(product)
    slip = max(0.0, float(slippage_pct)) / 100.0
    long_side = str(side).upper().startswith("B") or str(side).upper() == "HOLD"

    # Effective traded prices: adverse slippage on BOTH legs.
    if long_side:  # buy entry, sell exit
        eff_entry = entry * (1 + slip)
        eff_exit = exit_price * (1 - slip)
        entry_leg, exit_leg = leg_charges(side="BUY", price=eff_entry, qty=qty, product=prod), \
            leg_charges(side="SELL", price=eff_exit, qty=qty, product=prod)
    else:          # sell (short) entry, buy exit
        eff_entry = entry * (1 - slip)
        eff_exit = exit_price * (1 + slip)
        entry_leg, exit_leg = leg_charges(side="SELL", price=eff_entry, qty=qty, product=prod), \
            leg_charges(side="BUY", price=eff_exit, qty=qty, product=prod)

    charges = entry_leg["total"] + exit_leg["total"]
    slippage_cost = (abs(eff_entry - entry) + abs(eff_exit - exit_price)) * int(qty)
    breakdown = {
        "brokerage": entry_leg["brokerage"] + exit_leg["brokerage"],
        "stt": entry_leg["stt"] + exit_leg["stt"],
        "exchange": entry_leg["exchange"] + exit_leg["exchange"],
        "sebi": entry_leg["sebi"] + exit_leg["sebi"],
        "stamp": entry_leg["stamp"] + exit_leg["stamp"],
        "gst": entry_leg["gst"] + exit_leg["gst"],
        "dp": entry_leg["dp"] + exit_leg["dp"],
    }
    return {
        "charges": round(charges, 2),
        "slippage_cost": round(slippage_cost, 2),
        "total_cost": round(charges + slippage_cost, 2),
        "effective_entry": round(eff_entry, 2),
        "effective_exit": round(eff_exit, 2),
        **{k: round(v, 2) for k, v in breakdown.items()},
    }
