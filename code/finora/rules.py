"""Deterministic mandate rules (static and stateful)."""
from __future__ import annotations

from . import config as C


def static_rules(req: dict, profile: dict, blocked: set[str]) -> list[tuple[str, str]]:
    """Per-request checks that need no history. Any hit is a hard DENY."""
    hits = []
    if not req.get("mandate_valid", True):
        hits.append(("MANDATE_INVALID", C.DENY))
    if req["amount"] > profile["L_tx"]:
        hits.append(("PER_TX_LIMIT", C.DENY))
    if req["category"] not in profile["categories"]:
        hits.append(("CATEGORY_SCOPE", C.DENY))
    if req["merchant"] in blocked:
        hits.append(("BLOCKED_PAYEE", C.DENY))
    return hits


def stateful_rules(req: dict, profile: dict, feats: dict, strictness: float = 1.0,
                   params: dict | None = None) -> list[tuple[str, str]]:
    """Rolling-budget rules (hard) plus common soft heuristics (STEP_UP).

    `strictness` scales only the soft heuristics; >1 makes them fire more often.
    The rolling budgets come from the mandate and are never scaled.
    """
    p = dict(C.STATEFUL_DEFAULTS, **(params or {}))
    amt, L = req["amount"], profile["L_tx"]
    hits = []
    if feats["_spend_24h"] + amt > profile["B_day"]:
        hits.append(("DAILY_BUDGET", C.DENY))
    if feats["_spend_7d"] + amt > profile["B_week"]:
        hits.append(("WEEKLY_BUDGET", C.DENY))
    if feats["_cnt_1h"] + 1 > p["velocity_per_hour"] / strictness:
        hits.append(("VELOCITY", C.STEP_UP))
    near = min(p["near_limit_frac"] / strictness, 0.99)
    if amt >= near * L and feats["near_limit_24h"] >= p["near_limit_repeats_24h"] / strictness:
        hits.append(("REPEATED_NEAR_LIMIT", C.STEP_UP))
    if feats["merchant_new"] > 0 and amt > min(p["new_payee_high_value_frac"] / strictness, 0.99) * L:
        hits.append(("NEW_PAYEE_HIGH_VALUE", C.STEP_UP))
    return hits
