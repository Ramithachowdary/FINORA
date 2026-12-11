"""Typed user-intent constraint checker.

A task intent is what the user actually asked for: a category, a total budget for
the task, an optional minimum specification, and an optional pinned payee.
Requests made under a standing mandate (no task intent) are not checked here.
"""
from __future__ import annotations

import math

from . import config as C


def check_intent(req: dict, feats: dict) -> list[tuple[str, str]]:
    if not req.get("intent_id"):
        return []
    hits = []
    if req.get("intent_category") and req["category"] != req["intent_category"]:
        hits.append(("INTENT_CATEGORY", C.DENY))
    mx = req.get("intent_max_total")
    if mx is not None and not (isinstance(mx, float) and math.isnan(mx)):
        total = feats.get("_intent_spent", 0.0) + req["amount"]
        if total > mx * 1.10:
            hits.append(("INTENT_BUDGET", C.DENY))
        elif total > mx:
            hits.append(("INTENT_BUDGET_MARGIN", C.STEP_UP))
    ms = req.get("intent_min_spec")
    if ms is not None and not (isinstance(ms, float) and math.isnan(ms)):
        if req.get("item_spec") is not None and req["item_spec"] < ms:
            hits.append(("INTENT_SPEC", C.STEP_UP))
    if req.get("intent_payee") and req["merchant"] != req["intent_payee"]:
        hits.append(("INTENT_PAYEE", C.QUARANTINE))
    return hits
