"""Decision fusion: rules, intent constraints and learned risk -> one of four decisions.

Invariant: the learned score can only escalate a decision. A hard DENY from the
mandate rules (or a hard intent violation) can never be relaxed by the model.
"""
from __future__ import annotations

import time

from . import config as C
from .features import HistoryStore
from .intent import check_intent
from .rules import static_rules, stateful_rules

CONDITIONS = {
    #  name                 static stateful behaviour intent
    "static":              (True, False, False, False),
    "stateful":            (True, True, False, False),
    "stateful_behaviour":  (True, True, True, False),
    "full":                (True, True, True, True),
    "stateful_intent":     (True, True, False, True),   # ablation
    "ml_only":             (False, False, True, False),  # ablation: no hard policy at all
}


def fuse(hits: list[tuple[str, str]], score: float | None, tau_s: float, tau_q: float):
    decision = C.APPROVE
    reasons = [h[0] for h in hits]
    for _, d in hits:
        if C.SEVERITY[d] > C.SEVERITY[decision]:
            decision = d
    if score is not None:
        ml = C.APPROVE
        if score >= tau_q:
            ml = C.QUARANTINE
            reasons.append("RISK_HIGH")
        elif score >= tau_s:
            ml = C.STEP_UP
            reasons.append("RISK_ELEVATED")
        if C.SEVERITY[ml] > C.SEVERITY[decision]:   # escalate only
            decision = ml
    return decision, reasons


def decide(req: dict, feats: dict, profile: dict, blocked: set[str], condition: str,
           score: float | None = None, tau_s: float = 1.0, tau_q: float = 1.0,
           strictness: float = 1.0):
    use_static, use_stateful, use_beh, use_intent = CONDITIONS[condition]
    hits = []
    if use_static:
        hits += static_rules(req, profile, blocked)
    if use_stateful:
        hits += stateful_rules(req, profile, feats, strictness)
    if use_intent:
        hits += check_intent(req, feats)
    return fuse(hits, score if use_beh else None, tau_s, tau_q)


def rank_score(decision_from_rules: str, score: float | None) -> float:
    """Single ranking score for PR-AUC: rule severity first, model score breaks ties."""
    return C.SEVERITY[decision_from_rules] + (score if score is not None else 0.0)


class FinoraEngine:
    """Online engine used by the API and the latency benchmark."""

    def __init__(self, profiles: dict, blocked: set[str], model=None, condition: str = "full",
                 tau_s: float = 1.0, tau_q: float = 1.0):
        self.store = HistoryStore(profiles)
        self.blocked, self.model, self.condition = blocked, model, condition
        self.tau_s, self.tau_q = tau_s, tau_q

    def observe(self, req: dict):
        self.store.add(req["agent_id"], req["t"], req["amount"], req["merchant"], req["category"],
                       req.get("intent_id", ""))

    def authorize(self, req: dict) -> dict:
        t0 = time.perf_counter()
        prof = self.store.profiles[req["agent_id"]]
        feats = self.store.features(req["agent_id"], req["t"], req["amount"], req["merchant"],
                                    req["category"], req.get("intent_id", ""))
        use_beh = CONDITIONS[self.condition][2]
        score = self.model.predict_one(feats) if (use_beh and self.model is not None) else None
        decision, reasons = decide(req, feats, prof, self.blocked, self.condition, score,
                                   self.tau_s, self.tau_q)
        self.observe(req)
        return {"decision": decision, "reasons": reasons, "risk_score": score,
                "latency_ms": (time.perf_counter() - t0) * 1000.0}
