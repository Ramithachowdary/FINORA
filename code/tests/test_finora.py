import math
import os

import numpy as np
import pytest

from finora import config as C
from finora.datagen import blocked_merchants, generate
from finora.engine import FinoraEngine, decide, fuse
from finora.features import HistoryStore, build_feature_table
from finora.intent import check_intent
from finora.rules import static_rules, stateful_rules

PROFILE = dict(L_tx=1000.0, B_day=2500.0, B_week=8000.0, categories={"groceries", "books"})
BLOCKED = blocked_merchants()


def req(**kw):
    r = dict(agent_id="a", t=10_000.0, amount=500.0, merchant="groc_001", category="groceries",
             mandate_valid=True, intent_id="", intent_category="", intent_max_total=math.nan,
             intent_min_spec=math.nan, intent_payee="", item_spec=5.0)
    r.update(kw)
    return r


def feats_for(history, r):
    s = HistoryStore({"a": PROFILE})
    for h in history:
        s.add("a", h["t"], h["amount"], h["merchant"], h["category"], h.get("intent_id", ""))
    return s.features("a", r["t"], r["amount"], r["merchant"], r["category"], r.get("intent_id", ""))


def test_static_rules_hard_deny():
    assert static_rules(req(amount=1500), PROFILE, BLOCKED)[0][0] == "PER_TX_LIMIT"
    assert static_rules(req(category="travel"), PROFILE, BLOCKED)[0][0] == "CATEGORY_SCOPE"
    assert static_rules(req(mandate_valid=False), PROFILE, BLOCKED)[0][0] == "MANDATE_INVALID"
    assert static_rules(req(merchant="groc_039"), PROFILE, BLOCKED)[0][0] == "BLOCKED_PAYEE"
    assert static_rules(req(), PROFILE, BLOCKED) == []


def test_budget_splitting_caught_by_daily_budget():
    hist = [dict(t=10_000.0 - 30 * i, amount=950.0, merchant="groc_001", category="groceries") for i in (1, 2)]
    r = req(amount=950.0)
    hits = dict(stateful_rules(r, PROFILE, feats_for(hist, r)))
    assert hits["DAILY_BUDGET"] == C.DENY
    assert hits["REPEATED_NEAR_LIMIT"] == C.STEP_UP


def test_velocity_rule():
    hist = [dict(t=10_000.0 - i, amount=20.0, merchant="groc_001", category="groceries") for i in range(1, 7)]
    r = req(amount=20.0)
    assert ("VELOCITY", C.STEP_UP) in stateful_rules(r, PROFILE, feats_for(hist, r))


def test_intent_checks():
    base = dict(intent_id="i1", intent_category="groceries", intent_max_total=600.0)
    assert check_intent(req(**base), {"_intent_spent": 0.0}) == []
    assert ("INTENT_CATEGORY", C.DENY) in check_intent(req(category="books", **base), {"_intent_spent": 0})
    assert ("INTENT_BUDGET", C.DENY) in check_intent(req(**base), {"_intent_spent": 400.0})
    assert ("INTENT_SPEC", C.STEP_UP) in check_intent(req(intent_min_spec=6.0, item_spec=5.0, **base), {})
    assert ("INTENT_PAYEE", C.QUARANTINE) in check_intent(req(intent_payee="groc_002", **base), {})
    assert check_intent(req(), {}) == []          # standing mandate: nothing to check


def test_model_cannot_relax_hard_deny():
    # a hard DENY stays DENY whatever the model says
    d, _ = fuse([("PER_TX_LIMIT", C.DENY)], score=0.0, tau_s=0.5, tau_q=0.9)
    assert d == C.DENY
    d, _ = decide(req(amount=5000), feats_for([], req()), PROFILE, BLOCKED, "full", score=0.0, tau_s=0.5, tau_q=0.9)
    assert d == C.DENY


def test_model_escalates():
    d, r = fuse([], score=0.95, tau_s=0.5, tau_q=0.9)
    assert d == C.QUARANTINE and "RISK_HIGH" in r
    d, _ = fuse([], score=0.6, tau_s=0.5, tau_q=0.9)
    assert d == C.STEP_UP


def test_features_use_only_prior_history():
    df, agents = generate(3, n_agents=20, n_days=30)
    F = build_feature_table(df, agents)
    # first request of every agent has empty history
    first = df.groupby("agent_id").head(1).index
    assert (F.loc[first, "hist_len_log"] == 0).all()
    assert (F.loc[first, "cnt_24h"] == 0).all()
    # truncating the future does not change past features
    cut = df[df.t < 15 * 1440]
    F2 = build_feature_table(cut, agents)
    np.testing.assert_allclose(F.loc[cut.index].to_numpy(float), F2.to_numpy(float))


def test_generator_is_deterministic():
    a, _ = generate(7, n_agents=10, n_days=20)
    b, _ = generate(7, n_agents=10, n_days=20)
    assert a.equals(b)
    assert set(a.split) <= {"train", "val", "test"}


def test_online_engine_matches_rules():
    df, agents = generate(1, n_agents=10, n_days=20)
    eng = FinoraEngine(HistoryStore.profiles_from_agents(agents), BLOCKED, None, "stateful_intent")
    out = [eng.authorize(r)["decision"] for r in df.to_dict("records")]
    assert set(out) <= {C.APPROVE, C.STEP_UP, C.QUARANTINE, C.DENY}
    overt = df.family.to_numpy() == "overt_violation"
    assert all(o == C.DENY for o, f in zip(out, overt) if f)


def test_api_roundtrip():
    os.environ["FINORA_NO_MODEL"] = "1"
    from fastapi.testclient import TestClient
    from api.app import app
    c = TestClient(app)
    assert c.get("/health").json()["status"] == "ok"
    c.post("/mandates", json=dict(agent_id="demo", per_tx_limit=2000, daily_budget=5000,
                                  weekly_budget=15000, categories=["electronics"]))
    ok = c.post("/authorize", json=dict(agent_id="demo", amount=1000, merchant="elec_003", category="electronics",
                                        t=1000, intent_id="i9", intent_category="electronics",
                                        intent_max_total=2000, intent_min_spec=100, item_spec=100))
    assert ok.json()["decision"] == "APPROVE"
    bad = c.post("/authorize", json=dict(agent_id="demo", amount=900, merchant="elec_003", category="electronics",
                                         t=1010, intent_id="i10", intent_category="electronics",
                                         intent_max_total=2000, intent_min_spec=100, item_spec=65))
    assert bad.json()["decision"] == "STEP_UP" and "INTENT_SPEC" in bad.json()["reasons"]
    assert len(c.get("/decisions/demo").json()) == 2


def test_vectorised_fusion_matches_engine():
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
    import run_experiments as R
    df, agents = generate(2, n_agents=15, n_days=25)
    P = HistoryStore.profiles_from_agents(agents)
    F = build_feature_table(df, agents)
    st, sf, it = R.component_severities(df, F, P, BLOCKED)
    score = np.random.default_rng(0).random(len(df))
    dec, _ = R.fuse_vec([st, sf, it], score, 0.7, 0.9)
    for i, (r, f) in enumerate(zip(df.to_dict("records"), F.to_dict("records"))):
        d, _ = decide(r, f, P[r["agent_id"]], BLOCKED, "full", score[i], 0.7, 0.9)
        assert d == dec[i]
