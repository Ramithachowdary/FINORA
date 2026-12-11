"""FastAPI service exposing the FINORA authorization engine (payments are simulated).

Run:  PYTHONPATH=code uvicorn api.app:app --reload
The service trains a model on seed-0 benchmark data at startup (about 20 s) unless
FINORA_NO_MODEL=1, in which case only rules and intent constraints are applied.
Mandates and history are held in memory; every decision is also logged to SQLite.
"""
from __future__ import annotations

import json
import os
import sqlite3
import time
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from finora import config as C
from finora.datagen import blocked_merchants
from finora.engine import FinoraEngine


class Mandate(BaseModel):
    agent_id: str
    per_tx_limit: float = Field(gt=0)
    daily_budget: float = Field(gt=0)
    weekly_budget: float = Field(gt=0)
    categories: list[str]


class PaymentRequest(BaseModel):
    agent_id: str
    amount: float = Field(gt=0)
    merchant: str
    category: str
    t: Optional[float] = Field(None, description="minutes since epoch of the simulation; default = now")
    mandate_valid: bool = True
    intent_id: str = ""
    intent_category: str = ""
    intent_max_total: Optional[float] = None
    intent_min_spec: Optional[float] = None
    intent_payee: str = ""
    item_spec: Optional[float] = None


class Decision(BaseModel):
    decision: Literal["APPROVE", "STEP_UP", "QUARANTINE", "DENY"]
    reasons: list[str]
    risk_score: Optional[float]
    latency_ms: float


def _build_engine() -> FinoraEngine:
    model, ts, tq, cond = None, 1.0, 1.0, "stateful_intent"
    if os.environ.get("FINORA_NO_MODEL") != "1":
        from finora.datagen import generate
        from finora.features import MODEL_FEATURES, build_feature_table
        from finora.model import RiskModel
        import numpy as np
        df, agents = generate(0)
        F = build_feature_table(df, agents)
        tr, va = (df.split == "train").to_numpy(), (df.split == "val").to_numpy()
        model = RiskModel("lgbm", MODEL_FEATURES, 0).fit(F[tr], df.label[tr], F[va], df.label[va])
        sv = model.predict(F[va & (df.label == 0).to_numpy()])
        ts, tq = float(np.quantile(sv, 1 - C.ML_STEPUP_RATE)), float(np.quantile(sv, 1 - C.ML_QUARANTINE_RATE))
        cond = "full"
    return FinoraEngine({}, blocked_merchants(), model, cond, ts, tq)


app = FastAPI(title="FINORA authorization service", version="0.1.0")
ENGINE = _build_engine()
DB = sqlite3.connect(os.environ.get("FINORA_DB", ":memory:"), check_same_thread=False)
DB.execute("CREATE TABLE IF NOT EXISTS decisions (ts REAL, agent_id TEXT, request TEXT, decision TEXT, reasons TEXT)")


@app.get("/health")
def health():
    return {"status": "ok", "condition": ENGINE.condition, "model": ENGINE.model is not None}


@app.post("/mandates")
def register_mandate(m: Mandate):
    ENGINE.store.profiles[m.agent_id] = dict(L_tx=m.per_tx_limit, B_day=m.daily_budget,
                                             B_week=m.weekly_budget, categories=set(m.categories))
    return {"registered": m.agent_id}


@app.post("/authorize", response_model=Decision)
def authorize(req: PaymentRequest):
    if req.agent_id not in ENGINE.store.profiles:
        raise HTTPException(404, "no mandate registered for this agent")
    r = req.model_dump()
    if r["t"] is None:
        r["t"] = time.time() / 60.0
    for k in ("intent_max_total", "intent_min_spec"):
        if r[k] is None:
            r[k] = float("nan")
    out = ENGINE.authorize(r)
    DB.execute("INSERT INTO decisions VALUES (?,?,?,?,?)",
               (time.time(), req.agent_id, json.dumps(req.model_dump()), out["decision"], json.dumps(out["reasons"])))
    DB.commit()
    return out


@app.get("/decisions/{agent_id}")
def history(agent_id: str, limit: int = 50):
    rows = DB.execute("SELECT ts, decision, reasons, request FROM decisions WHERE agent_id=? ORDER BY ts DESC LIMIT ?",
                      (agent_id, limit)).fetchall()
    return [{"ts": a, "decision": b, "reasons": json.loads(c), "request": json.loads(d)} for a, b, c, d in rows]
