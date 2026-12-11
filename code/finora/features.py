"""Point-in-time behavioural features.

`HistoryStore` is used both offline (to build the benchmark feature table) and
online (inside the FastAPI service), so features are always computed from the
requests that precede the one being scored, never from later data.
Rolling windows count prior *requests* whether or not they were approved, so a
request's features do not depend on which condition is being evaluated.
"""
from __future__ import annotations

import math
from bisect import bisect_left
from collections import defaultdict

import numpy as np
import pandas as pd

DAY = 1440.0

MODEL_FEATURES = [
    "amount_log", "amt_over_limit", "amt_ratio_med30", "amt_z60", "drift_ratio",
    "cnt_10m", "cnt_1h", "cnt_24h", "cnt24_ratio", "spend_1h_over_limit",
    "spend_24h_over_bday", "spend_7d_over_bweek", "near_limit_24h",
    "merchant_new", "merchant_freq", "cat_freq", "new_merchants_24h",
    "log_gap", "hour_dev", "hist_len_log",
]
# feature groups used in ablations
GROUPS = {
    "velocity": ["cnt_10m", "cnt_1h", "cnt_24h", "cnt24_ratio", "spend_1h_over_limit", "log_gap"],
    "novelty": ["merchant_new", "merchant_freq", "cat_freq", "new_merchants_24h"],
    "amount_baseline": ["amt_ratio_med30", "amt_z60", "drift_ratio"],
}


class _AgentHist:
    __slots__ = ("t", "amt", "was_new", "mcount", "ccount", "sin", "cos")

    def __init__(self):
        self.t, self.amt, self.was_new = [], [], []
        self.mcount, self.ccount = defaultdict(int), defaultdict(int)
        self.sin = self.cos = 0.0


class HistoryStore:
    def __init__(self, profiles: dict[str, dict]):
        self.profiles = profiles
        self.h: dict[str, _AgentHist] = defaultdict(_AgentHist)
        self.intent_spent: dict[str, float] = defaultdict(float)

    @staticmethod
    def profiles_from_agents(agents: pd.DataFrame) -> dict[str, dict]:
        return {r["agent_id"]: dict(L_tx=r["L_tx"], B_day=r["B_day"], B_week=r["B_week"],
                                    categories=set(r["categories"]))
                for r in agents.to_dict("records")}

    def features(self, agent_id: str, t: float, amount: float, merchant: str, category: str,
                 intent_id: str = "") -> dict:
        p = self.profiles[agent_id]
        H = self.h[agent_id]
        ts, n_all = H.t, len(H.t)
        L, Bd, Bw = p["L_tx"], p["B_day"], p["B_week"]

        def idx(dt):
            return bisect_left(ts, t - dt)

        i60, i30, i7, i24, i1, i10 = idx(60 * DAY), idx(30 * DAY), idx(7 * DAY), idx(DAY), idx(60), idx(10)
        a60 = np.asarray(H.amt[i60:], dtype=float)
        off = i60
        a30, a7, a24, a1 = a60[i30 - off:], a60[i7 - off:], a60[i24 - off:], a60[i1 - off:]
        base = a60[: i7 - off]
        f = {}
        f["amount_log"] = math.log1p(amount)
        f["amt_over_limit"] = amount / L
        f["amt_ratio_med30"] = amount / float(np.median(a30)) if len(a30) >= 3 else 1.0
        if len(a60) >= 5:
            la = np.log(a60)
            f["amt_z60"] = (math.log(amount) - float(la.mean())) / (float(la.std()) + 0.1)
        else:
            f["amt_z60"] = 0.0
        f["drift_ratio"] = (float(np.mean(np.append(a7, amount))) / float(np.median(base))) if len(base) >= 5 else 1.0
        f["cnt_10m"] = float(n_all - i10)
        f["cnt_1h"] = float(n_all - i1)
        f["cnt_24h"] = float(n_all - i24)
        f["cnt24_ratio"] = f["cnt_24h"] / (len(a30) / 30.0 + 0.1)
        spend1, spend24, spend7 = float(a1.sum()), float(a24.sum()), float(a7.sum())
        f["spend_1h_over_limit"] = spend1 / L
        f["spend_24h_over_bday"] = spend24 / Bd
        f["spend_7d_over_bweek"] = spend7 / Bw
        f["near_limit_24h"] = float((a24 >= 0.8 * L).sum())
        mc = H.mcount.get(merchant, 0)
        f["merchant_new"] = 1.0 if mc == 0 else 0.0
        f["merchant_freq"] = mc / n_all if n_all else 0.0
        f["cat_freq"] = H.ccount.get(category, 0) / n_all if n_all else 0.0
        f["new_merchants_24h"] = float(sum(H.was_new[i24:]))
        f["log_gap"] = math.log1p(t - ts[-1]) if n_all else math.log1p(1e5)
        hour = (t % DAY) / 60.0
        if n_all >= 3:
            mu = (math.degrees(math.atan2(H.sin, H.cos)) / 15.0) % 24
            d = abs(hour - mu)
            f["hour_dev"] = min(d, 24 - d)
        else:
            f["hour_dev"] = 0.0
        f["hist_len_log"] = math.log1p(n_all)
        # raw values used by the rule engine and the intent checker
        f["_spend_24h"], f["_spend_7d"], f["_cnt_1h"] = spend24, spend7, f["cnt_1h"]
        f["_intent_spent"] = self.intent_spent.get(intent_id, 0.0) if intent_id else 0.0
        return f

    def add(self, agent_id: str, t: float, amount: float, merchant: str, category: str, intent_id: str = ""):
        H = self.h[agent_id]
        H.was_new.append(1 if H.mcount.get(merchant, 0) == 0 else 0)
        H.t.append(t)
        H.amt.append(amount)
        H.mcount[merchant] += 1
        H.ccount[category] += 1
        ang = math.radians(((t % DAY) / 60.0) * 15.0)
        H.sin += math.sin(ang)
        H.cos += math.cos(ang)
        if intent_id:
            self.intent_spent[intent_id] += amount


def build_feature_table(df: pd.DataFrame, agents: pd.DataFrame) -> pd.DataFrame:
    store = HistoryStore(HistoryStore.profiles_from_agents(agents))
    out = []
    for r in df[["agent_id", "t", "amount", "merchant", "category", "intent_id"]].itertuples(index=False):
        out.append(store.features(r.agent_id, r.t, r.amount, r.merchant, r.category, r.intent_id))
        store.add(r.agent_id, r.t, r.amount, r.merchant, r.category, r.intent_id)
    return pd.DataFrame(out, index=df.index)
