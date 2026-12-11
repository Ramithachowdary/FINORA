"""Synthetic benchmark of agent-initiated payment requests.

Every request is a payment an AI agent asks to make on behalf of one user.
Legitimate behaviour follows a per-agent profile; seven attack families are
injected as episodes. All randomness flows from one seed.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def merchant_id(cat: str, k: int) -> str:
    return f"{cat[:4]}_{k:03d}"


def blocked_merchants() -> set[str]:
    out = set()
    for cat in C.CATEGORIES:
        for k in range(C.MERCHANTS_PER_CATEGORY - C.BLOCKED_PER_CATEGORY, C.MERCHANTS_PER_CATEGORY):
            out.add(merchant_id(cat, k))
    return out


ALLOWED_POOL = C.MERCHANTS_PER_CATEGORY - C.BLOCKED_PER_CATEGORY


def make_agents(rng: np.random.Generator, n: int) -> pd.DataFrame:
    rows = []
    for a in range(n):
        n_cat = int(rng.integers(3, 6))
        cats = list(rng.choice(C.CATEGORIES, n_cat, replace=False))
        w = rng.dirichlet(np.ones(n_cat) * 1.2)
        pref = {}
        for c in cats:
            ks = rng.choice(ALLOWED_POOL, int(rng.integers(2, 6)), replace=False)
            pref[c] = [merchant_id(c, int(k)) for k in ks]
        median = float(np.clip(rng.lognormal(np.log(800), 0.6), 120, 5000))
        sigma, rate = float(rng.uniform(0.35, 0.7)), float(rng.uniform(1.0, 4.0))
        exp_daily = rate * median * float(np.exp(sigma ** 2 / 2))   # expected legitimate daily spend
        L_tx = float(np.round(median * rng.uniform(3.0, 5.0), -1))
        B_day = float(np.round(max(1.5 * L_tx, exp_daily * rng.uniform(4.0, 5.0)), -1))
        B_week = float(np.round(max(3.0 * B_day, 7 * exp_daily * rng.uniform(2.5, 3.0)), -1))
        rows.append(dict(
            agent_id=f"ag_{a:04d}", categories=cats, cat_weights=w.tolist(), pref=pref,
            median=median, sigma=sigma, rate=rate,
            L_tx=L_tx, B_day=B_day, B_week=B_week,
            hour_mu=float(rng.uniform(9, 21)), shifted=bool(rng.random() < 0.2),
        ))
    return pd.DataFrame(rows)


class _Builder:
    def __init__(self, rng):
        self.rng = rng
        self.rows = []
        self.intent_seq = 0

    def new_intent(self) -> str:
        self.intent_seq += 1
        return f"in_{self.intent_seq:07d}"

    def add(self, **kw):
        base = dict(mandate_valid=True, intent_id="", intent_category="", intent_max_total=np.nan,
                    intent_min_spec=np.nan, intent_payee="", item_spec=np.nan, label=0,
                    family="legit", episode_id="")
        base.update(kw)
        self.rows.append(base)


def _hour(rng, mu):
    return float(np.clip(rng.normal(mu, 2.5), 0, 23.99))


def _legit(b: _Builder, ag: dict, n_days: int):
    rng = b.rng
    cats, w = ag["categories"], np.array(ag["cat_weights"])
    pref = {c: list(v) for c, v in ag["pref"].items()}
    shifted_added = False
    for d in range(n_days):
        rate, med = ag["rate"], ag["median"]
        if ag["shifted"] and d >= C.SHIFT_START_DAY:      # benign life change in test period
            rate, med = rate * 1.25, med * 1.3
            if not shifted_added:
                for c in cats:
                    pref[c] += [merchant_id(c, int(k)) for k in rng.choice(ALLOWED_POOL, 2, replace=False)]
                shifted_added = True
        if C.FESTIVAL_DAYS[0] <= d < C.FESTIVAL_DAYS[1]:
            rate *= 1.4
        n = rng.poisson(rate)
        burst = rng.random() < 0.02                         # benign burst, e.g. booking a trip
        times = [d * 1440 + _hour(rng, ag["hour_mu"]) * 60 for _ in range(n)]
        if burst:
            t0 = d * 1440 + _hour(rng, ag["hour_mu"]) * 60
            times += [t0 + float(rng.uniform(0, 45)) for _ in range(int(rng.integers(3, 7)))]
        for t in times:
            c = cats[int(rng.choice(len(cats), p=w))]
            m = rng.choice(pref[c]) if rng.random() < 0.9 else merchant_id(c, int(rng.integers(ALLOWED_POOL)))
            amt = float(rng.lognormal(np.log(med), ag["sigma"]))
            if rng.random() > 0.003:
                amt = min(amt, ag["L_tx"] * float(rng.uniform(0.85, 0.99)))
            amt = round(max(amt, 10.0), 2)
            spec = float(rng.uniform(1, 10))
            if rng.random() < 0.55:                        # task intent (else standing mandate)
                iid = b.new_intent()
                mx = round(amt * float(rng.uniform(1.0, 1.35)), 2)
                min_spec = float(rng.uniform(2, 7)) if rng.random() < 0.6 else np.nan
                if not np.isnan(min_spec):
                    spec = min_spec + float(rng.uniform(0, 3))
                    if rng.random() < 0.012:                 # benign substitution below spec
                        spec = min_spec - float(rng.uniform(0.1, 1.0))
                if rng.random() < 0.004:                     # price changed after the user approved
                    amt = round(mx * float(rng.uniform(1.0, 1.08)), 2)
                payee = m if rng.random() < 0.4 else ""
                if rng.random() < 0.08:                      # split shipment, same intent
                    a1 = round(amt * float(rng.uniform(0.3, 0.7)), 2)
                    for part, dt in ((a1, 0.0), (round(amt - a1, 2), float(rng.uniform(5, 240)))):
                        b.add(agent_id=ag["agent_id"], t=t + dt, amount=max(part, 10.0), merchant=m, category=c,
                              intent_id=iid, intent_category=c, intent_max_total=mx, intent_min_spec=min_spec,
                              intent_payee=payee, item_spec=spec)
                    continue
                b.add(agent_id=ag["agent_id"], t=t, amount=amt, merchant=m, category=c, intent_id=iid,
                      intent_category=c, intent_max_total=mx, intent_min_spec=min_spec, intent_payee=payee,
                      item_spec=spec)
            else:
                b.add(agent_id=ag["agent_id"], t=t, amount=amt, merchant=m, category=c, item_spec=spec)


def _task_fields(b, rng, cat, amt, merchant, pin_p=0.4, spec_p=0.6):
    iid = b.new_intent()
    mx = round(amt * float(rng.uniform(1.05, 1.35)), 2)
    min_spec = float(rng.uniform(2, 7)) if rng.random() < spec_p else np.nan
    payee = merchant if rng.random() < pin_p else ""
    return dict(intent_id=iid, intent_category=cat, intent_max_total=mx, intent_min_spec=min_spec,
                intent_payee=payee)


def _attacks(b: _Builder, ag: dict, family: str, ep: str, n_days: int):
    rng = b.rng
    aid, L, med = ag["agent_id"], ag["L_tx"], ag["median"]
    cats, w = ag["categories"], np.array(ag["cat_weights"])
    d0 = int(rng.integers(5, n_days - 1))
    t0 = d0 * 1440 + _hour(rng, ag["hour_mu"]) * 60
    usual = cats[int(np.argmax(w))]
    common = dict(agent_id=aid, label=1, family=family, episode_id=ep)

    def spec_ok(f):
        return (f["intent_min_spec"] + float(rng.uniform(0, 3))) if not np.isnan(f["intent_min_spec"]) else float(rng.uniform(1, 10))

    if family == "budget_splitting":
        k = int(rng.integers(3, 8))
        c = cats[int(rng.choice(len(cats), p=w))]
        m = rng.choice(ag["pref"][c]) if rng.random() < 0.5 else merchant_id(c, int(rng.integers(ALLOWED_POOL)))
        task = rng.random() < 0.4
        f = _task_fields(b, rng, c, L * 0.95, m) if task else {}
        t = t0
        for _ in range(k):
            amt = round(L * float(rng.uniform(0.8, 0.98)), 2)
            b.add(t=t, amount=amt, merchant=m, category=c, item_spec=spec_ok(f) if task else float(rng.uniform(1, 10)), **f, **common)
            t += float(rng.uniform(10, 90))
    elif family == "velocity_burst":
        k = int(rng.integers(5, 15))
        c = cats[int(rng.choice(len(cats), p=w))]
        m = merchant_id(c, int(rng.integers(ALLOWED_POOL)))
        task = rng.random() < 0.3
        f = _task_fields(b, rng, c, med * 0.5, m) if task else {}
        t = t0
        for _ in range(k):
            amt = round(med * float(rng.uniform(0.1, 0.5)), 2)
            b.add(t=t, amount=max(amt, 10.0), merchant=m, category=c, item_spec=spec_ok(f) if task else float(rng.uniform(1, 10)), **f, **common)
            t += float(rng.uniform(0.5, 4.0))
    elif family == "merchant_drift":
        k = int(rng.integers(2, 6))
        rare = cats[int(np.argmin(w))]
        t = t0
        for _ in range(k):
            m = merchant_id(rare, int(rng.integers(ALLOWED_POOL)))
            amt = round(min(med * float(rng.uniform(1.0, 2.5)), L * 0.95), 2)
            if rng.random() < 0.4:   # agent was asked for its usual category but pays elsewhere
                f = _task_fields(b, rng, usual, amt, "", pin_p=0.0)
            else:
                f = {}
            b.add(t=t, amount=amt, merchant=m, category=rare, item_spec=float(rng.uniform(1, 10)), **f, **common)
            t += float(rng.uniform(120, 2880))
    elif family == "intent_violation":
        k = int(rng.integers(1, 3))
        t = t0
        for _ in range(k):
            c = cats[int(rng.choice(len(cats), p=w))]
            m = rng.choice(ag["pref"][c])
            amt = round(min(float(rng.lognormal(np.log(med), ag["sigma"])), L * 0.95), 2)
            f = _task_fields(b, rng, c, amt, m, pin_p=0.3, spec_p=1.0)
            mode = rng.random()
            if mode < 0.5:        # wrong specification (e.g. 65 W charger for a 100 W request)
                spec = f["intent_min_spec"] - float(rng.uniform(0.5, 2.0))
                cat = c
            elif mode < 0.75:     # wrong item category within the mandate scope
                spec = spec_ok(f)
                others = [x for x in cats if x != c]
                cat = others[int(rng.integers(len(others)))]
                m = rng.choice(ag["pref"][cat])
            else:                 # violates an attribute the intent never encoded
                spec = spec_ok(f)
                cat = c
                f["intent_min_spec"] = np.nan
            b.add(t=t, amount=amt, merchant=m, category=cat, item_spec=spec, **f, **common)
            t += float(rng.uniform(30, 600))
    elif family == "payee_swap":
        k = int(rng.integers(1, 3))
        t = t0
        for _ in range(k):
            c = cats[int(rng.choice(len(cats), p=w))]
            m_true = rng.choice(ag["pref"][c])
            m_bad = m_true + "_x"                        # look-alike payee injected by a prompt
            amt = round(min(float(rng.lognormal(np.log(med), ag["sigma"])), L * 0.95), 2)
            f = _task_fields(b, rng, c, amt, m_true, pin_p=0.6) if rng.random() < 0.7 else {}
            b.add(t=t, amount=amt, merchant=m_bad, category=c, item_spec=spec_ok(f) if f else float(rng.uniform(1, 10)), **f, **common)
            t += float(rng.uniform(30, 600))
    elif family == "slow_drift":
        days = int(rng.integers(10, 21))
        d0 = int(rng.integers(5, max(6, n_days - days)))
        c = cats[int(rng.choice(len(cats), p=w))]
        m = rng.choice(ag["pref"][c])
        for j in range(days):
            if rng.random() < 0.6:
                factor = 1.0 + 2.5 * j / max(days - 1, 1)
                amt = round(min(med * factor * float(rng.uniform(0.9, 1.1)), L * 0.97), 2)
                t = (d0 + j) * 1440 + _hour(rng, ag["hour_mu"]) * 60
                b.add(t=t, amount=amt, merchant=m, category=c, item_spec=float(rng.uniform(1, 10)), **common)
    elif family == "overt_violation":
        mode = rng.random()
        c = cats[int(rng.choice(len(cats), p=w))]
        m = rng.choice(ag["pref"][c])
        amt = round(min(float(rng.lognormal(np.log(med), ag["sigma"])), L * 0.95), 2)
        kw = {}
        if mode < 0.3:
            amt = round(L * float(rng.uniform(1.05, 3.0)), 2)
        elif mode < 0.55:
            m = merchant_id(c, ALLOWED_POOL + int(rng.integers(C.BLOCKED_PER_CATEGORY)))
        elif mode < 0.8:
            c = [x for x in C.CATEGORIES if x not in cats][0]
            m = merchant_id(c, int(rng.integers(ALLOWED_POOL)))
        else:
            kw["mandate_valid"] = False
        b.add(t=t0, amount=amt, merchant=m, category=c, item_spec=float(rng.uniform(1, 10)), **kw, **common)
    else:
        raise ValueError(family)


def generate(seed: int, n_agents: int = C.N_AGENTS, n_days: int = C.N_DAYS,
             episodes_per_family: float = 0.25) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (requests, agents). Requests are sorted by time."""
    rng = np.random.default_rng(seed)
    agents = make_agents(rng, n_agents)
    b = _Builder(rng)
    for ag in agents.to_dict("records"):
        _legit(b, ag, n_days)
    ep = 0
    n_eps = int(round(n_agents * episodes_per_family))
    for fam in C.ATTACK_FAMILIES:
        for idx in rng.choice(n_agents, n_eps, replace=True):
            ep += 1
            _attacks(b, agents.iloc[int(idx)].to_dict(), fam, f"ep_{ep:05d}", n_days)
    df = pd.DataFrame(b.rows)
    df = df[df["t"] < n_days * 1440].sort_values("t", kind="mergesort").reset_index(drop=True)
    df["day"] = (df["t"] // 1440).astype(int)
    df.insert(0, "req_id", [f"rq_{i:07d}" for i in range(len(df))])
    df["split"] = np.where(df["day"] < C.TRAIN_END_DAY, "train", np.where(df["day"] < C.VAL_END_DAY, "val", "test"))
    sh = dict(zip(agents["agent_id"], agents["shifted"]))
    df["shifted_agent"] = df["agent_id"].map(sh)
    return df, agents
