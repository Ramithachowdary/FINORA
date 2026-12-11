"""Run the full FINORA benchmark: 4 conditions, ablations, sweeps, latency; 5 seeds.

Usage:  PYTHONPATH=code python code/experiments/run_experiments.py [--seeds 0 1 2 3 4]
Outputs go to results/.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd

from finora import config as C
from finora.datagen import blocked_merchants, generate
from finora.engine import FinoraEngine
from finora.features import GROUPS, MODEL_FEATURES, HistoryStore, build_feature_table
from finora.intent import check_intent
from finora.metrics import evaluate
from finora.model import RiskModel
from finora.rules import static_rules, stateful_rules

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results"
SEV2DEC = np.array([C.APPROVE, C.STEP_UP, C.QUARANTINE, C.DENY])


def max_sev(hits):
    return max((C.SEVERITY[d] for _, d in hits), default=0)


def component_severities(df, F, profiles, blocked, strictness=1.0, only_stateful=False):
    recs = df.to_dict("records")
    feats = F.to_dict("records")
    st = np.zeros(len(df), int); sf = np.zeros(len(df), int); it = np.zeros(len(df), int)
    for i, (r, f) in enumerate(zip(recs, feats)):
        p = profiles[r["agent_id"]]
        sf[i] = max_sev(stateful_rules(r, p, f, strictness))
        if not only_stateful:
            st[i] = max_sev(static_rules(r, p, blocked))
            it[i] = max_sev(check_intent(r, f))
    return st, sf, it


def ml_tier(score, tau_s, tau_q):
    return np.where(score >= tau_q, 2, np.where(score >= tau_s, 1, 0))


def fuse_vec(parts, score=None, tau_s=1.0, tau_q=1.0):
    sev = np.zeros_like(parts[0]) if parts else np.zeros(len(score), int)
    for p in parts:
        sev = np.maximum(sev, p)
    rule_sev = sev.copy()
    if score is not None:
        sev = np.maximum(sev, ml_tier(score, tau_s, tau_q))
    rank = rule_sev + (score if score is not None else 0.0)
    return SEV2DEC[sev], rank


def thresholds(score_val_legit):
    return (float(np.quantile(score_val_legit, 1 - C.ML_STEPUP_RATE)),
            float(np.quantile(score_val_legit, 1 - C.ML_QUARANTINE_RATE)))


def train_model(F, df, kind, feats, seed, exclude_families):
    tr = (df.split == "train") & ~df.family.isin(exclude_families)
    va = (df.split == "val") & ~df.family.isin(exclude_families)
    m = RiskModel(kind, feats, seed).fit(F[tr], df.label[tr], F[va], df.label[va])
    sv = m.predict(F[va & (df.label == 0)])
    return m, thresholds(sv)


def run_seed(seed: int, do_latency: bool = True) -> dict:
    t_start = time.time()
    df, agents = generate(seed)
    profiles = HistoryStore.profiles_from_agents(agents)
    blocked = blocked_merchants()
    F = build_feature_table(df, agents)
    st, sf, it = component_severities(df, F, profiles, blocked)
    te = (df.split == "test").to_numpy()
    dte = df[te]
    ev = lambda dec, rank: evaluate(dte.label, dec, rank, dte.family, dte.amount, dte.shifted_agent)

    out = {"seed": seed, "n_requests": len(df), "n_attacks": int(df.label.sum()),
           "split_sizes": df.groupby("split").label.agg(["size", "sum"]).to_dict()}
    fam_counts = df[df.label == 1].groupby(["split", "family"]).size()
    out["family_counts"] = {f"{a}|{b}": int(v) for (a, b), v in fam_counts.items()}

    # main model (held-out families excluded from train/val)
    model, (ts, tq) = train_model(F, df, "lgbm", MODEL_FEATURES, seed, C.HELD_OUT_FAMILIES)
    s_te = model.predict(F[te])
    out["thresholds"] = {"tau_step_up": ts, "tau_quarantine": tq}
    out["importance"] = model.importances()
    res = {}
    res["static"] = ev(*fuse_vec([st[te]]))
    res["stateful"] = ev(*fuse_vec([st[te], sf[te]]))
    res["stateful_behaviour"] = ev(*fuse_vec([st[te], sf[te]], s_te, ts, tq))
    res["full"] = ev(*fuse_vec([st[te], sf[te], it[te]], s_te, ts, tq))
    res["stateful_intent"] = ev(*fuse_vec([st[te], sf[te], it[te]]))
    dec_ml, rank_ml = fuse_vec([], s_te, ts, tq)
    res["ml_only"] = ev(dec_ml, rank_ml)
    hard = st[te] == 3
    res["ml_only"]["hard_violations_approved"] = int(((dec_ml == C.APPROVE) & hard).sum())
    res["ml_only"]["hard_violations_total"] = int(hard.sum())
    for name in ("stateful_behaviour", "full"):
        dec, _ = fuse_vec([st[te], sf[te]] + ([it[te]] if name == "full" else []), s_te, ts, tq)
        res[name]["hard_violations_approved"] = int(((dec == C.APPROVE) & hard).sum())

    # ablations: XGBoost; feature groups removed; all families seen in training
    xgbm, (xs, xq) = train_model(F, df, "xgb", MODEL_FEATURES, seed, C.HELD_OUT_FAMILIES)
    sx = xgbm.predict(F[te])
    res["full_xgb"] = ev(*fuse_vec([st[te], sf[te], it[te]], sx, xs, xq))
    res["stateful_behaviour_xgb"] = ev(*fuse_vec([st[te], sf[te]], sx, xs, xq))
    for g, cols in GROUPS.items():
        feats = [f for f in MODEL_FEATURES if f not in cols]
        mg, (gs, gq) = train_model(F, df, "lgbm", feats, seed, C.HELD_OUT_FAMILIES)
        sg = mg.predict(F[te])
        res[f"stateful_behaviour_no_{g}"] = ev(*fuse_vec([st[te], sf[te]], sg, gs, gq))
        res[f"full_no_{g}"] = ev(*fuse_vec([st[te], sf[te], it[te]], sg, gs, gq))
    ms, (ss_, sq_) = train_model(F, df, "lgbm", MODEL_FEATURES, seed, [])
    sseen = ms.predict(F[te])
    res["stateful_behaviour_seen_all"] = ev(*fuse_vec([st[te], sf[te]], sseen, ss_, sq_))
    res["full_seen_all"] = ev(*fuse_vec([st[te], sf[te], it[te]], sseen, ss_, sq_))
    out["results"] = res

    # trade-off curves on test: rule strictness sweep vs. model threshold sweep
    curves = {"stateful": [], "stateful_intent": [], "stateful_behaviour": [], "full": []}
    y = dte.label.to_numpy()
    for k in [0.6, 0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0]:
        _, sfk, _ = component_severities(dte, F[te], profiles, blocked, strictness=k, only_stateful=True)
        for nm, parts in (("stateful", [st[te], sfk]), ("stateful_intent", [st[te], sfk, it[te]])):
            dec, rank = fuse_vec(parts)
            m = evaluate(y, dec, rank, dte.family, dte.amount)
            curves[nm].append({"knob": k, "legit_intervention": m["legit_intervention"], "recall": m["recall"]})
    for q in [0.0, 0.002, 0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.065, 0.08, 0.1]:
        sl = s_te[y == 0]
        tau = float(np.quantile(sl, 1 - q)) if q > 0 else 1.01
        for nm, parts in (("stateful_behaviour", [st[te], sf[te]]), ("full", [st[te], sf[te], it[te]])):
            dec, rank = fuse_vec(parts, s_te, tau, max(tau, tq) if q > 0 else 1.01)
            m = evaluate(y, dec, rank, dte.family, dte.amount)
            curves[nm].append({"knob": q, "legit_intervention": m["legit_intervention"], "recall": m["recall"]})
    out["curves"] = curves
    matched = {}
    for nm, pts in curves.items():
        xs = np.array([p["legit_intervention"] for p in pts]); ys = np.array([p["recall"] for p in pts])
        o = np.argsort(xs, kind="mergesort"); xs, ys = xs[o], ys[o]
        for tgt in (0.07, 0.08, 0.10):
            matched[f"{nm}@{tgt:.2f}"] = float(np.interp(tgt, xs, ys)) if xs[0] <= tgt <= xs[-1] else float("nan")
    out["matched_recall"] = matched

    # latency (single-request online path, warm history)
    if do_latency:
        lat = {}
        hist = df[~te].to_dict("records")
        probe = dte.head(3000).to_dict("records")
        for cond in ("static", "stateful", "stateful_behaviour", "full"):
            eng = FinoraEngine(profiles, blocked, model, cond, ts, tq)
            for r in hist:
                eng.observe(r)
            for r in probe[:200]:            # warm-up, not timed
                eng.store.features(r["agent_id"], r["t"], r["amount"], r["merchant"], r["category"], r["intent_id"])
            ms_ = np.array([eng.authorize(r)["latency_ms"] for r in probe])
            lat[cond] = {"p50_ms": float(np.percentile(ms_, 50)), "p95_ms": float(np.percentile(ms_, 95)),
                         "mean_ms": float(ms_.mean())}
        out["latency"] = lat
    out["runtime_s"] = time.time() - t_start
    return out


def aggregate(runs: list[dict]) -> dict:
    agg = {}
    conds = runs[0]["results"].keys()
    for c in conds:
        keys = [k for k, v in runs[0]["results"][c].items() if isinstance(v, (int, float))]
        agg[c] = {}
        for k in keys:
            vals = np.array([r["results"][c][k] for r in runs], dtype=float)
            agg[c][k] = {"mean": float(np.nanmean(vals)), "std": float(np.nanstd(vals, ddof=1)) if len(vals) > 1 else 0.0}
    lat = {}
    if "latency" in runs[0]:
        for c in runs[0]["latency"]:
            lat[c] = {k: {"mean": float(np.mean([r["latency"][c][k] for r in runs])),
                          "std": float(np.std([r["latency"][c][k] for r in runs], ddof=1))}
                      for k in runs[0]["latency"][c]}
    return {"conditions": agg, "latency": lat}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="*", default=C.SEEDS)
    args = ap.parse_args()
    (RES / "per_seed").mkdir(parents=True, exist_ok=True)
    runs = []
    for s in args.seeds:
        r = run_seed(s)
        (RES / "per_seed" / f"seed_{s}.json").write_text(json.dumps(r, indent=1, default=float))
        print(f"seed {s}: done in {r['runtime_s']:.0f}s | full F1={r['results']['full']['f1']:.3f} "
              f"recall={r['results']['full']['recall']:.3f} stateful recall={r['results']['stateful']['recall']:.3f}",
              flush=True)
        runs.append(r)
    summ = aggregate(runs)
    mk = runs[0]["matched_recall"].keys()
    summ["matched_recall"] = {k: {"mean": float(np.nanmean([r["matched_recall"][k] for r in runs])),
                                  "std": float(np.nanstd([r["matched_recall"][k] for r in runs], ddof=1)),
                                  "n_valid": int(np.sum(~np.isnan([r["matched_recall"][k] for r in runs])))}
                              for k in mk}
    summ["seeds"] = args.seeds
    summ["env"] = {"python": platform.python_version(), "machine": platform.machine(),
                   "processor": platform.processor(), "cpus": os.cpu_count()}
    (RES / "summary.json").write_text(json.dumps(summ, indent=1))
    rows = []
    for c, d in summ["conditions"].items():
        rows.append({"condition": c, **{f"{k}_mean": v["mean"] for k, v in d.items()},
                     **{f"{k}_std": v["std"] for k, v in d.items()}})
    pd.DataFrame(rows).to_csv(RES / "summary_conditions.csv", index=False)
    if summ["latency"]:
        pd.DataFrame([{"condition": c, **{f"{k}_{s}": v[s] for k, v in d.items() for s in ("mean", "std")}}
                      for c, d in summ["latency"].items()]).to_csv(RES / "latency.csv", index=False)
    print("wrote", RES / "summary.json")


if __name__ == "__main__":
    main()
