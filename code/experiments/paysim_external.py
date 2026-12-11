"""External validation of the behavioural model on PaySim (Lopez-Rojas et al., EMSS 2016).

Data: Kaggle ealaxi/paysim1 (CC BY-SA 4.0), fetched without login from the Hugging Face
mirror vitaliy-sharandin/synthetic-fraud-detection (sha256 16910f90...4eea6b, identical size
to the Kaggle original). See scripts/get_paysim.sh.

Protocol
- History features are computed per account from strictly earlier steps (one step = one
  simulated hour); transactions in the same step never see each other.
- Fraud in PaySim occurs only in TRANSFER and CASH_OUT, so training and evaluation use those
  two types (history is still built from all types).
- Chronological split by step: train steps 1-300, validation 301-400, test 401-743.
- Variants: rules only; LightGBM on history features (no balance columns, the FINORA-style
  model); LightGBM on history + balance columns (reference, balance fields are known to make
  PaySim close to separable).
- Five model seeds on the fixed data; mean +/- std.
Output: results/paysim_external.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_curve

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/workspace/finora_data/paysim.csv")
RES = ROOT / "results"
TRAIN_END, VAL_END = 300, 400


def prior_window_features(df, key, prefix):
    """Counts/sums for `key` in all earlier steps and in the previous 24 steps (excluding the current step)."""
    g = df.groupby([key, "step"], sort=True).agg(n=("amount", "size"), s=("amount", "sum")).reset_index()
    g["cum_n"] = g.groupby(key)["n"].cumsum() - g["n"]          # strictly earlier steps
    g["cum_s"] = g.groupby(key)["s"].cumsum() - g["s"]
    # 24-step window: cumulative up to step-1 minus cumulative up to step-25
    g["cn_incl"] = g["cum_n"] + g["n"]; g["cs_incl"] = g["cum_s"] + g["s"]
    look = g[[key, "step", "cn_incl", "cs_incl"]].rename(columns={"step": "step_l"})
    q = g[[key, "step"]].copy(); q["step_l"] = q["step"] - 25
    q = q.sort_values("step_l"); look = look.sort_values("step_l")
    m = pd.merge_asof(q, look, on="step_l", by=key, direction="backward")
    m = m.set_index([key, "step"])[["cn_incl", "cs_incl"]].fillna(0.0)
    g = g.set_index([key, "step"])
    g["n24"] = g["cum_n"] - m["cn_incl"].reindex(g.index).to_numpy()
    g["s24"] = g["cum_s"] - m["cs_incl"].reindex(g.index).to_numpy()
    out = g[["cum_n", "cum_s", "n24", "s24"]].add_prefix(prefix)
    return df.join(out, on=[key, "step"])


def build(df):
    df = prior_window_features(df, "nameDest", "d_")
    df = prior_window_features(df, "nameOrig", "o_")
    f = pd.DataFrame(index=df.index)
    f["amount_log"] = np.log1p(df.amount)
    f["is_transfer"] = (df.type == "TRANSFER").astype(float)
    f["hour"] = (df.step % 24).astype(float)
    f["d_cnt_prior"] = df.d_cum_n; f["d_cnt_24h"] = df.d_n24
    f["d_sum_24h_log"] = np.log1p(df.d_s24.clip(lower=0))
    f["d_new"] = (df.d_cum_n == 0).astype(float)
    f["amt_over_d_mean"] = df.amount / (df.d_cum_s / df.d_cum_n.replace(0, np.nan)).fillna(df.amount)
    f["o_cnt_prior"] = df.o_cum_n; f["o_cnt_24h"] = df.o_n24
    hist_cols = list(f.columns)
    f["old_org"] = df.oldbalanceOrg; f["new_org"] = df.newbalanceOrig
    f["old_dest"] = df.oldbalanceDest; f["new_dest"] = df.newbalanceDest
    f["err_org"] = df.newbalanceOrig + df.amount - df.oldbalanceOrg
    f["err_dest"] = df.oldbalanceDest + df.amount - df.newbalanceDest
    return f, hist_cols, list(f.columns)


RULE_GRID = dict(limit=[100_000, 200_000, 500_000, 1_000_000, np.inf],
                 velocity=[5, 10, 20, 50, np.inf],
                 new_payee=[50_000, 100_000, 200_000, 500_000, np.inf])


def rules(df, f, limit=200_000, velocity=5, new_payee=100_000):
    """Rules-only baseline in the FINORA style: a static limit plus two stateful heuristics.
    Thresholds are chosen on the validation steps by F1 over RULE_GRID (see main)."""
    r1 = (df.amount > limit).astype(int)                            # static amount limit
    r2 = (f.d_cnt_24h >= velocity).astype(int)                      # destination velocity
    r3 = ((f.d_new == 1) & (df.amount > new_payee)).astype(int)     # new payee, high value
    return (r1 + r2 + r3).to_numpy()


def recall_at_fpr(y, s, fpr_t):
    fpr, tpr, _ = roc_curve(y, s)
    return float(np.interp(fpr_t, fpr, tpr))


def binary(y, flag):
    tp = int((flag & (y == 1)).sum()); fp = int((flag & (y == 0)).sum()); fn = int((~flag & (y == 1)).sum())
    p = tp / (tp + fp) if tp + fp else 0.0; r = tp / (tp + fn) if tp + fn else 0.0
    return dict(precision=p, recall=r, f1=2 * p * r / (p + r) if p + r else 0.0,
                fpr=float((flag & (y == 0)).sum() / (y == 0).sum()))


def main():
    t0 = time.time()
    df = pd.read_csv(DATA)
    df = df.sort_values("step", kind="mergesort").reset_index(drop=True)
    f, hist_cols, all_cols = build(df)
    keep = df.type.isin(["TRANSFER", "CASH_OUT"]).to_numpy()
    df, f = df[keep].reset_index(drop=True), f[keep].reset_index(drop=True)
    y = df.isFraud.to_numpy()
    tr, va, te = (df.step <= TRAIN_END).to_numpy(), ((df.step > TRAIN_END) & (df.step <= VAL_END)).to_numpy(), (df.step > VAL_END).to_numpy()
    out = {"n_rows_eval_types": int(len(df)), "n_fraud": int(y.sum()),
           "splits": {k: {"n": int(m.sum()), "fraud": int(y[m].sum())} for k, m in (("train", tr), ("val", va), ("test", te))}}
    import itertools
    best = None
    for lim, vel, npy in itertools.product(*RULE_GRID.values()):
        if lim == vel == npy == np.inf:
            continue
        rv = rules(df[va], f[va], lim, vel, npy) > 0
        b = binary(y[va], rv)
        if best is None or b["f1"] > best[0]:
            best = (b["f1"], dict(limit=lim, velocity=vel, new_payee=npy))
    out["rule_params"] = {k: (None if v == np.inf else float(v)) for k, v in best[1].items()}
    out["rule_val_f1"] = best[0]
    rs = rules(df, f, **best[1])
    rflag = rs[te] > 0
    out["rules"] = dict(pr_auc=float(average_precision_score(y[te], rs[te])), **binary(y[te], rflag))
    out["isFlaggedFraud_builtin"] = binary(y[te], df.isFlaggedFraud.to_numpy()[te] == 1)
    rule_fpr = out["rules"]["fpr"]
    import lightgbm as lgb
    for name, cols in (("behaviour_history", hist_cols), ("behaviour_history_plus_balance", all_cols)):
        runs = []
        for seed in range(5):
            spw = float(min((y[tr] == 0).sum() / (y[tr] == 1).sum(), 20.0))
            m = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.05, num_leaves=31, subsample=0.8, subsample_freq=1,
                                   colsample_bytree=0.8, scale_pos_weight=spw, random_state=seed, n_jobs=6, verbose=-1)
            m.fit(f.loc[tr, cols].to_numpy(np.float32), y[tr], eval_X=(f.loc[va, cols].to_numpy(np.float32),), eval_y=(y[va],),
                  eval_metric="average_precision", callbacks=[lgb.early_stopping(50, verbose=False)])
            sv = m.predict_proba(f.loc[va, cols].to_numpy(np.float32))[:, 1]
            st = m.predict_proba(f.loc[te, cols].to_numpy(np.float32))[:, 1]
            # F1 threshold chosen on validation (max F1), applied to test
            from sklearn.metrics import precision_recall_curve
            p, r, th = precision_recall_curve(y[va], sv)
            f1v = 2 * p * r / np.maximum(p + r, 1e-12)
            thr = float(th[np.argmax(f1v[:-1])])
            fused = np.maximum(rs[te] > 0, st >= thr)        # rules OR model: model escalates only
            runs.append(dict(pr_auc=float(average_precision_score(y[te], st)),
                             recall_at_fpr_0_1pct=recall_at_fpr(y[te], st, 0.001),
                             recall_at_fpr_1pct=recall_at_fpr(y[te], st, 0.01),
                             recall_at_rules_fpr=recall_at_fpr(y[te], st, rule_fpr),
                             **{f"model_{k}": v for k, v in binary(y[te], st >= thr).items()},
                             **{f"rules_plus_model_{k}": v for k, v in binary(y[te], fused).items()}))
        out[name] = {k: {"mean": float(np.mean([r[k] for r in runs])), "std": float(np.std([r[k] for r in runs], ddof=1))}
                     for k in runs[0]}
    for fpr_t, key in ((0.001, "recall_at_fpr_0_1pct"), (0.01, "recall_at_fpr_1pct")):
        pass
    out["runtime_s"] = time.time() - t0
    (RES / "paysim_external.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
