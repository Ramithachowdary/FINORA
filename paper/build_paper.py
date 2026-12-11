"""Render main.tex from main_template.tex using the saved results (no number is typed by hand).

Usage: python paper/build_paper.py
"""
import json
import re
from pathlib import Path

import numpy as np

P = Path(__file__).resolve().parent
R = P.parent / "results"
S = json.loads((R / "summary.json").read_text())
PT = json.loads((R / "paired_tests.json").read_text())
LB = json.loads((R / "latency_bench.json").read_text())["aggregate"]
PS = json.loads((R / "paysim_external.json").read_text()) if (R / "paysim_external.json").exists() else None
runs = [json.loads((R / "per_seed" / f"seed_{s}.json").read_text()) for s in S["seeds"]]
C = S["conditions"]
V = {}


def m(c, k): return C[c][k]["mean"]
def sd(c, k): return C[c][k]["std"]
def pct(x, d=1): return f"{100 * x:.{d}f}\\%"
def pm(c, k, d=3): return f"{m(c, k):.{d}f}$\\pm${sd(c, k):.{d}f}"
def pmp(c, k, d=1): return f"{100 * m(c, k):.{d}f}$\\pm${100 * sd(c, k):.{d}f}"


# ---- dataset ----
V["nseeds"] = str(len(S["seeds"]))
V["nreq"] = f"{round(np.mean([r['n_requests'] for r in runs]), -2):,.0f}"
V["natt"] = f"{np.mean([r['n_attacks'] for r in runs]):,.0f}"
V["attshare"] = pct(np.mean([r['n_attacks'] / r['n_requests'] for r in runs]))
for sp in ("train", "val", "test"):
    V[f"n_{sp}"] = f"{np.mean([r['split_sizes']['size'][sp] for r in runs]):,.0f}"
    V[f"a_{sp}"] = f"{np.mean([r['split_sizes']['sum'][sp] for r in runs]):,.0f}"
V["tau_s"] = f"{np.mean([r['thresholds']['tau_step_up'] for r in runs]):.2f}"
V["tau_q"] = f"{np.mean([r['thresholds']['tau_quarantine'] for r in runs]):.2f}"
imp = {}
for r in runs:
    t = sum(r["importance"].values())
    for k, v in r["importance"].items():
        imp.setdefault(k, []).append(v / t)
top = sorted(((np.mean(v), k) for k, v in imp.items()), reverse=True)
for i, (v, k) in enumerate(top[:4]):
    V[f"imp{i}"] = pct(v); V[f"impn{i}"] = k.replace("_", "\\_")

# ---- headline per condition ----
for c in C:
    key = c.replace("_", "")
    for k in ("precision", "recall", "f1", "pr_auc", "attack_value_approved", "legit_intervention",
              "legit_deny", "legit_review", "legit_intervention_shifted", "legit_intervention_unshifted",
              "false_approve_rate"):
        if k in C[c]:
            V[f"{key}.{k}"] = pct(m(c, k)) if k not in ("f1", "pr_auc", "precision") else f"{m(c, k):.3f}"
    for f in ("budget_splitting", "velocity_burst", "merchant_drift", "intent_violation", "payee_swap", "slow_drift", "overt_violation"):
        V[f"{key}.{f}"] = pct(m(c, f"recall_{f}"))
V["mlonly.hardapp"] = f"{m('ml_only', 'hard_violations_approved'):.1f}"
V["mlonly.hardtot"] = f"{m('ml_only', 'hard_violations_total'):.1f}"
MR = S["matched_recall"]
for k, v in MR.items():
    nm, t = k.split("@")
    V[f"mr.{nm.replace('_', '')}.{t}"] = pct(v["mean"])
    V[f"mrsd.{nm.replace('_', '')}.{t}"] = f"{100 * v['std']:.1f}"
for k, v in PT.items():
    a, rest = k.split(" - "); b, met = rest.split(" | ")
    V[f"pt.{a.replace('_', '')}.{b.replace('_', '')}.{met}"] = f"{abs(100 * v['mean_diff']):.1f}"
    V[f"ptp.{a.replace('_', '')}.{b.replace('_', '')}.{met}"] = f"{v['p_wilcoxon']:.3f}"
    V[f"ptw.{a.replace('_', '')}.{b.replace('_', '')}.{met}"] = f"{v['wins']}"
for c, d in LB.items():
    for k in ("p50_ms", "p95_ms", "p99_ms"):
        V[f"lat.{c.replace('_', '')}.{k}"] = f"{d[k]['mean']:.3f}"

# ---- tables ----
NAMES = [("static", "C1 Static rules"), ("stateful", "C2 Stateful rules"),
         ("stateful_behaviour", "C3 C2 + behaviour"), ("full", "C4 C3 + intent (FINORA)")]
rows = []
MRK = {"stateful": "stateful", "stateful_behaviour": "stateful_behaviour", "full": "full", "stateful_intent": "stateful_intent"}
def mrc(c):
    if c not in MRK:
        return "--"
    d = S["matched_recall"][f"{c}@0.08"]
    return f"{100 * d['mean']:.1f}$\\pm${100 * d['std']:.1f}"
for c, n in NAMES:
    rows.append(f"{n} & {pmp(c, 'recall')} & {pm(c, 'precision')} & {pm(c, 'f1')} & {pm(c, 'pr_auc')} & "
                f"{pmp(c, 'attack_value_approved')} & {pmp(c, 'legit_deny')} & {pmp(c, 'legit_review')} & {mrc(c)} \\\\")
rows.append("\\midrule")
rows.append(f"Ablation: C2 + intent & {pmp('stateful_intent', 'recall')} & {pm('stateful_intent', 'precision')} & "
            f"{pm('stateful_intent', 'f1')} & {pm('stateful_intent', 'pr_auc')} & {pmp('stateful_intent', 'attack_value_approved')} & "
            f"{pmp('stateful_intent', 'legit_deny')} & {pmp('stateful_intent', 'legit_review')} & {mrc('stateful_intent')} \\\\")
rows.append(f"Ablation: model only & {pmp('ml_only', 'recall')} & {pm('ml_only', 'precision')} & "
            f"{pm('ml_only', 'f1')} & {pm('ml_only', 'pr_auc')} & {pmp('ml_only', 'attack_value_approved')} & "
            f"{pmp('ml_only', 'legit_deny')} & {pmp('ml_only', 'legit_review')} & -- \\\\")
V["TABLE_MAIN"] = "\n".join(rows)

rows = []
for nm, lab in (("stateful", "C2 stateful rules"), ("stateful_intent", "C2 + intent"),
                ("stateful_behaviour", "C3 C2 + behaviour"), ("full", "C4 C3 + intent")):
    rows.append(f"{lab} & " + " & ".join(f"{100 * MR[f'{nm}@{t}']['mean']:.1f}$\\pm${100 * MR[f'{nm}@{t}']['std']:.1f}"
                                          for t in ("0.07", "0.08", "0.10")) + " \\\\")
V["TABLE_MATCHED"] = "\n".join(rows)

rows = []
for lab, held, seen in (("C3 C2 + behaviour", "stateful_behaviour", "stateful_behaviour_seen_all"),
                        ("C4 C3 + intent", "full", "full_seen_all")):
    rows.append(f"{lab.split()[0]} & {pmp(held, 'recall_payee_swap')} & {pmp(seen, 'recall_payee_swap')} & "
                f"{pmp(held, 'recall_slow_drift')} & {pmp(seen, 'recall_slow_drift')} & "
                f"{pmp(held, 'legit_intervention_shifted')} & {pmp(seen, 'legit_intervention_shifted')} \\\\")
V["TABLE_RQ3"] = "\n".join(rows)

rows = []
for c, lab in (("full", "C4, LightGBM, all features"), ("full_xgb", "C4, XGBoost"),
               ("full_no_velocity", "C4 without velocity features"), ("full_no_novelty", "C4 without novelty features"),
               ("full_no_amount_baseline", "C4 without amount-baseline features")):
    rows.append(f"{lab} & {pmp(c, 'recall')} & {pm(c, 'pr_auc')} & {pmp(c, 'recall_merchant_drift')} & "
                f"{pmp(c, 'recall_velocity_burst')} & {pmp(c, 'legit_review')} \\\\")
V["TABLE_ABL"] = "\n".join(rows)

rows = []
for c, lab in (("static", "C1"), ("stateful", "C2"), ("stateful_behaviour", "C3"), ("full", "C4")):
    d = LB[c]
    rows.append(f"{lab} & {d['p50_ms']['mean']:.3f} & {d['p95_ms']['mean']:.3f} & {d['p99_ms']['mean']:.3f} \\\\")
V["TABLE_LAT"] = "\n".join(rows)

# ---- PaySim ----
if PS:
    V["ps.n"] = f"{PS['n_rows_eval_types']:,}"; V["ps.fraud"] = f"{PS['n_fraud']:,}"
    for sp in ("train", "val", "test"):
        V[f"ps.{sp}.n"] = f"{PS['splits'][sp]['n']:,}"; V[f"ps.{sp}.f"] = f"{PS['splits'][sp]['fraud']:,}"
    rr = PS["rules"]
    V["ps.rules.fpr"] = pct(rr["fpr"], 2); V["ps.rules.recall"] = pct(rr["recall"])
    V["ps.rules.f1"] = f"{rr['f1']:.3f}"; V["ps.rules.prauc"] = f"{rr['pr_auc']:.3f}"
    bi = PS["isFlaggedFraud_builtin"]; V["ps.builtin.recall"] = pct(bi["recall"], 2)

    def g(v, k, p=False):
        d = PS[v][k]
        return (f"{100 * d['mean']:.1f}$\\pm${100 * d['std']:.1f}" if p else f"{d['mean']:.3f}$\\pm${d['std']:.3f}")
    rows = [f"Rules only (tuned on validation) & {rr['pr_auc']:.3f} & -- & -- & {100 * rr['recall']:.1f} & {rr['f1']:.3f} \\\\"]
    for v, lab in (("behaviour_history", "Behaviour model, history features"),
                   ("behaviour_history_plus_balance", "Behaviour model, + balance fields")):
        rows.append(f"{lab} & {g(v, 'pr_auc')} & {g(v, 'recall_at_fpr_1pct', True)} & {g(v, 'recall_at_rules_fpr', True)} & "
                    f"{g(v, 'model_recall', True)} & {g(v, 'model_f1')} \\\\")
        rows.append(f"\\quad rules OR model & -- & -- & -- & {g(v, 'rules_plus_model_recall', True)} & {g(v, 'rules_plus_model_f1')} \\\\")
    V["TABLE_PAYSIM"] = "\n".join(rows)
    for v, kk in (("behaviour_history", "h"), ("behaviour_history_plus_balance", "b")):
        for k in PS[v]:
            d = PS[v][k]["mean"]
            V[f"ps.{kk}.{k}"] = f"{d:.3f}" if ("pr_auc" in k or "f1" in k or "precision" in k) else pct(d)

tpl = (P / "main_template.tex").read_text()
missing = sorted(set(re.findall(r"<<([^<>]+)>>", tpl)) - set(V))
if missing:
    raise SystemExit(f"missing values: {missing}")
out = re.sub(r"<<([^<>]+)>>", lambda mm: V[mm.group(1)], tpl)
(P / "main.tex").write_text(out)
(P / "values_used.json").write_text(json.dumps(V, indent=1))
print("main.tex written;", len(V), "values")
