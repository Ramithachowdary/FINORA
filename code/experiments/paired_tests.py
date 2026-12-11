"""Paired seed-level comparisons (Wilcoxon signed-rank, two-sided). Output: results/paired_tests.json"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

RES = Path(__file__).resolve().parents[2] / "results"
summ = json.loads((RES / "summary.json").read_text())
runs = [json.loads((RES / "per_seed" / f"seed_{s}.json").read_text()) for s in summ["seeds"]]


def vals(cond, key, src="results"):
    if src == "matched":
        return np.array([r["matched_recall"][f"{cond}@{key}"] for r in runs])
    return np.array([r["results"][cond][key] for r in runs])


pairs = [("stateful_behaviour", "stateful"), ("full", "stateful_behaviour"), ("full", "stateful"),
         ("stateful_intent", "stateful"), ("full", "stateful_intent")]
out = {}
for a, b in pairs:
    for key in ("recall", "f1", "pr_auc", "legit_intervention", "attack_value_approved"):
        d = vals(a, key) - vals(b, key)
        p = float(wilcoxon(d).pvalue) if np.any(d != 0) else 1.0
        out[f"{a} - {b} | {key}"] = {"mean_diff": float(d.mean()), "std_diff": float(d.std(ddof=1)),
                                     "wins": int((d > 0).sum()), "p_wilcoxon": p}
    for tgt in ("0.08", "0.10"):
        if a in ("stateful_behaviour", "full", "stateful_intent", "stateful") and b in ("stateful", "stateful_behaviour", "stateful_intent"):
            d = vals(a, tgt, "matched") - vals(b, tgt, "matched")
            out[f"{a} - {b} | matched_recall@{tgt}"] = {"mean_diff": float(d.mean()), "std_diff": float(d.std(ddof=1)),
                                                        "wins": int((d > 0).sum()), "p_wilcoxon": float(wilcoxon(d).pvalue)}
(RES / "paired_tests.json").write_text(json.dumps(out, indent=1))
for k, v in out.items():
    print(f"{k:60s} {v['mean_diff']:+.3f} ± {v['std_diff']:.3f}  wins={v['wins']}/10  p={v['p_wilcoxon']:.4f}")
