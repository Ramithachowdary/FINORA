"""Dedicated single-request latency benchmark (run on an otherwise idle machine).

For each seed: train the main model, replay train+val history, then time
`FinoraEngine.authorize` on the first 5,000 test requests, three repetitions per
condition (the median repetition is kept). Output: results/latency_bench.json
"""
from __future__ import annotations

import json
import platform
from pathlib import Path

import numpy as np

from finora import config as C
from finora.datagen import blocked_merchants, generate
from finora.engine import FinoraEngine
from finora.features import MODEL_FEATURES, HistoryStore, build_feature_table
from run_experiments import train_model

RES = Path(__file__).resolve().parents[2] / "results"


def main(seeds=(0, 1, 2, 3, 4), n_probe=5000, reps=3):
    out = {"per_seed": {}, "env": {"python": platform.python_version(), "cpu": platform.processor() or platform.machine()}}
    try:
        out["env"]["cpu_model"] = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception:
        pass
    for s in seeds:
        df, agents = generate(s)
        F = build_feature_table(df, agents)
        model, (ts, tq) = train_model(F, df, "lgbm", MODEL_FEATURES, s, C.HELD_OUT_FAMILIES)
        P, B = HistoryStore.profiles_from_agents(agents), blocked_merchants()
        te = (df.split == "test").to_numpy()
        hist, probe = df[~te].to_dict("records"), df[te].head(n_probe).to_dict("records")
        res = {}
        for cond in ("static", "stateful", "stateful_behaviour", "full"):
            runs = []
            for _ in range(reps):
                eng = FinoraEngine(P, B, model, cond, ts, tq)
                for r in hist:
                    eng.observe(r)
                for r in probe[:300]:
                    eng.authorize(dict(r))
                eng = FinoraEngine(P, B, model, cond, ts, tq)
                for r in hist:
                    eng.observe(r)
                ms = np.array([eng.authorize(r)["latency_ms"] for r in probe])
                runs.append((float(np.percentile(ms, 50)), float(np.percentile(ms, 95)), float(np.percentile(ms, 99))))
            runs.sort(key=lambda x: x[1])
            p50, p95, p99 = runs[len(runs) // 2]
            res[cond] = {"p50_ms": p50, "p95_ms": p95, "p99_ms": p99}
        out["per_seed"][s] = res
        print(s, res, flush=True)
    agg = {}
    for cond in ("static", "stateful", "stateful_behaviour", "full"):
        agg[cond] = {k: {"mean": float(np.mean([out["per_seed"][s][cond][k] for s in seeds])),
                         "std": float(np.std([out["per_seed"][s][cond][k] for s in seeds], ddof=1))}
                     for k in ("p50_ms", "p95_ms", "p99_ms")}
    out["aggregate"] = agg
    (RES / "latency_bench.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
