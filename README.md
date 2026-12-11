# FINORA: Evaluating Trajectory-Aware and Intent-Constrained Authorization for Autonomous Agent Payments

## About
FINORA is a pre-settlement authorization layer for payments made by autonomous AI agents. Before a payment settles, it checks the request against three things: the user's signed mandate and rolling budgets (deterministic rules), the agent's own payment history (a gradient-boosted behavioural risk model), and the user's typed task intent (category, budget, item specification, pinned payee). It returns one of four decisions: **APPROVE**, **STEP-UP**, **QUARANTINE** or **DENY**. Hard policy always wins: the learned score can escalate a decision but can never relax a policy denial.

The project is a research prototype evaluated on a seeded synthetic agent-payment benchmark (seven attack families, chronological splits, two families held out from training, 10 seeds), with an external check of the behavioural model on the public PaySim dataset.

## Features
- Deterministic mandate checks: validity, per-transaction limit, category scope, blocked payees
- Stateful rules: 24-hour and 7-day rolling budgets, velocity, repeated near-limit requests, high-value new payees
- Behavioural risk model (LightGBM by default, XGBoost alternative) on 20 point-in-time history features
- Typed intent constraints: category, task budget, minimum item specification, pinned payee
- Severity-max fusion into APPROVE / STEP-UP / QUARANTINE / DENY, with machine-readable reasons
- FastAPI service (`/health`, `/mandates`, `/authorize`, `/decisions/{agent}`) with a SQLite decision log
- Reproducible experiment pipeline: four conditions, ablations, matched-cost comparison, paired Wilcoxon tests, latency benchmark

## Requirements
- Python 3.11+
- Packages in `requirements.txt` (LightGBM, XGBoost, scikit-learn, pandas, NumPy, SciPy, Matplotlib, FastAPI, Uvicorn, Pydantic, pytest, httpx)
- TeX Live with IEEEtran (only to rebuild the paper)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd code && python -m pytest tests -q                 # 11 tests
python -m experiments.run_experiments                 # 10 seeds -> results/
python -m experiments.latency_bench
python -m experiments.paired_tests
python -m experiments.make_figures                    # -> img/, paper/figures/
bash ../scripts/get_paysim.sh && python -m experiments.paysim_external   # optional PaySim check
uvicorn api.app:app --reload                          # API
```

## System Architecture
![FINORA architecture](img/fig_architecture.png)

Each request passes through a point-in-time feature service shared by training and serving. Mandate and budget rules, the behavioural model and the intent checker each produce a decision; fusion takes the most severe one. Settlement is simulated and happens only after APPROVE or a passed step-up.

## Output
- `results/summary.json`, `results/summary_conditions.csv` – per-condition metrics (mean ± std over 10 seeds)
- `results/per_seed/` – raw per-seed results
- `results/latency_bench.json`, `results/paired_tests.json`, `results/paysim_external.json`
- `img/fig_per_family.png` – per-family recall; `img/fig_tradeoff.png` – recall vs. legitimate non-approval
- `paper/main.pdf` (IEEE conference paper), `paper/FINORA_IEEE_Paper.docx`

![Per-family recall](img/fig_per_family.png)
![Trade-off](img/fig_tradeoff.png)

## Results and Impact
Test period, 10 seeds (mean):

| Condition | Recall | PR-AUC | Attack value approved | Legit denied | Legit to review |
|---|---|---|---|---|---|
| C1 Static rules | 3.3% | 0.047 | 93.5% | 0.0% | 0.0% |
| C2 Stateful rules | 36.9% | 0.054 | 56.7% | 4.1% | 0.7% |
| C3 C2 + behaviour | 64.7% | 0.215 | 37.5% | 4.1% | 3.0% |
| C4 C3 + intent (FINORA) | 70.9% | 0.334 | 33.3% | 4.1% | 3.5% |

- At an equal 8% rate of legitimate requests not approved, recall was 50.8% (C2), 66.6% (C3) and 71.6% (C4); each gain held in 10/10 seeds (Wilcoxon p = 0.002).
- A model-only variant approved 10.5 of 22.2 hard-policy violations per test period; C3/C4 approved none.
- p95 decision latency: 0.087 ms (C2), 0.167 ms (C4), in-process.
- PaySim (external, behaviour model only): PR-AUC 0.384 vs. 0.105 for tuned rules; recall 45.8% at 1% FPR.
- Limitations: the main benchmark is synthetic; PaySim has no agent, mandate or intent fields; held-out slow drift reached only 21.5% recall.

## Articles published / References
1. Ramitha Chowdary S, Rithika R, Arun Pradeep, M. Joel John, "FINORA: Evaluating Trajectory-Aware and Intent-Constrained Authorization for Autonomous Agent Payments," article prepared, not yet submitted.
2. E. A. Lopez-Rojas, A. Elmir, S. Axelsson, "PaySim: A financial mobile money simulator for fraud detection," EMSS 2016, pp. 249–255.
3. G. Ke et al., "LightGBM: A highly efficient gradient boosting decision tree," NIPS 2017.
4. T. Chen, C. Guestrin, "XGBoost: A scalable tree boosting system," KDD 2016.

The full reference list is in `paper/main.tex`.
