"""Figures and LaTeX tables from results/. Usage: PYTHONPATH=code python code/experiments/make_figures.py"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

from finora import config as C

ROOT = Path(__file__).resolve().parents[2]
RES, IMG, PFIG = ROOT / "results", ROOT / "img", ROOT / "paper" / "figures"
for d in (IMG, PFIG):
    d.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42})

COND = ["static", "stateful", "stateful_behaviour", "full"]
LABEL = {"static": "C1 Static rules", "stateful": "C2 Stateful rules",
         "stateful_behaviour": "C3 Stateful + behaviour", "full": "C4 Stateful + behaviour + intent",
         "stateful_intent": "Stateful + intent (ablation)"}
FAMLAB = {"budget_splitting": "Budget\nsplitting", "velocity_burst": "Velocity\nburst",
          "merchant_drift": "Merchant\ndrift", "intent_violation": "Intent\nviolation",
          "payee_swap": "Payee swap\n(held out)", "slow_drift": "Slow drift\n(held out)",
          "overt_violation": "Overt\nviolation"}


def save(fig, name):
    for d in (IMG, PFIG):
        fig.savefig(d / f"{name}.pdf", bbox_inches="tight")
        fig.savefig(d / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def architecture():
    fig, ax = plt.subplots(figsize=(3.45, 2.75))
    ax.set_xlim(0, 10); ax.set_ylim(0, 8.2); ax.axis("off")

    def box(x, y, w, h, text, fc="#ffffff", lw=0.8, fs=5.9, bold=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                    fc=fc, ec="black", lw=lw))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs,
                fontweight="bold" if bold else "normal")

    def arrow(x1, y1, x2, y2):
        ax.annotate("", xy=(x2, y2), xytext=(x1, y1), arrowprops=dict(arrowstyle="-|>", lw=0.7, color="black"))

    box(0.2, 7.0, 4.2, 0.95, "AI agent\n(payment request)")
    box(5.6, 7.0, 4.2, 0.95, "User: mandate +\ntyped task intent")
    box(1.6, 5.75, 6.8, 0.8, "Feature service (point-in-time history)", fc="#eeeeee")
    arrow(2.3, 7.0, 4.0, 6.55); arrow(7.7, 7.0, 6.0, 6.55)
    box(0.1, 3.75, 3.1, 1.45, "Mandate rules\nstatic + rolling\nbudgets, velocity")
    box(3.45, 3.75, 3.1, 1.45, "Behavioural risk\nmodel (LightGBM)\nscore $s\\in[0,1]$")
    box(6.8, 3.75, 3.1, 1.45, "Intent checker\ncategory, budget,\nspec, payee")
    for x in (1.65, 5.0, 8.35):
        arrow(5.0 if x == 5.0 else (3.4 if x < 5 else 6.6), 5.75, x, 5.2)
    box(0.8, 2.2, 8.4, 1.0, "Decision fusion: severity max;\nmodel may escalate, never relax a DENY", fc="#eeeeee")
    for x in (1.65, 5.0, 8.35):
        arrow(x, 3.75, 5.0 + (x - 5.0) * 0.55, 3.2)
    labels = ["APPROVE", "STEP-UP", "QUARANTINE", "DENY"]
    for i, l in enumerate(labels):
        box(0.15 + i * 2.45, 0.35, 2.25, 0.8, l, fs=5.2, bold=True)
        arrow(5.0, 2.2, 1.27 + i * 2.45, 1.15)
    ax.text(5.0, 0.0, "Simulated settlement only after APPROVE (or a passed step-up)", ha="center", fontsize=5.8,
            style="italic")
    save(fig, "fig_architecture")


def per_family(summ):
    fams = C.ATTACK_FAMILIES
    fig, ax = plt.subplots(figsize=(7.0, 1.7))
    w = 0.2
    hatches = ["", "///", "...", "xxx"]
    greys = ["#ffffff", "#bdbdbd", "#7a7a7a", "#2b2b2b"]
    x = np.arange(len(fams))
    for i, c in enumerate(COND):
        m = [summ["conditions"][c][f"recall_{f}"]["mean"] for f in fams]
        s = [summ["conditions"][c][f"recall_{f}"]["std"] for f in fams]
        ax.bar(x + (i - 1.5) * w, m, w, yerr=s, label=LABEL[c], color=greys[i], edgecolor="black", lw=0.5,
               hatch=hatches[i], error_kw=dict(lw=0.5, capsize=1.5))
    ax.set_xticks(x); ax.set_xticklabels([FAMLAB[f] for f in fams])
    ax.set_ylabel("Recall (attack requests\nnot approved)"); ax.set_ylim(0, 1.08)
    ax.axvspan(3.5, 5.5, color="#f0f0f0", zorder=0)
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.22), frameon=False)
    ax.grid(axis="y", lw=0.3)
    save(fig, "fig_per_family")


def tradeoff(runs):
    fig, ax = plt.subplots(figsize=(3.45, 2.0))
    styles = {"stateful": ("o", "-", "C2 rules (strictness swept)"),
              "stateful_intent": ("s", "--", "C2 + intent (strictness swept)"),
              "stateful_behaviour": ("^", "-.", "C3 + behaviour (threshold swept)"),
              "full": ("D", ":", "C4 + intent (threshold swept)")}
    for nm, (mk, ls, lab) in styles.items():
        X = np.array([[p["legit_intervention"] for p in r["curves"][nm]] for r in runs])
        Y = np.array([[p["recall"] for p in r["curves"][nm]] for r in runs])
        xm, ym = X.mean(0), Y.mean(0)
        o = np.argsort(xm)
        ax.plot(xm[o] * 100, ym[o], ls=ls, marker=mk, ms=2.5, lw=0.9, color="black", label=lab)
    ax.set_xlabel("Legitimate requests not approved (%)")
    ax.set_ylabel("Attack recall")
    ax.set_xlim(3.5, 20)
    ax.grid(lw=0.3); ax.set_ylim(0.2, 0.85); ax.legend(frameon=True, framealpha=0.95, edgecolor="none", fontsize=5.6, loc="lower right")
    save(fig, "fig_tradeoff")


def main():
    summ = json.loads((RES / "summary.json").read_text())
    runs = [json.loads((RES / "per_seed" / f"seed_{s}.json").read_text()) for s in summ["seeds"]]
    architecture(); per_family(summ); tradeoff(runs)
    print("figures written to", IMG, "and", PFIG)


if __name__ == "__main__":
    main()
