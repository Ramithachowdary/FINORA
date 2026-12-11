from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score

from . import config as C


def evaluate(y, decisions, rank, families, amounts, shifted=None) -> dict:
    y = np.asarray(y).astype(int)
    dec = np.asarray(decisions)
    flagged = dec != C.APPROVE
    fam = np.asarray(families)
    amt = np.asarray(amounts, dtype=float)
    tp = int((flagged & (y == 1)).sum()); fp = int((flagged & (y == 0)).sum())
    fn = int((~flagged & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    legit = y == 0
    att = y == 1
    out = dict(
        precision=prec, recall=rec, f1=f1,
        pr_auc=float(average_precision_score(y, rank)),
        false_approve_rate=float((~flagged[att]).mean()),
        attack_value_approved=float(amt[att & ~flagged].sum() / amt[att].sum()),
        legit_intervention=float(flagged[legit].mean()),
        legit_step_up=float((dec[legit] == C.STEP_UP).mean()),
        legit_quarantine=float((dec[legit] == C.QUARANTINE).mean()),
        legit_deny=float((dec[legit] == C.DENY).mean()),
        legit_review=float(np.isin(dec[legit], [C.STEP_UP, C.QUARANTINE]).mean()),
        n_legit=int(legit.sum()), n_attack=int(att.sum()),
    )
    for f in C.ATTACK_FAMILIES:
        m = fam == f
        out[f"recall_{f}"] = float(flagged[m].mean()) if m.any() else float("nan")
    if shifted is not None:
        sh = np.asarray(shifted).astype(bool)
        out["legit_intervention_shifted"] = float(flagged[legit & sh].mean())
        out["legit_intervention_unshifted"] = float(flagged[legit & ~sh].mean())
    return out
