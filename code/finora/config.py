"""Shared constants for the FINORA prototype and benchmark."""

CATEGORIES = [
    "groceries", "electronics", "travel", "utilities", "subscriptions",
    "dining", "office", "pharmacy", "fashion", "books",
]
MERCHANTS_PER_CATEGORY = 40
BLOCKED_PER_CATEGORY = 2          # merchants on the global payee blocklist

ATTACK_FAMILIES = [
    "budget_splitting", "velocity_burst", "merchant_drift",
    "intent_violation", "payee_swap", "slow_drift", "overt_violation",
]
HELD_OUT_FAMILIES = ["payee_swap", "slow_drift"]   # never seen in train/val (RQ3)

N_AGENTS = 300
N_DAYS = 120
TRAIN_END_DAY = 70     # days [0, 70)  -> train
VAL_END_DAY = 90       # days [70, 90) -> validation ; [90, 120) -> test
SHIFT_START_DAY = 90   # benign behaviour shifts begin with the test period
FESTIVAL_DAYS = (100, 108)

SEEDS = list(range(10))

# Decision labels, ordered by severity
APPROVE, STEP_UP, QUARANTINE, DENY = "APPROVE", "STEP_UP", "QUARANTINE", "DENY"
SEVERITY = {APPROVE: 0, STEP_UP: 1, QUARANTINE: 2, DENY: 3}

# Soft stateful-rule defaults (scaled by a strictness factor in sweeps)
STATEFUL_DEFAULTS = {
    "velocity_per_hour": 6,          # STEP_UP when the (k+1)th request in 60 min exceeds this
    "near_limit_frac": 0.8,          # a request >= 80% of the per-tx limit is "near limit"
    "near_limit_repeats_24h": 2,     # STEP_UP on the 3rd near-limit request in 24 h
    "new_payee_high_value_frac": 0.6 # STEP_UP for a first-time payee above 60% of the per-tx limit
}

# Target legitimate intervention rates for the learned risk tiers (chosen on validation)
ML_STEPUP_RATE = 0.02
ML_QUARANTINE_RATE = 0.005
