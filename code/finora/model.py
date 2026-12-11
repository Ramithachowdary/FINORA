"""Behavioural risk model (LightGBM by default, XGBoost as an alternative)."""
from __future__ import annotations

import numpy as np
import pandas as pd


class RiskModel:
    def __init__(self, kind: str = "lgbm", features: list[str] | None = None, seed: int = 0):
        self.kind, self.features, self.seed = kind, list(features or []), seed
        self.model = None

    def fit(self, Xtr: pd.DataFrame, ytr, Xva: pd.DataFrame, yva):
        ytr, yva = np.asarray(ytr), np.asarray(yva)
        spw = float(min((ytr == 0).sum() / max((ytr == 1).sum(), 1), 20.0))
        Xtr, Xva = Xtr[self.features].to_numpy(np.float32), Xva[self.features].to_numpy(np.float32)
        if self.kind == "lgbm":
            import lightgbm as lgb
            self.model = lgb.LGBMClassifier(
                n_estimators=600, learning_rate=0.05, num_leaves=31, min_child_samples=20,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.8, scale_pos_weight=spw,
                random_state=self.seed, n_jobs=4, verbose=-1)
            self.model.fit(Xtr, ytr, eval_X=(Xva,), eval_y=(yva,), eval_metric="average_precision",
                           callbacks=[lgb.early_stopping(50, verbose=False)])
            self._booster = self.model.booster_
        elif self.kind == "xgb":
            import xgboost as xgb
            self.model = xgb.XGBClassifier(
                n_estimators=600, learning_rate=0.05, max_depth=6, subsample=0.8, colsample_bytree=0.8,
                scale_pos_weight=spw, eval_metric="aucpr", early_stopping_rounds=50,
                random_state=self.seed, n_jobs=4, tree_method="hist")
            self.model.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)
            self._booster = self.model.get_booster()
        else:
            raise ValueError(self.kind)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X[self.features].to_numpy(np.float32))[:, 1]

    def predict_one(self, feats: dict) -> float:
        x = np.array([[feats[f] for f in self.features]], dtype=np.float32)
        if self.kind == "lgbm":
            return float(self._booster.predict(x)[0])
        import xgboost as xgb
        return float(self._booster.inplace_predict(x)[0])

    def importances(self) -> dict[str, float]:
        if self.kind == "lgbm":
            imp = self._booster.feature_importance(importance_type="gain")
            return dict(zip(self.features, map(float, imp)))
        sc = self._booster.get_score(importance_type="gain")
        return {f: float(sc.get(f"f{i}", sc.get(f, 0.0))) for i, f in enumerate(self.features)}
