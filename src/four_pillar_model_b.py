#!/usr/bin/env python3
"""Model B on the full 4-pillar feature set: LOOCV prediction of log labor productivity.

Features: all 23 features of the four pillars (GDP per capita PPP and the target are excluded).
Preprocessing inside each fold: selective log1p (non-negative & skew > 0.75, chosen on the full
cross-section as a fixed rule), KNN imputation (k=5), standardization.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNetCV, HuberRegressor, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import train_models as tm  # noqa: E402
import four_pillar_model as fp  # noqa: E402

OUT = ROOT / "outputs"
SEED = 42


def main():
    df = fp.load()
    log_feats, _ = fp.log_choice(df, fp.ALL_FEATURES)
    tm.LOG_FEATURES = log_feats
    feats = list(fp.ALL_FEATURES)
    X = df[feats].astype(float)
    y = np.log(df[tm.TARGET_B].astype(float).to_numpy())
    models = {
        "Ridge": RidgeCV(alphas=np.logspace(-3, 3, 25)),
        "ElasticNet": ElasticNetCV(l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 1.0], alphas=np.logspace(-3, 1, 30),
                                   max_iter=50000, random_state=SEED),
        "Huber": HuberRegressor(max_iter=5000),
        "RandomForest": RandomForestRegressor(n_estimators=500, min_samples_leaf=2, random_state=SEED),
        "XGBoost": XGBRegressor(n_estimators=300, max_depth=2, learning_rate=0.05, reg_lambda=5.0,
                                reg_alpha=0.5, min_child_weight=4, subsample=0.8, colsample_bytree=0.8,
                                random_state=SEED, n_jobs=1, verbosity=0),
        "LightGBM": LGBMRegressor(n_estimators=300, max_depth=2, num_leaves=4, learning_rate=0.05,
                                  reg_lambda=5.0, reg_alpha=0.5, min_child_samples=5, subsample=0.8,
                                  subsample_freq=1, colsample_bytree=0.8, random_state=SEED, n_jobs=1,
                                  verbose=-1),
    }
    rows = []
    for name, est in models.items():
        pipe = Pipeline([("pre", tm.make_preprocessor(feats)), ("model", est)])
        pred = tm.loo_predictions(pipe, X, y)
        pipe.fit(X, y)
        order = tm.transformed_feature_order(pipe.named_steps["pre"], feats)
        perm = permutation_importance(pipe, X, y, n_repeats=50, random_state=SEED, scoring="r2")
        imp = dict(sorted({f: round(float(v), 4) for f, v in zip(order, perm.importances_mean)}.items(),
                          key=lambda kv: -kv[1]))
        rows.append({"model": name, "loo_r2": round(float(r2_score(y, pred)), 4),
                     "loo_rmse": round(float(np.sqrt(mean_squared_error(y, pred))), 4),
                     "loo_mae": round(float(mean_absolute_error(y, pred)), 4),
                     "permutation_importance_in_sample": json.dumps(imp)})
    out = pd.DataFrame(rows)
    prior = pd.read_csv(OUT / "commodities_model_b.csv")
    prior = prior[prior.variant == "with_commodities"][["model", "loo_r2", "loo_rmse", "loo_mae"]].rename(
        columns={"loo_r2": "prior_commodities_loo_r2", "loo_rmse": "prior_commodities_loo_rmse",
                 "loo_mae": "prior_commodities_loo_mae"})
    out = out.merge(prior, on="model", how="left")
    out.to_csv(OUT / "four_pillar_model_b.csv", index=False)
    pd.set_option("display.width", 220)
    print("features", feats)
    print("log1p", log_feats)
    print(out.drop(columns="permutation_importance_in_sample").to_string(index=False))
    edu = fp.PILLARS["pillar4_education_jobs"]
    for r in rows:
        imp = json.loads(r["permutation_importance_in_sample"])
        pos = {f: list(imp).index(f) + 1 for f in edu}
        print(r["model"], "top6", list(imp.items())[:6], "edu/jobs rank", pos)


if __name__ == "__main__":
    main()
