#!/usr/bin/env python3
"""R2-weighted supervised ensemble (ElasticNet, XGBoost, Ridge, LightGBM) + 50/50 blend with 4-pillar composite."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import ElasticNetCV, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import train_models as tm
import four_pillar_model as fp

SEED = 42
df = fp.load()
scores = pd.read_csv(ROOT / "outputs/four_pillar_scores.csv")
model_b_metrics = pd.read_csv(ROOT / "outputs/four_pillar_model_b.csv").set_index("model")

log_feats, _ = fp.log_choice(df, fp.ALL_FEATURES)
tm.LOG_FEATURES = log_feats
feats = list(fp.ALL_FEATURES)
X = df[feats].astype(float)
y = np.log(df[tm.TARGET_B].astype(float).to_numpy())

models = {
    "ElasticNet": ElasticNetCV(l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 1.0], alphas=np.logspace(-3, 1, 30),
                               max_iter=50000, random_state=SEED),
    "XGBoost": XGBRegressor(n_estimators=300, max_depth=2, learning_rate=0.05, reg_lambda=5.0,
                            reg_alpha=0.5, min_child_weight=4, subsample=0.8, colsample_bytree=0.8,
                            random_state=SEED, n_jobs=1, verbosity=0),
    "Ridge": RidgeCV(alphas=np.logspace(-3, 3, 25)),
    "LightGBM": LGBMRegressor(n_estimators=300, max_depth=2, num_leaves=4, learning_rate=0.05,
                              reg_lambda=5.0, reg_alpha=0.5, min_child_samples=5, subsample=0.8,
                              subsample_freq=1, colsample_bytree=0.8, random_state=SEED, n_jobs=1,
                              verbose=-1),
}

top4 = ["ElasticNet", "XGBoost", "Ridge", "LightGBM"]
weights = np.array([model_b_metrics.loc[m, "loo_r2"] for m in top4], dtype=float)
weights = weights / weights.sum()

preds = {}
for m in top4:
    pipe = Pipeline([("pre", tm.make_preprocessor(feats)), ("model", models[m])])
    preds[m] = tm.loo_predictions(pipe, X, y)

ens_pred = sum(w * preds[m] for w, m in zip(weights, top4))
ens_r2 = r2_score(y, ens_pred)
ens_rmse = float(np.sqrt(mean_squared_error(y, ens_pred)))
ens_mae = mean_absolute_error(y, ens_pred)

eq_pred = sum(preds[m] for m in top4) / len(top4)
eq_r2 = r2_score(y, eq_pred)
eq_rmse = float(np.sqrt(mean_squared_error(y, eq_pred)))
eq_mae = mean_absolute_error(y, eq_pred)

print(f"R2-Weighted Ensemble: LOO R2={ens_r2:.4f}, RMSE={ens_rmse:.4f}, MAE={ens_mae:.4f}")
print(f"Equal-Weighted Ensemble: LOO R2={eq_r2:.4f}, RMSE={eq_rmse:.4f}, MAE={eq_mae:.4f}")
print("Weights:", dict(zip(top4, np.round(weights, 4))))

ens_0_100 = 100.0 * (ens_pred - ens_pred.min()) / (ens_pred.max() - ens_pred.min())

out = scores[["iso3", "country", "population", "composite_primary", "rank_primary",
              "resid_composite_primary", "resid_rank_primary",
              "composite_equal_25", "rank_equal_25", "resid_composite_equal_25", "resid_rank_equal_25"]].copy()
pred_df = pd.DataFrame({
    "iso3": df["iso3"],
    "supervised_ens_log_prod": ens_pred,
    "supervised_ens_score": ens_0_100,
    "pred_elasticnet": preds["ElasticNet"],
    "pred_xgboost": preds["XGBoost"],
    "pred_ridge": preds["Ridge"],
    "pred_lightgbm": preds["LightGBM"],
})
out = out.merge(pred_df, on="iso3")
out["supervised_ens_rank"] = out["supervised_ens_score"].rank(ascending=False, method="min").astype(int)

# 50/50 Blend: primary 4-Pillar Composite (35/20/20/25) + Supervised Ensemble
out["blended_score"] = 0.5 * out["composite_primary"] + 0.5 * out["supervised_ens_score"]
out["blended_rank"] = out["blended_score"].rank(ascending=False, method="min").astype(int)

# Population-adjusted supervised ensemble & blend
log_pop = np.log10(out["population"].values)
slope, intercept = np.polyfit(log_pop, out["supervised_ens_log_prod"].values, 1)
resid_ens = out["supervised_ens_log_prod"].values - (slope * log_pop + intercept)
out["resid_supervised_ens_score"] = 100.0 * (resid_ens - resid_ens.min()) / (resid_ens.max() - resid_ens.min())
out["resid_blended_score"] = 0.5 * out["resid_composite_primary"] + 0.5 * out["resid_supervised_ens_score"]
out["resid_blended_rank"] = out["resid_blended_score"].rank(ascending=False, method="min").astype(int)

major_mask = out["population"] >= 15_000_000
out.loc[major_mask, "major_blended_rank"] = out.loc[major_mask, "blended_score"].rank(ascending=False, method="min").astype(int)

out = out.sort_values("blended_rank")
out.to_csv(ROOT / "outputs/ensemble_blend_rankings.csv", index=False)

rho = spearmanr(out["composite_primary"], out["supervised_ens_score"]).statistic
rho_eq = spearmanr(out["composite_primary"], out["composite_equal_25"]).statistic
rho_eq_ens = spearmanr(out["composite_equal_25"], out["supervised_ens_score"]).statistic
print(f"\nSpearman(Primary 35/20/20/25 Composite, Supervised Ensemble) = {rho:.4f}")
print(f"Spearman(Primary 35/20/20/25 Composite, Equal 25/25/25/25 Composite) = {rho_eq:.4f}")
print(f"Spearman(Equal 25/25/25/25 Composite, Supervised Ensemble) = {rho_eq_ens:.4f}")

print("\n=== TOP 10 PRIMARY 4-PILLAR COMPOSITE (35% Tech & AI, 20% Clean Energy, 20% Commodities, 25% Education & Jobs) ===")
t = out.sort_values("rank_primary").head(10).copy()
t["shift_vs_equal"] = t["rank_equal_25"] - t["rank_primary"]
print(t[["rank_primary", "country", "composite_primary", "rank_equal_25", "composite_equal_25", "shift_vs_equal"]].round(2).to_string(index=False))

print("\n=== TOP 10 BLENDED CONSENSUS (50% Primary 4-Pillar + 50% Supervised Ensemble) ===")
print(out[["blended_rank", "country", "blended_score", "composite_primary", "rank_primary", "supervised_ens_score", "supervised_ens_rank"]].head(10).to_string(index=False))

print("\n=== TOP 10 SUPERVISED ENSEMBLE ONLY ===")
print(out.sort_values("supervised_ens_rank")[["supervised_ens_rank", "country", "supervised_ens_score", "rank_primary"]].head(10).to_string(index=False))

print("\n=== TOP 10 MAJOR ECONOMIES (>=15M) BLENDED ===")
print(out[major_mask].sort_values("major_blended_rank")[["major_blended_rank", "country", "blended_score", "composite_primary", "supervised_ens_score"]].head(10).to_string(index=False))

print("\n=== TOP 10 POPULATION-ADJUSTED BLENDED ===")
print(out.sort_values("resid_blended_rank")[["resid_blended_rank", "country", "resid_blended_score", "resid_rank_primary"]].head(10).to_string(index=False))

out["rank_diff"] = out["rank_primary"] - out["supervised_ens_rank"]
print("\nHigher in Supervised Ensemble than 4-Pillar:")
print(out.sort_values("rank_diff", ascending=False)[["country", "rank_primary", "supervised_ens_rank", "rank_diff"]].head(5).to_string(index=False))
print("\nHigher in 4-Pillar than Supervised Ensemble:")
print(out.sort_values("rank_diff", ascending=True)[["country", "rank_primary", "supervised_ens_rank", "rank_diff"]].head(5).to_string(index=False))
