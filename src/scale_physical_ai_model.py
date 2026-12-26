#!/usr/bin/env python3
"""Scale & Physical-AI track, Dual-Track Combined score, and supervised ML comparison.

Scale & Physical-AI Index (0-100), sign-aligned and positive:
  electricity_generation_twh, electricity_generation_added_5y_twh, manufacturing_value_added_usd,
  high_tech_exports_usd, rd_capital_usd_ppp, global_ai_index_2026.
  Transform: log1p when all observed values are >= 0 and skew > 0.75 (same rule as the 4-pillar model).
  electricity_generation_added_5y_twh contains negative values (countries whose generation fell), so it
  uses the signed log  sign(x) * log1p(|x|), the order-preserving extension of log1p, when |skew| > 0.75.
  Then KNN imputation (k=5) -> z-standardise -> equal-weighted mean -> rescale 0-100.

Per-Capita Readiness = primary 4-Pillar Composite (35% Tech & AI, 20% Clean Energy & Institutions,
  20% Commodities & Resource Security, 25% Education & Jobs), from outputs/four_pillar_scores.csv.

Dual-Track Combined Score = 50% Per-Capita Readiness + 50% Scale & Physical-AI Index.

Supervised comparison: the R^2-weighted LOOCV ensemble (ElasticNet, Ridge, XGBoost, LightGBM) predicting
  log GDP per worker, with the 23 pillar features vs the 23 pillar features + the 5 new scale features.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import skew, spearmanr
from sklearn.impute import KNNImputer
from sklearn.linear_model import ElasticNetCV, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import train_models as tm  # noqa: E402
import four_pillar_model as fp  # noqa: E402

DATA = ROOT / "data" / "abundance_countries_full.csv"
OUT = ROOT / "outputs"
SEED = 42

SCALE_FEATURES = [
    "electricity_generation_twh",
    "electricity_generation_added_5y_twh",
    "manufacturing_value_added_const2015_usd",
    "high_tech_exports_const2015_usd",
    "rd_capital_usd_ppp",
    "global_ai_index_2026",
]
NEW_SCALE_FEATURES = [f for f in SCALE_FEATURES if f != "global_ai_index_2026"]


def signed_log1p(x):
    x = np.asarray(x, dtype=float)
    return np.sign(x) * np.log1p(np.abs(x))


def choose_transforms(df: pd.DataFrame, feats: list[str]) -> tuple[dict[str, str], list[dict]]:
    choice, rows = {}, []
    for f in feats:
        x = df[f].astype(float).dropna()
        s = float(skew(x, bias=False))
        nonneg = bool((x >= 0).all())
        if nonneg and s > 0.75:
            t = "log1p"
        elif (not nonneg) and abs(s) > 0.75:
            t = "signed_log1p"
        else:
            t = "none"
        choice[f] = t
        xt = np.log1p(x) if t == "log1p" else (signed_log1p(x) if t == "signed_log1p" else x)
        rows.append({"feature": f, "n": int(len(x)), "missing": int(df[f].isna().sum()),
                     "min": float(x.min()), "max": float(x.max()), "skew_raw": round(s, 3),
                     "transform": t, "skew_after_transform": round(float(skew(xt, bias=False)), 3)})
    return choice, rows


def transform(df: pd.DataFrame, feats: list[str], choice: dict[str, str]) -> pd.DataFrame:
    X = df[feats].astype(float).copy()
    for f in feats:
        if choice[f] == "log1p":
            X[f] = np.log1p(X[f])
        elif choice[f] == "signed_log1p":
            X[f] = signed_log1p(X[f])
    return X


def scale_index(df: pd.DataFrame, feats: list[str], choice: dict[str, str]) -> tuple[np.ndarray, pd.DataFrame]:
    X = transform(df, feats, choice)
    Xi = pd.DataFrame(KNNImputer(n_neighbors=5).fit_transform(X), columns=feats, index=df.index)
    Z = pd.DataFrame(StandardScaler().fit_transform(Xi), columns=feats, index=df.index)
    m = Z.mean(axis=1).to_numpy()
    return (m - m.min()) / (m.max() - m.min()) * 100.0, Z


def rank_desc(x) -> np.ndarray:
    return pd.Series(-np.asarray(x, dtype=float)).rank(method="min").astype(int).to_numpy()


def ensemble_loocv(df: pd.DataFrame, feats: list[str], log_feats: list[str], weights_from: pd.DataFrame):
    tm.LOG_FEATURES = list(log_feats)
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
    preds, per_model = {}, {}
    for m in top4:
        pipe = Pipeline([("pre", tm.make_preprocessor(feats)), ("model", models[m])])
        preds[m] = tm.loo_predictions(pipe, X, y)
        per_model[m] = float(r2_score(y, preds[m]))
    # weights proportional to each model's own LOOCV R^2 within this feature set (same rule as ensemble_blend.py)
    w = np.array([max(per_model[m], 0.0) for m in top4])
    w = w / w.sum()
    ens = sum(wi * preds[m] for wi, m in zip(w, top4))
    return {
        "n_features": len(feats),
        "ensemble_loo_r2": round(float(r2_score(y, ens)), 4),
        "ensemble_loo_rmse": round(float(np.sqrt(mean_squared_error(y, ens))), 4),
        "ensemble_loo_mae": round(float(mean_absolute_error(y, ens)), 4),
        "per_model_loo_r2": {m: round(per_model[m], 4) for m in top4},
        "weights": {m: round(float(wi), 4) for m, wi in zip(top4, w)},
    }, ens


def main() -> None:
    OUT.mkdir(exist_ok=True)
    df = pd.read_csv(DATA)
    scores = pd.read_csv(OUT / "four_pillar_scores.csv")

    choice, skew_rows = choose_transforms(df, SCALE_FEATURES)
    pd.DataFrame(skew_rows).to_csv(OUT / "scale_physical_ai_skewness.csv", index=False)
    idx, Z = scale_index(df, SCALE_FEATURES, choice)

    res = df[["iso3", "country"]].copy()
    res["population"] = res["iso3"].map(scores.set_index("iso3")["population"])
    for f in SCALE_FEATURES + ["robot_density_per_10k"]:
        res[f] = df[f]
    for f in SCALE_FEATURES:
        res[f"z_{f}"] = Z[f].to_numpy()
    res["scale_physical_ai_index"] = idx
    res["scale_rank"] = rank_desc(idx)

    pc = scores.set_index("iso3")
    res["per_capita_readiness"] = res["iso3"].map(pc["composite_primary"])
    res["per_capita_rank"] = res["iso3"].map(pc["rank_primary"]).astype(int)
    res["dual_track_combined_score"] = 0.5 * res["per_capita_readiness"] + 0.5 * res["scale_physical_ai_index"]
    res["dual_track_rank"] = rank_desc(res["dual_track_combined_score"])
    major = res["population"] >= 15_000_000
    res["major_dual_track_rank"] = np.nan
    res.loc[major, "major_dual_track_rank"] = rank_desc(res.loc[major, "dual_track_combined_score"])

    blend = pd.read_csv(OUT / "ensemble_blend_rankings.csv").set_index("iso3")
    res["supervised_ens_score"] = res["iso3"].map(blend["supervised_ens_score"])
    res["blended_rank_per_capita_ml"] = res["iso3"].map(blend["blended_rank"]).astype(int)

    # quadrant by medians
    mx = float(res["scale_physical_ai_index"].median())
    my = float(res["per_capita_readiness"].median())
    def quad(r):
        hi_s = r["scale_physical_ai_index"] >= mx
        hi_p = r["per_capita_readiness"] >= my
        if hi_s and hi_p:
            return "Dual Abundance Leaders"
        if hi_p:
            return "Per-Capita Pioneers"
        if hi_s:
            return "Scale Powerhouses"
        return "Emerging"
    res["quadrant"] = res.apply(quad, axis=1)

    # sensitivity: add robot density (24/45 observed) to the scale index
    rob_feats = SCALE_FEATURES + ["robot_density_per_10k"]
    rob_choice, _ = choose_transforms(df, rob_feats)
    rob_idx, _ = scale_index(df, rob_feats, rob_choice)
    res["scale_index_with_robot_density"] = rob_idx
    res["scale_rank_with_robot_density"] = rank_desc(rob_idx)

    # monotonicity: raising any scale feature for any country must not lower its index
    # one country at a time: raising an observed value must not lower that country's index
    mono = {}
    for f in SCALE_FEATURES:
        ok = True
        step = 0.01 * (df[f].max() - df[f].min())
        for i in df.index[df[f].notna()]:
            d2 = df.copy()
            d2.loc[i, f] = d2.loc[i, f] + step
            idx2, _ = scale_index(d2, SCALE_FEATURES, choice)
            ok &= bool(idx2[i] >= idx[i] - 1e-9)
        mono[f] = ok

    # supervised ML comparison
    dfm = df.copy()
    for col in fp.HARMONIZE:
        h = f"{col}_harmonized"
        if h in dfm.columns:
            dfm[col] = dfm[h]
    base_feats = list(fp.ALL_FEATURES)
    base_log, _ = fp.log_choice(dfm, base_feats)
    prior_b = pd.read_csv(OUT / "four_pillar_model_b.csv")
    base_metrics, _ = ensemble_loocv(dfm, base_feats, base_log, prior_b)
    ext_feats = base_feats + NEW_SCALE_FEATURES
    ext_log = list(base_log) + [f for f in NEW_SCALE_FEATURES if choice[f] == "log1p"]
    # signed-log the generation-added feature in the extended model, mirroring the index transform
    if choice["electricity_generation_added_5y_twh"] == "signed_log1p":
        dfm["electricity_generation_added_5y_twh"] = signed_log1p(dfm["electricity_generation_added_5y_twh"])
    ext_metrics, ext_pred = ensemble_loocv(dfm, ext_feats, ext_log, prior_b)

    # Two unified scenarios.
    # Scenario 1, Everyday Readiness per Person: 50% primary 4-pillar composite (23 indicators)
    #   + 50% 28-feature supervised ensemble (23 pillar + 5 scale features), LOOCV predictions rescaled 0-100.
    # Scenario 2, Dual-Track Scale & Readiness: 50% Scenario 1 + 50% Scale & Physical-AI Index.
    ens28 = pd.Series(np.asarray(ext_pred, dtype=float), index=dfm["iso3"].to_numpy())
    ens28_0_100 = 100.0 * (ens28 - ens28.min()) / (ens28.max() - ens28.min())
    pillars = scores.set_index("iso3")
    two = pd.DataFrame({"iso3": res["iso3"].to_numpy()})
    two["country"] = two["iso3"].map(res.set_index("iso3")["country"])
    two["population"] = two["iso3"].map(res.set_index("iso3")["population"])
    two["pillar1_tech_ai"] = two["iso3"].map(pillars["pillar1_tech_ai_innovation"])
    two["pillar2_energy_inst"] = two["iso3"].map(pillars["pillar2_clean_energy_institutions"])
    two["pillar3_commodities"] = two["iso3"].map(pillars["pillar3_commodities_resource_security"])
    two["pillar4_edu_jobs"] = two["iso3"].map(pillars["pillar4_education_jobs"])
    two["composite_primary"] = two["iso3"].map(pillars["composite_primary"])
    two["supervised_ens_28feat"] = two["iso3"].map(ens28_0_100)
    two["scenario1_everyday_readiness"] = 0.5 * two["composite_primary"] + 0.5 * two["supervised_ens_28feat"]
    two["scenario1_rank"] = rank_desc(two["scenario1_everyday_readiness"])
    two["scale_physical_ai_index"] = two["iso3"].map(res.set_index("iso3")["scale_physical_ai_index"])
    two["scale_rank"] = two["iso3"].map(res.set_index("iso3")["scale_rank"]).astype(int)
    two["scenario2_dual_track"] = 0.5 * two["scenario1_everyday_readiness"] + 0.5 * two["scale_physical_ai_index"]
    two["scenario2_rank"] = rank_desc(two["scenario2_dual_track"])
    major2 = two["population"] >= 15_000_000
    two["major_economy_scenario2_rank"] = pd.Series(pd.NA, index=two.index, dtype="Int64")
    two.loc[major2, "major_economy_scenario2_rank"] = rank_desc(two.loc[major2, "scenario2_dual_track"])

    mx2 = float(two["scale_physical_ai_index"].median())
    my2 = float(two["scenario1_everyday_readiness"].median())

    def quad2(r):
        hi_s = r["scale_physical_ai_index"] >= mx2
        hi_p = r["scenario1_everyday_readiness"] >= my2
        if hi_s and hi_p:
            return "Dual Abundance Leaders"
        if hi_p:
            return "Per-Capita Pioneers"
        if hi_s:
            return "Scale Powerhouses"
        return "Emerging"

    two["quadrant"] = two.apply(quad2, axis=1)
    two = two[[
        "iso3", "country", "population", "quadrant",
        "pillar1_tech_ai", "pillar2_energy_inst", "pillar3_commodities", "pillar4_edu_jobs",
        "composite_primary", "supervised_ens_28feat", "scenario1_everyday_readiness", "scenario1_rank",
        "scale_physical_ai_index", "scale_rank", "scenario2_dual_track", "scenario2_rank",
        "major_economy_scenario2_rank",
    ]].sort_values(["scenario2_rank", "iso3"])
    two.round(4).to_csv(OUT / "two_scenario_rankings.csv", index=False)

    # Keep the intermediate scale table's quadrant aligned with the Scenario 1 axis.
    res["quadrant"] = res["iso3"].map(two.set_index("iso3")["quadrant"])

    res = res.sort_values("dual_track_rank")
    res.round(4).to_csv(OUT / "scale_physical_ai_scores.csv", index=False)

    metrics = {
        "scale_features": SCALE_FEATURES,
        "transforms": choice,
        "missing": {f: int(df[f].isna().sum()) for f in SCALE_FEATURES},
        "index_monotonic_in_each_feature": mono,
        "quadrant_median_scale": round(mx, 3),
        "quadrant_median_per_capita": round(my, 3),
        "quadrant_counts": res["quadrant"].value_counts().to_dict(),
        "spearman_scale_vs_per_capita": round(float(spearmanr(res["scale_physical_ai_index"], res["per_capita_readiness"]).statistic), 4),
        "spearman_scale_vs_log10_population": round(float(spearmanr(res["scale_physical_ai_index"], np.log10(res["population"])).statistic), 4),
        "spearman_scale_vs_scale_with_robot_density": round(float(spearmanr(res["scale_physical_ai_index"], res["scale_index_with_robot_density"]).statistic), 4),
        "robot_density_observed": int(df["robot_density_per_10k"].notna().sum()),
        "supervised_ml_loocv": {
            "pillar_features_only": base_metrics,
            "pillar_plus_scale_features": ext_metrics,
            "added_features": NEW_SCALE_FEATURES,
        },
        "two_scenarios": {
            "scenario1": "50% primary 4-pillar composite (23 indicators, 35/20/20/25) + 50% 28-feature supervised ensemble, both on 0-100",
            "scenario2": "50% scenario1_everyday_readiness + 50% scale_physical_ai_index",
            "quadrant_x": "scale_physical_ai_index",
            "quadrant_y": "scenario1_everyday_readiness",
            "quadrant_median_scale": round(mx2, 3),
            "quadrant_median_scenario1": round(my2, 3),
            "quadrant_counts": two["quadrant"].value_counts().to_dict(),
            "top10_scenario1": two.sort_values("scenario1_rank")["country"].head(10).tolist(),
            "top10_scenario2": two.sort_values("scenario2_rank")["country"].head(10).tolist(),
        },
        "top10_scale": res.sort_values("scale_rank")["country"].head(10).tolist(),
        "top10_dual_track": res.sort_values("dual_track_rank")["country"].head(10).tolist(),
        "top10_scale_with_robot_density": res.sort_values("scale_rank_with_robot_density")["country"].head(10).tolist(),
    }
    (OUT / "scale_physical_ai_metrics.json").write_text(json.dumps(metrics, indent=2, default=str))

    pd.set_option("display.width", 220)
    print(pd.DataFrame(skew_rows).to_string(index=False))
    print("\n=== TOP 10 SCALE & PHYSICAL-AI (BUILDERS) ===")
    print(res.sort_values("scale_rank")[["scale_rank", "country", "scale_physical_ai_index", "per_capita_readiness"]].round(2).to_string(index=False))
    print("\n=== TOP 10 DUAL-TRACK COMBINED (50% PER-CAPITA 35/20/20/25 + 50% SCALE) ===")
    print(res.sort_values("dual_track_rank")[["dual_track_rank", "country", "dual_track_combined_score", "per_capita_readiness",
                                              "per_capita_rank", "scale_physical_ai_index", "scale_rank", "quadrant"]].round(2).to_string(index=False))
    print("\n=== QUADRANTS ===")
    for q in ["Dual Abundance Leaders", "Per-Capita Pioneers", "Scale Powerhouses", "Emerging"]:
        print(q + ":", ", ".join(res[res.quadrant == q].sort_values("dual_track_rank")["country"]))
    print("\n=== SUPERVISED ML LOOCV ===")
    print(json.dumps(metrics["supervised_ml_loocv"], indent=1))
    print("\nrobot-density sensitivity: observed", metrics["robot_density_observed"], "/45; Spearman vs main scale index",
          metrics["spearman_scale_vs_scale_with_robot_density"])
    print("top10 scale with robot density:", metrics["top10_scale_with_robot_density"])
    print("monotonic:", mono)
    print("\n=== SCENARIO 1: EVERYDAY READINESS PER PERSON ===")
    print(two.sort_values("scenario1_rank")[["scenario1_rank", "country", "scenario1_everyday_readiness",
                                             "composite_primary", "supervised_ens_28feat"]].round(2).head(10).to_string(index=False))
    print("\n=== SCENARIO 2: DUAL-TRACK SCALE & READINESS ===")
    print(two.sort_values("scenario2_rank")[["scenario2_rank", "country", "scenario2_dual_track",
                                             "scenario1_everyday_readiness", "scale_physical_ai_index", "quadrant"]].round(2).head(10).to_string(index=False))
    print("\n=== TWO-SCENARIO QUADRANTS ===")
    for q in ["Dual Abundance Leaders", "Per-Capita Pioneers", "Scale Powerhouses", "Emerging"]:
        print(q + ":", ", ".join(two[two.quadrant == q].sort_values("scenario2_rank")["country"]))


if __name__ == "__main__":
    main()
