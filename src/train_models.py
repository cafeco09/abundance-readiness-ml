#!/usr/bin/env python3
"""Two-part ML analysis of Age-of-Abundance readiness.

Model A (unsupervised): log-transform skewed features -> KNN imputation ->
standardization -> PCA latent "Abundance Readiness" score, K-Means tiers chosen by
silhouette, and a 500-resample bootstrap of rank stability.

Model B (supervised proxy): Ridge, Random Forest and Gradient Boosting regressors
predict log labor productivity (GDP per person employed, constant PPP $) under
Leave-One-Out CV. GDP per capita and the target itself are excluded from the
predictors. Out-of-fold predictions give a "productivity potential" ranking.

There is no ground-truth label for "reaching the Age of Abundance"; both models are
proxy analyses and are described as such.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau
from sklearn.base import clone
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNetCV, HuberRegressor, RidgeCV
from scipy.stats import skew
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import LeaveOneOut
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "abundance_countries_clean.csv"  # audited, vintage-harmonized dataset
OUT = ROOT / "outputs"
SEED = 42
N_BOOT = 500

PILLARS = {
    "AI & compute": ["global_ai_index_2026", "rd_expenditure_pct_gdp", "researchers_per_million",
                     "high_tech_exports_pct_manufactured", "scientific_articles_per_million"],
    "Robotics & automation": ["robot_density_per_10k"],
    "Clean & abundant energy": ["low_carbon_electricity_share_pct", "electricity_demand_kwh_per_capita"],
    "Economy, infrastructure & institutions": ["gdp_per_capita_ppp", "internet_users_pct",
                                               "fixed_broadband_per_100", "gov_effectiveness_wgi",
                                               "regulatory_quality_wgi"],
}
FEATURES_ALL = [f for cols in PILLARS.values() for f in cols]
# Primary feature set excludes robot_density_per_10k: it is missing for 21/45 countries and the
# missingness is not random (Gulf states, emerging markets), so imputing it would distort scores.
FEATURES_A = [f for f in FEATURES_ALL if f != "robot_density_per_10k"]
TARGET_B = "labor_productivity_gdp_per_worker"
# Leakage control: GDP per capita is mechanically tied to GDP per worker, so it is excluded.
LEAKY_FOR_B = ["gdp_per_capita_ppp"]
FEATURES_B = [f for f in FEATURES_A if f not in LEAKY_FOR_B]
FEATURES_B_WITH_ROBOTS = FEATURES_B + ["robot_density_per_10k"]

# Right-skewed, strictly positive magnitude variables are log-transformed before scaling.
SQRT_FEATURES = ["cereal_production_kg_per_capita"]
ASINH50_FEATURES = ["energy_self_sufficiency_pct"]


def asinh50(x):
    return np.arcsinh(np.asarray(x, dtype=float) / 50.0)


LOG_FEATURES = ["researchers_per_million", "scientific_articles_per_million", "robot_density_per_10k",
                "electricity_demand_kwh_per_capita", "gdp_per_capita_ppp", "fixed_broadband_per_100"]

SHORT = {
    "global_ai_index_2026": "Global AI Index",
    "rd_expenditure_pct_gdp": "R&D % GDP",
    "researchers_per_million": "Researchers/million",
    "high_tech_exports_pct_manufactured": "High-tech exports %",
    "scientific_articles_per_million": "Sci. articles/million",
    "robot_density_per_10k": "Robot density",
    "low_carbon_electricity_share_pct": "Low-carbon elec. share",
    "electricity_demand_kwh_per_capita": "Electricity/capita",
    "gdp_per_capita_ppp": "GDP/capita PPP",
    "internet_users_pct": "Internet users %",
    "fixed_broadband_per_100": "Fixed broadband/100",
    "gov_effectiveness_wgi": "Gov. effectiveness",
    "regulatory_quality_wgi": "Regulatory quality",
}


def _build_transform_ct(features: list[str]) -> ColumnTransformer:
    log_cols = [f for f in features if f in LOG_FEATURES and f not in SQRT_FEATURES and f not in ASINH50_FEATURES]
    sqrt_cols = [f for f in features if f in SQRT_FEATURES]
    asinh_cols = [f for f in features if f in ASINH50_FEATURES]
    transformers = []
    if log_cols:
        transformers.append(("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one"), log_cols))
    if sqrt_cols:
        transformers.append(("sqrt", FunctionTransformer(np.sqrt, feature_names_out="one-to-one"), sqrt_cols))
    if asinh_cols:
        transformers.append(("asinh50", FunctionTransformer(asinh50, feature_names_out="one-to-one"), asinh_cols))
    return ColumnTransformer(
        transformers,
        remainder="passthrough",
        verbose_feature_names_out=False,
    )


def make_log_only(features: list[str]) -> ColumnTransformer:
    """Apply skew transforms only; leaves NaN in place so XGBoost/LightGBM use native missing handling."""
    return _build_transform_ct(features)


def make_preprocessor(features: list[str]) -> Pipeline:
    return Pipeline([
        ("log", _build_transform_ct(features)),
        ("impute", KNNImputer(n_neighbors=5)),
        ("scale", StandardScaler()),
    ])


def transformed_feature_order(pre, features: list[str]) -> list[str]:
    ct = pre.named_steps["log"] if hasattr(pre, "named_steps") else pre
    return list(ct.get_feature_names_out(features))


def orient(scores: np.ndarray, reference: np.ndarray) -> tuple[np.ndarray, int]:
    """Flip sign so the score correlates positively with the reference direction."""
    if np.corrcoef(scores, reference)[0, 1] < 0:
        return -scores, -1
    return scores, 1


def minmax(x: np.ndarray) -> np.ndarray:
    return (x - x.min()) / (x.max() - x.min()) * 100.0


def model_a(df: pd.DataFrame, metrics: dict) -> pd.DataFrame:
    X = df[FEATURES_A].astype(float)
    pre = make_preprocessor(FEATURES_A)
    Z = pre.fit_transform(X)
    order = transformed_feature_order(pre, FEATURES_A)
    ref_direction = Z.mean(axis=1)  # average standardized pillar indicator

    pca = PCA(random_state=SEED).fit(Z)
    scores_all = pca.transform(Z)
    pc1, sign1 = orient(scores_all[:, 0], ref_direction)
    pc2, sign2 = orient(scores_all[:, 1], ref_direction)

    loadings = pd.DataFrame({
        "feature": order,
        "pillar": [next(p for p, cols in PILLARS.items() if f in cols) for f in order],
        "pc1_loading": pca.components_[0] * sign1,
        "pc2_loading": pca.components_[1] * sign2,
    })
    loadings["feature_label"] = loadings["feature"].map(SHORT)
    loadings.to_csv(OUT / "pca_loadings.csv", index=False)

    metrics["model_a"] = {
        "n_countries": int(len(df)),
        "n_features": len(FEATURES_A),
        "features": FEATURES_A,
        "log_transformed_features": [f for f in FEATURES_A if f in LOG_FEATURES],
        "imputation": "KNNImputer(n_neighbors=5) fitted inside the pipeline on log/raw feature space",
        "pca_explained_variance_ratio": [round(float(v), 4) for v in pca.explained_variance_ratio_],
        "pca_eigenvalues": [round(float(v), 4) for v in pca.explained_variance_],
        "pc1_sign_flipped": sign1 == -1,
        "pc1_corr_with_mean_standardized_indicator": round(float(np.corrcoef(pc1, ref_direction)[0, 1]), 4),
        "pc1_loadings": {r.feature: round(float(r.pc1_loading), 4) for r in loadings.itertuples()},
        "pc2_loadings": {r.feature: round(float(r.pc2_loading), 4) for r in loadings.itertuples()},
    }

    # ---- clustering: choose k by silhouette on the standardized feature space
    sil = {}
    for k in range(2, 8):
        km = KMeans(n_clusters=k, n_init=50, random_state=SEED).fit(Z)
        sil[k] = float(silhouette_score(Z, km.labels_))
    best_k = max(sil, key=sil.get)
    km = KMeans(n_clusters=best_k, n_init=50, random_state=SEED).fit(Z)
    ward = AgglomerativeClustering(n_clusters=best_k, linkage="ward").fit(Z)
    ward_sil = float(silhouette_score(Z, ward.labels_))

    # label clusters as tiers ordered by mean PC1 readiness
    tmp = pd.DataFrame({"cluster": km.labels_, "pc1": pc1})
    tier_order = tmp.groupby("cluster")["pc1"].mean().sort_values(ascending=False).index.tolist()
    if best_k == 2:
        tier_names_pool = ["Tier 1: High readiness", "Tier 2: Lower readiness"]
    else:
        tier_names_pool = ["Tier 1: Frontier", "Tier 2: Advanced", "Tier 3: Scaling", "Tier 4: Emerging",
                           "Tier 5", "Tier 6", "Tier 7"]
    tier_map = {c: tier_names_pool[i] for i, c in enumerate(tier_order)}

    metrics["model_a"]["clustering"] = {
        "space": "standardized, imputed feature space (all Model A features)",
        "kmeans_silhouette_by_k": {str(k): round(v, 4) for k, v in sil.items()},
        "chosen_k": int(best_k),
        "kmeans_silhouette": round(sil[best_k], 4),
        "ward_hierarchical_silhouette_same_k": round(ward_sil, 4),
        "tier_labels_ordered_by_mean_pc1": {tier_map[c]: int((km.labels_ == c).sum()) for c in tier_order},
    }

    # ---- bootstrap stability: resample countries, refit preprocessing + PCA, score all countries
    rng = np.random.default_rng(SEED)
    n = len(df)
    boot_scores = np.zeros((N_BOOT, n))
    boot_ranks = np.zeros((N_BOOT, n))
    Xv = X.to_numpy()
    for b in range(N_BOOT):
        idx = rng.integers(0, n, n)
        pre_b = make_preprocessor(FEATURES_A)
        try:
            pre_b.fit(pd.DataFrame(Xv[idx], columns=FEATURES_A))
        except Exception:
            pre_b = pre
        Zb_all = pre_b.transform(X)
        pca_b = PCA(n_components=1, random_state=SEED).fit(pre_b.transform(pd.DataFrame(Xv[idx], columns=FEATURES_A)))
        s = pca_b.transform(Zb_all)[:, 0]
        s, _ = orient(s, pc1)
        # put on comparable scale (z) for score intervals
        boot_scores[b] = (s - s.mean()) / s.std(ddof=0)
        boot_ranks[b] = pd.Series(-s).rank(method="min").to_numpy()

    base_rank = pd.Series(-pc1).rank(method="min").to_numpy()
    res = df[["iso3", "country"]].copy()
    res["readiness_pc1"] = pc1
    res["readiness_score_0_100"] = minmax(pc1)
    res["pc2"] = pc2
    res["readiness_rank"] = base_rank.astype(int)
    res["cluster_id"] = km.labels_
    res["tier"] = [tier_map[c] for c in km.labels_]
    res["ward_cluster_id"] = ward.labels_
    res["boot_rank_median"] = np.median(boot_ranks, axis=0)
    res["boot_rank_p05"] = np.percentile(boot_ranks, 5, axis=0)
    res["boot_rank_p95"] = np.percentile(boot_ranks, 95, axis=0)
    res["boot_rank_std"] = boot_ranks.std(axis=0, ddof=1)
    res["boot_prob_top10"] = (boot_ranks <= 10).mean(axis=0)
    res["boot_prob_same_rank"] = (boot_ranks == base_rank[None, :]).mean(axis=0)
    # score intervals: bootstrap z-scores mapped back onto the 0-100 reference scale via linear fit
    ref_z = (pc1 - pc1.mean()) / pc1.std(ddof=0)
    slope, intercept = np.polyfit(ref_z, res["readiness_score_0_100"], 1)
    boot_scaled = boot_scores * slope + intercept
    res["boot_score_p05"] = np.percentile(boot_scaled, 5, axis=0)
    res["boot_score_p95"] = np.percentile(boot_scaled, 95, axis=0)
    spear = [spearmanr(boot_ranks[b], base_rank).statistic for b in range(N_BOOT)]
    metrics["model_a"]["bootstrap"] = {
        "n_resamples": N_BOOT,
        "scheme": "resample countries with replacement; refit log/KNN/scaler/PCA on the resample; score all countries; align PC1 sign to the full-sample PC1",
        "mean_spearman_rank_corr_vs_full_sample": round(float(np.mean(spear)), 4),
        "p05_spearman_rank_corr_vs_full_sample": round(float(np.percentile(spear, 5)), 4),
    }
    # Sensitivity: PCA readiness without the robotics feature and with median imputation.
    sens = {}
    feats_nr = [f for f in FEATURES_A if f != "robot_density_per_10k"]
    pre_nr = make_preprocessor(feats_nr)
    Z_nr = pre_nr.fit_transform(df[feats_nr].astype(float))
    p_nr = PCA(n_components=1, random_state=SEED).fit(Z_nr)
    s_nr, _ = orient(p_nr.transform(Z_nr)[:, 0], Z_nr.mean(axis=1))
    rank_nr = pd.Series(-s_nr).rank(method="min").to_numpy()
    sens["without_robot_density"] = {
        "pc1_explained_variance_ratio": round(float(p_nr.explained_variance_ratio_[0]), 4),
        "spearman_vs_main_rank": round(float(spearmanr(rank_nr, base_rank).statistic), 4),
        "top10": df.loc[np.argsort(rank_nr), "country"].head(10).tolist(),
    }
    pre_med = make_preprocessor(FEATURES_A)
    pre_med.steps[1] = ("impute", SimpleImputer(strategy="median"))
    Z_med = pre_med.fit_transform(X)
    p_med = PCA(n_components=1, random_state=SEED).fit(Z_med)
    s_med, _ = orient(p_med.transform(Z_med)[:, 0], Z_med.mean(axis=1))
    rank_med = pd.Series(-s_med).rank(method="min").to_numpy()
    sens["median_imputation"] = {
        "pc1_explained_variance_ratio": round(float(p_med.explained_variance_ratio_[0]), 4),
        "spearman_vs_main_rank": round(float(spearmanr(rank_med, base_rank).statistic), 4),
        "top10": df.loc[np.argsort(rank_med), "country"].head(10).tolist(),
    }
    metrics["model_a"]["sensitivity"] = sens
    res["rank_without_robot_density"] = rank_nr.astype(int)
    res["rank_median_imputation"] = rank_med.astype(int)

    res.attrs["Z"] = Z
    res.attrs["pca"] = pca
    res.attrs["sign1"] = sign1
    res.attrs["sign2"] = sign2
    res.attrs["order"] = order
    return res


def loo_predictions(model: Pipeline, X: pd.DataFrame, y: np.ndarray) -> np.ndarray:
    preds = np.zeros(len(y))
    for tr, te in LeaveOneOut().split(X):
        m = clone(model)
        m.fit(X.iloc[tr], y[tr])
        preds[te] = m.predict(X.iloc[te])
    return preds


def model_b(df: pd.DataFrame, res_a: pd.DataFrame, metrics: dict, features_b: list[str] | None = None,
            key: str = "model_b", native_missing: bool = False) -> pd.DataFrame:
    features_b = list(features_b or FEATURES_B)
    X = df[features_b].astype(float)
    y_level = df[TARGET_B].astype(float).to_numpy()
    y = np.log(y_level)
    models = {
        "Ridge": RidgeCV(alphas=np.logspace(-3, 3, 25)),
        "ElasticNet": ElasticNetCV(l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9, 0.95, 1.0],
                                   alphas=np.logspace(-3, 1, 30), cv=5, max_iter=50000, random_state=SEED),
        "Huber": HuberRegressor(epsilon=1.35, alpha=0.01, max_iter=5000),
        "RandomForest": RandomForestRegressor(n_estimators=500, min_samples_leaf=2, random_state=SEED),
        "GradientBoosting": GradientBoostingRegressor(n_estimators=300, learning_rate=0.05, max_depth=2,
                                                      random_state=SEED),
        # small-N conservative settings: shallow trees, low learning rate, strong regularisation
        "XGBoost": XGBRegressor(n_estimators=300, max_depth=2, learning_rate=0.05, reg_lambda=5.0,
                                reg_alpha=0.5, min_child_weight=4, subsample=0.8, colsample_bytree=0.8,
                                random_state=SEED, n_jobs=1, verbosity=0),
        "LightGBM": LGBMRegressor(n_estimators=300, max_depth=2, num_leaves=4, learning_rate=0.05,
                                  reg_lambda=5.0, reg_alpha=0.5, min_child_samples=5, subsample=0.8,
                                  subsample_freq=1, colsample_bytree=0.8, random_state=SEED, n_jobs=1,
                                  verbose=-1),
    }
    if native_missing:
        models = {k: v for k, v in models.items() if k in ("XGBoost", "LightGBM")}
    metrics[key] = {
        "target": TARGET_B,
        "target_definition": "World Bank SL.GDP.PCAP.EM.KD, GDP per person employed (constant 2021 PPP $), latest year; modeled on the natural-log scale",
        "target_years": sorted(df[f"{TARGET_B}_year"].dropna().astype(int).unique().tolist()),
        "features": features_b,
        "excluded_for_leakage": LEAKY_FOR_B + [TARGET_B],
        "cv": "Leave-One-Out; preprocessing (log, KNN imputation, scaling) refit inside each training fold",
        "models": {},
    }
    oof = {}
    for name, est in models.items():
        if native_missing:
            pipe = Pipeline([("pre", make_log_only(features_b)), ("model", est)])
        else:
            pipe = Pipeline([("pre", make_preprocessor(features_b)), ("model", est)])
        pred = loo_predictions(pipe, X, y)
        oof[name] = pred
        pred_level = np.exp(pred)
        metrics[key]["models"][name] = {
            "loo_r2_log_scale": round(float(r2_score(y, pred)), 4),
            "loo_rmse_log_scale": round(float(np.sqrt(mean_squared_error(y, pred))), 4),
            "loo_mae_log_scale": round(float(mean_absolute_error(y, pred)), 4),
            "loo_r2_level_scale": round(float(r2_score(y_level, pred_level)), 4),
            "loo_rmse_level_ppp_usd": round(float(np.sqrt(mean_squared_error(y_level, pred_level))), 1),
            "loo_mae_level_ppp_usd": round(float(mean_absolute_error(y_level, pred_level)), 1),
        }
        pipe.fit(X, y)
        pre = pipe.named_steps["pre"]
        order = transformed_feature_order(pre, features_b)
        perm = permutation_importance(pipe, X, y, n_repeats=50, random_state=SEED, scoring="r2")
        imp = {f: round(float(v), 4) for f, v in zip(features_b, perm.importances_mean)}
        metrics[key]["models"][name]["permutation_importance_in_sample_r2_drop"] = dict(
            sorted(imp.items(), key=lambda kv: -kv[1]))
        if name == "Ridge":
            coefs = pipe.named_steps["model"].coef_
            metrics[key]["models"][name]["alpha"] = float(pipe.named_steps["model"].alpha_)
            metrics[key]["models"][name]["standardized_coefficients"] = dict(
                sorted({f: round(float(c), 4) for f, c in zip(order, coefs)}.items(), key=lambda kv: -abs(kv[1])))
        if name in ("RandomForest", "GradientBoosting", "XGBoost", "LightGBM"):
            fi = pipe.named_steps["model"].feature_importances_
            fi = np.asarray(fi, dtype=float)
            if fi.sum() > 0:
                fi = fi / fi.sum()
            metrics[key]["models"][name]["impurity_importance"] = dict(
                sorted({f: round(float(c), 4) for f, c in zip(order, fi)}.items(), key=lambda kv: -kv[1]))

    # naive baseline: predict training mean
    base = np.array([np.delete(y, i).mean() for i in range(len(y))])
    metrics[key]["baseline_mean_predictor"] = {
        "loo_r2_log_scale": round(float(r2_score(y, base)), 4),
        "loo_rmse_log_scale": round(float(np.sqrt(mean_squared_error(y, base))), 4),
        "loo_mae_log_scale": round(float(mean_absolute_error(y, base)), 4),
    }

    best = max(models, key=lambda m: metrics[key]["models"][m]["loo_r2_log_scale"])
    metrics[key]["best_model_by_loo_r2"] = best
    # ensemble of out-of-fold predictions (average on log scale) as a robustness check
    ens = np.mean([oof[m] for m in models], axis=0)
    metrics[key]["ensemble_mean_of_oof"] = {
        "loo_r2_log_scale": round(float(r2_score(y, ens)), 4),
        "loo_rmse_log_scale": round(float(np.sqrt(mean_squared_error(y, ens))), 4),
        "loo_mae_log_scale": round(float(mean_absolute_error(y, ens)), 4),
    }

    out = df[["iso3", "country"]].copy()
    out["labor_productivity"] = y_level
    for m in models:
        out[f"pred_log_productivity_oof_{m}"] = oof[m]
        out[f"pred_productivity_oof_{m}"] = np.exp(oof[m])
    out["pred_log_productivity_oof_ensemble"] = ens
    out["potential_rank_best_model"] = pd.Series(-oof[best]).rank(method="min").astype(int)
    out["potential_rank_ensemble"] = pd.Series(-ens).rank(method="min").astype(int)
    out["actual_productivity_rank"] = pd.Series(-y_level).rank(method="min").astype(int)
    # residual: positive = productivity above what its abundance-pillar features predict
    out["log_residual_actual_minus_pred_ensemble"] = y - ens

    a_rank = res_a.set_index("iso3").loc[out["iso3"], "readiness_rank"].to_numpy()
    rho, p = spearmanr(a_rank, out["potential_rank_ensemble"])
    tau, _ = kendalltau(a_rank, out["potential_rank_ensemble"])
    rho_act, _ = spearmanr(a_rank, out["actual_productivity_rank"])
    metrics[key]["rank_comparison"] = {
        "spearman_model_a_readiness_vs_model_b_ensemble_potential": round(float(rho), 4),
        "spearman_p_value": float(p),
        "kendall_model_a_vs_model_b_ensemble": round(float(tau), 4),
        "spearman_model_a_readiness_vs_actual_productivity": round(float(rho_act), 4),
        "note": "Model A includes GDP per capita PPP; Model B excludes it and predicts productivity, so the rankings answer different questions.",
    }
    return out


def momentum(df: pd.DataFrame) -> pd.DataFrame:
    cols = ["labor_productivity_cagr_pct_per_yr", "lowcarbon_kwh_pc_cagr_pct_per_yr", "rd_pct_gdp_change_pp_per_yr"]
    m = df[["iso3", "country"] + cols].copy()
    z = m[cols].apply(lambda s: (s - s.mean()) / s.std(ddof=0))
    m["momentum_index_mean_z"] = z.mean(axis=1, skipna=True)
    m["momentum_rank"] = (-m["momentum_index_mean_z"]).rank(method="min").astype(int)
    m["momentum_components_available"] = m[cols].notna().sum(axis=1)
    return m.sort_values("momentum_rank")


def charts(res: pd.DataFrame, metrics: dict) -> None:
    tiers = list(dict.fromkeys(res.sort_values("readiness_rank")["tier"]))
    all_tiers = sorted(res["tier"].unique())
    palette = ["#1b4f72", "#2e86c1", "#76b7b2", "#f2b134", "#d95f59", "#8c6bb1", "#999999"]
    color = {t: palette[i % len(palette)] for i, t in enumerate(all_tiers)}

    top = res.sort_values("readiness_rank").head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(12.5, 8))
    y = np.arange(len(top))
    score = top["readiness_score_0_100"].to_numpy()
    lo = np.clip(score - top["boot_score_p05"].to_numpy(), 0, None)
    hi = np.clip(top["boot_score_p95"].to_numpy() - score, 0, None)
    ax.barh(y, score, color=[color[t] for t in top["tier"]], edgecolor="white", height=0.72)
    ax.errorbar(score, y, xerr=[lo, hi], fmt="none", ecolor="#333333", elinewidth=1.2, capsize=3)
    for yi, (s, r, p) in enumerate(zip(score, top["boot_rank_median"], top["boot_prob_top10"])):
        ax.text(s + max(hi[yi], 0) + 1.2, yi, f"{s:.1f}  (boot. median rank {r:.0f}; P(top 10)={p:.2f})",
                va="center", fontsize=8.5, color="#222222")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{int(r)}. {c}" for r, c in zip(top["readiness_rank"], top["country"])], fontsize=10)
    ax.set_xlabel("ML Abundance Readiness Score (PC1 of standardized pillars, rescaled 0–100)", fontsize=10)
    ax.set_xlim(0, 150)
    ax.set_title("Top 15 countries by ML Abundance Readiness (PCA, Model A) "
                 f"Error bars: 5th–95th percentile across {N_BOOT} bootstrap resamples", fontsize=12)
    handles = [plt.Rectangle((0, 0), 1, 1, color=color[t]) for t in all_tiers]
    ax.legend(handles, all_tiers, title="K-Means tier", loc="upper left", bbox_to_anchor=(1.005, 1.0), fontsize=9, frameon=True)
    ax.grid(axis="x", alpha=0.3)
    for spine in ["top", "right"]:
        ax.spines[spine].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "top15_abundance_readiness.png", dpi=180)
    plt.close(fig)

    # PCA biplot
    Z = res.attrs["Z"]
    pca = res.attrs["pca"]
    s1, s2 = res.attrs["sign1"], res.attrs["sign2"]
    fig, ax = plt.subplots(figsize=(12, 9))
    for t in all_tiers:
        m = (res["tier"] == t).to_numpy()
        ax.scatter(res.loc[m, "readiness_pc1"], res.loc[m, "pc2"], s=55, color=color[t], label=t,
                   edgecolor="white", zorder=3)
    for _, r in res.iterrows():
        ax.annotate(r["iso3"], (r["readiness_pc1"], r["pc2"]), fontsize=7.5, xytext=(4, 3),
                    textcoords="offset points", color="#222222")
    load = pca.components_[:2].T * np.array([s1, s2])
    scale = 0.85 * max(np.abs(res["readiness_pc1"]).max(), np.abs(res["pc2"]).max()) / np.abs(load).max()
    pillar_color = {"AI & compute": "#b03a2e", "Robotics & automation": "#6c3483",
                    "Clean & abundant energy": "#1e8449", "Economy, infrastructure & institutions": "#1a5276"}
    from adjustText import adjust_text
    texts = []
    for j, f in enumerate(res.attrs["order"]):
        pillar = next(p for p, cols in PILLARS.items() if f in cols)
        ax.arrow(0, 0, load[j, 0] * scale, load[j, 1] * scale, color=pillar_color[pillar], alpha=0.75,
                 head_width=0.08, length_includes_head=True, zorder=2)
        texts.append(ax.text(load[j, 0] * scale * 1.05, load[j, 1] * scale * 1.05, SHORT[f], fontsize=8,
                             color=pillar_color[pillar], ha="center", va="center"))
    country_texts = [t for t in ax.texts if t not in texts]
    adjust_text(texts, add_objects=country_texts, ax=ax, expand=(1.3, 1.5),
                arrowprops=dict(arrowstyle="-", color="#888888", lw=0.6))
    ev = pca.explained_variance_ratio_
    ax.axhline(0, color="#bbbbbb", lw=0.8)
    ax.axvline(0, color="#bbbbbb", lw=0.8)
    ax.set_xlabel(f"PC1 – Abundance Readiness ({ev[0] * 100:.1f}% of variance)", fontsize=10)
    ax.set_ylabel(f"PC2 ({ev[1] * 100:.1f}% of variance)", fontsize=10)
    ax.set_title("Abundance readiness: PCA biplot with K-Means tiers and pillar feature loadings", fontsize=12)
    tier_handles, tier_labels = ax.get_legend_handles_labels()
    leg1 = ax.legend(tier_handles, tier_labels, title="K-Means tier", loc="lower right", fontsize=8.5)
    ax.add_artist(leg1)
    pillar_handles = [plt.Line2D([0], [0], color=c, lw=2) for c in pillar_color.values()]
    ax.legend(pillar_handles, list(pillar_color), title="Feature pillar", loc="upper left", fontsize=8.5)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "abundance_clusters_pca.png", dpi=180)
    plt.close(fig)


def load_modeling_frame(path: Path) -> pd.DataFrame:
    """Read the clean dataset and use the vintage-harmonized columns as the modeling values."""
    df = pd.read_csv(path)
    for col in FEATURES_ALL + [TARGET_B]:
        h = f"{col}_harmonized"
        if h in df.columns:
            df[col] = df[h]
    return df


def skewness_table(df: pd.DataFrame) -> dict:
    out = {}
    for col in FEATURES_ALL:
        x = df[col].astype(float).dropna()
        raw = float(skew(x, bias=False))
        logged = float(skew(np.log1p(x), bias=False)) if (x >= 0).all() else None
        out[col] = {"n": int(len(x)), "skew_raw": round(raw, 3),
                    "skew_log1p": None if logged is None else round(logged, 3),
                    "log1p_applied_in_pipeline": col in LOG_FEATURES}
    return out


def rank_series(score: np.ndarray) -> np.ndarray:
    return pd.Series(-score).rank(method="min").to_numpy().astype(int)


def pca_rank(df: pd.DataFrame, features: list[str]) -> tuple[np.ndarray, float]:
    pre = make_preprocessor(features)
    Z = pre.fit_transform(df[features].astype(float))
    pca = PCA(n_components=1, random_state=SEED).fit(Z)
    s, _ = orient(pca.transform(Z)[:, 0], Z.mean(axis=1))
    return rank_series(s), float(pca.explained_variance_ratio_[0])


def main() -> None:
    OUT.mkdir(exist_ok=True)
    df = load_modeling_frame(DATA)
    metrics: dict = {"dataset": {
        "source_file": str(DATA.relative_to(ROOT)),
        "primary_feature_set": "core features excluding robot_density_per_10k; harmonized columns (observations before 2020 set missing)",
        "n_countries": int(len(df)),
        "missingness": {c: {"missing": int(df[c].isna().sum()), "rate": round(float(df[c].isna().mean()), 4)}
                        for c in FEATURES_A + [TARGET_B]},
    }}
    metrics["dataset"]["missingness_robot_density"] = {
        "missing": int(df["robot_density_per_10k"].isna().sum()),
        "rate": round(float(df["robot_density_per_10k"].isna().mean()), 4),
        "missing_countries": df.loc[df["robot_density_per_10k"].isna(), "iso3"].tolist(),
    }
    metrics["skewness"] = skewness_table(df)
    res_a = model_a(df, metrics)
    res_b = model_b(df, res_a, metrics)
    mom = momentum(df)

    # ---- sensitivity 1: complete-case countries with observed IFR robot density, with robots included
    cc_mask = df["robot_density_per_10k"].notna().to_numpy()
    cc = df.loc[cc_mask].reset_index(drop=True)
    core_rank_cc, _ = pca_rank(cc, FEATURES_A)
    robot_rank_cc, evr_cc = pca_rank(cc, FEATURES_ALL)
    primary_rank_cc = res_a.loc[cc_mask, "readiness_rank"].rank(method="min").to_numpy().astype(int)
    sens = {
        "complete_case_robot_density": {
            "n": int(cc_mask.sum()),
            "countries": cc["iso3"].tolist(),
            "pc1_explained_variance_ratio_with_robots": round(evr_cc, 4),
            "spearman_primary_core_rank_vs_complete_case_with_robots": round(float(spearmanr(primary_rank_cc, robot_rank_cc).statistic), 4),
            "spearman_complete_case_core_rank_vs_complete_case_with_robots": round(float(spearmanr(core_rank_cc, robot_rank_cc).statistic), 4),
            "top10_complete_case_with_robots": cc.loc[np.argsort(robot_rank_cc), "country"].head(10).tolist(),
            "top10_primary_within_complete_case": cc.loc[np.argsort(primary_rank_cc), "country"].head(10).tolist(),
        }
    }
    # ---- sensitivity 2: vintage filtering (keep stale pre-2020 values) on the primary core features
    raw = pd.read_csv(DATA)
    stale_rank, evr_stale = pca_rank(raw, FEATURES_A)
    sens["vintage_unfiltered"] = {
        "description": "primary core features but keeping pre-2020 observations (AUS 2010, BRA 2014, GBR 2017 researchers)",
        "pc1_explained_variance_ratio": round(evr_stale, 4),
        "spearman_vs_harmonized_primary": round(float(spearmanr(stale_rank, res_a["readiness_rank"]).statistic), 4),
        "top10": raw.loc[np.argsort(stale_rank), "country"].head(10).tolist(),
        "rank_changes": {iso: {"harmonized": int(h), "unfiltered": int(u)}
                         for iso, h, u in zip(df["iso3"], res_a["readiness_rank"], stale_rank) if int(h) != int(u)},
    }
    metrics["sensitivity"] = sens
    sens_df = pd.DataFrame({
        "iso3": cc["iso3"], "country": cc["country"],
        "primary_rank_within_complete_case": primary_rank_cc,
        "complete_case_core_rank": core_rank_cc,
        "complete_case_with_robots_rank": robot_rank_cc,
    }).sort_values("complete_case_with_robots_rank")
    sens_df.to_csv(OUT / "robot_density_complete_case_sensitivity.csv", index=False)
    vdf = pd.DataFrame({"iso3": df["iso3"], "country": df["country"],
                        "rank_harmonized_primary": res_a["readiness_rank"].to_numpy(),
                        "rank_vintage_unfiltered": stale_rank}).sort_values("rank_harmonized_primary")
    vdf.to_csv(OUT / "vintage_sensitivity.csv", index=False)

    # ---- Model B variants: with robot density (KNN-imputed) and native missing handling for XGB/LGBM
    dummy = res_a
    model_b(df, dummy, metrics, features_b=FEATURES_B_WITH_ROBOTS, key="model_b_with_robot_density")
    model_b(df, dummy, metrics, features_b=FEATURES_B_WITH_ROBOTS, key="model_b_native_missing_with_robot_density",
            native_missing=True)
    model_b(df, dummy, metrics, features_b=FEATURES_B, key="model_b_native_missing_core", native_missing=True)

    allc = res_a.merge(res_b.drop(columns=["country"]), on="iso3").merge(
        mom.drop(columns=["country"]), on="iso3")
    allc = allc.sort_values("readiness_rank")
    num = allc.select_dtypes(include="number").columns
    allc[num] = allc[num].round(4)
    allc.to_csv(OUT / "all_countries_scored.csv", index=False)

    top_cols = ["readiness_rank", "country", "iso3", "readiness_score_0_100", "readiness_pc1", "tier",
                "boot_rank_median", "boot_rank_p05", "boot_rank_p95", "boot_prob_top10",
                "potential_rank_ensemble", "potential_rank_best_model", "actual_productivity_rank",
                "momentum_rank", "rank_without_robot_density", "rank_median_imputation"]
    allc.head(10)[top_cols].to_csv(OUT / "top10_rankings.csv", index=False)
    mom.round(4).to_csv(OUT / "momentum_fast_risers.csv", index=False)

    charts(res_a, metrics)
    (OUT / "metrics.json").write_text(json.dumps(metrics, indent=2))

    pd.set_option("display.width", 220)
    print(allc.head(15)[top_cols].to_string(index=False))
    print(json.dumps(metrics["model_a"]["clustering"], indent=1))
    print(json.dumps(metrics["model_b"]["models"], indent=1)[:3000])
    print(json.dumps(metrics["model_b"]["rank_comparison"], indent=1))
    print(mom.head(10).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
