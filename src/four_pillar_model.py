#!/usr/bin/env python3
"""Four sign-aligned pillar sub-indices and the 4-Pillar Composite Abundance Score.

Pillars (each feature oriented so that higher = better before combining):
  P1 Tech, AI & Innovation: Global AI Index 2026, R&D % GDP, researchers/million, scientific articles/million,
     high-tech exports %, internet users %, fixed broadband per 100
  P2 Clean Energy & Institutions: low-carbon electricity share %, electricity kWh/capita,
     WGI government effectiveness, WGI regulatory quality
  P3 Commodities & Resource Security: energy self-sufficiency, freshwater m3/capita, arable land ha/person,
     cereal kg/capita, mineral rents % GDP, ores & metals exports % of merchandise exports
  P4 Education & Jobs: tertiary enrolment %, government education spending % GDP, mean years of schooling,
     labour force participation 15-64 %, employment rate (100 - unemployment %), wage & salaried workers %

Method per pillar:
  selective log1p (non-negative and skew > 0.75) -> KNN imputation (k=5) -> z-standardise ->
  equal-weighted mean of the pillar's z-scores -> rescale 0-100 across the 45 countries.
Because every feature enters with a positive sign, a higher value of any pillar feature can never lower
that pillar's sub-index (unlike unsupervised PCA, where mineral rents and ores exports loaded negatively).
Composite (primary) = 35% P1 Tech & AI + 20% P2 Clean Energy & Institutions + 20% P3 Commodities &
Resource Security + 25% P4 Education & Jobs. Sensitivity checks: equal 25% per pillar, and
40% P1 + 20% each of P2-P4.
Population-residualized: each pillar's z-mean is regressed on log10(population); residuals are rescaled
0-100 and averaged with the same weights.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import skew, spearmanr, pearsonr
from sklearn.impute import KNNImputer
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import train_models as tm  # noqa: E402

DATA = ROOT / "data" / "abundance_countries_4pillar.csv"
OUT = ROOT / "outputs"
SEED = 42
N_BOOT = 500

PILLARS = {
    "pillar1_tech_ai_innovation": ["global_ai_index_2026", "rd_expenditure_pct_gdp", "researchers_per_million",
                                   "scientific_articles_per_million", "high_tech_exports_pct_manufactured",
                                   "internet_users_pct", "fixed_broadband_per_100"],
    "pillar2_clean_energy_institutions": ["low_carbon_electricity_share_pct", "electricity_demand_kwh_per_capita",
                                          "gov_effectiveness_wgi", "regulatory_quality_wgi"],
    "pillar3_commodities_resource_security": ["energy_self_sufficiency_pct", "renewable_internal_freshwater_m3_per_capita",
                                              "arable_land_ha_per_person", "cereal_production_kg_per_capita",
                                              "mineral_rents_pct_gdp", "ores_metals_exports_pct_merchandise"],
    "pillar4_education_jobs": ["tertiary_enrollment_gross_pct", "gov_education_expenditure_pct_gdp",
                               "mean_years_schooling", "labor_force_participation_15_64_pct",
                               "employment_rate_pct", "wage_salaried_workers_pct"],
}
ALL_FEATURES = [f for v in PILLARS.values() for f in v]
HARMONIZE = ALL_FEATURES + ["robot_density_per_10k", tm.TARGET_B, "gdp_per_capita_ppp", "unemployment_pct"]
WEIGHTS_PRIMARY = {"pillar1_tech_ai_innovation": 0.35, "pillar2_clean_energy_institutions": 0.20,
                   "pillar3_commodities_resource_security": 0.20, "pillar4_education_jobs": 0.25}
WEIGHTS_EQUAL = {p: 0.25 for p in PILLARS}
WEIGHTS_TECH = {"pillar1_tech_ai_innovation": 0.40, "pillar2_clean_energy_institutions": 0.20,
                "pillar3_commodities_resource_security": 0.20, "pillar4_education_jobs": 0.20}


def load() -> pd.DataFrame:
    df = pd.read_csv(DATA)
    for col in HARMONIZE:
        h = f"{col}_harmonized"
        if h in df.columns:
            df[col] = df[h]
    pop = json.loads((ROOT / "raw" / "commodities" / "SP.POP.TOTL.json").read_text())
    latest = {}
    for row in pop[1]:
        if row["value"] is not None:
            iso = row["countryiso3code"]
            if iso not in latest or int(row["date"]) > latest[iso][0]:
                latest[iso] = (int(row["date"]), float(row["value"]))
    df["population"] = df["iso3"].map(lambda i: latest[i][1])
    df["log10_population"] = np.log10(df["population"])
    return df


SQRT_FEATURES = {"cereal_production_kg_per_capita"}
ASINH50_FEATURES = {"energy_self_sufficiency_pct"}


def asinh50(x):
    return np.arcsinh(np.asarray(x, dtype=float) / 50.0)


def log_choice(df: pd.DataFrame, features: list[str]) -> tuple[list[str], list[dict]]:
    chosen, rows = [], []
    for f in features:
        x = df[f].astype(float).dropna()
        s = float(skew(x, bias=False))
        nonneg = bool((x >= 0).all())
        if f in SQRT_FEATURES:
            tname = "sqrt"
            xt = np.sqrt(x)
            use = False
        elif f in ASINH50_FEATURES:
            tname = "asinh50"
            xt = asinh50(x)
            use = False
        elif nonneg and s > 0.75:
            tname = "log1p"
            xt = np.log1p(x)
            use = True
            chosen.append(f)
        else:
            tname = "none"
            xt = x
            use = False
        rows.append({"feature": f, "n": int(len(x)), "missing": int(df[f].isna().sum()), "min": round(float(x.min()), 4),
                     "skew_raw": round(s, 3),
                     "skew_log1p": round(float(skew(np.log1p(x), bias=False)), 3) if nonneg else None,
                     "transform_applied": tname,
                     "skew_after_transform": round(float(skew(xt, bias=False)), 3),
                     "log1p_applied": use,
                     "pillar": next((p for p, v in PILLARS.items() if f in v), "")})
    return chosen, rows


class PillarScorer:
    """Fits preprocessing on a reference frame; transforms any frame with the same features."""

    def __init__(self, log_features: list[str]):
        self.log_features = set(log_features)

    def fit(self, df: pd.DataFrame):
        self.params = {}
        for p, feats in PILLARS.items():
            X = self._log(df, feats)
            imp = KNNImputer(n_neighbors=5).fit(X)
            sc = StandardScaler().fit(imp.transform(X))
            self.params[p] = (feats, imp, sc)
        return self

    def _log(self, df, feats):
        X = df[feats].astype(float).copy()
        for f in feats:
            if f in SQRT_FEATURES:
                X[f] = np.sqrt(X[f])
            elif f in ASINH50_FEATURES:
                X[f] = asinh50(X[f])
            elif f in self.log_features:
                X[f] = np.log1p(X[f])
        return X

    def zmeans(self, df: pd.DataFrame) -> pd.DataFrame:
        out = {}
        for p, (feats, imp, sc) in self.params.items():
            Z = sc.transform(imp.transform(self._log(df, feats)))
            out[p] = Z.mean(axis=1)
        return pd.DataFrame(out, index=df.index)


def minmax(x):
    x = np.asarray(x, dtype=float)
    return (x - x.min()) / (x.max() - x.min()) * 100.0


def rank(x):
    return pd.Series(-np.asarray(x)).rank(method="min").astype(int).to_numpy()


def composite(scores: pd.DataFrame, weights: dict) -> np.ndarray:
    return sum(scores[p].to_numpy() * w for p, w in weights.items())


def main():
    df = load()
    log_feats, skew_rows = log_choice(df, ALL_FEATURES)
    pd.DataFrame(skew_rows).to_csv(OUT / "four_pillar_skewness.csv", index=False)
    scorer = PillarScorer(log_feats).fit(df)
    zm = scorer.zmeans(df)

    res = df[["iso3", "country", "population"]].copy()
    scaled = pd.DataFrame({p: minmax(zm[p]) for p in PILLARS})
    for p in PILLARS:
        res[p] = scaled[p]
    res["composite_primary"] = composite(scaled, WEIGHTS_PRIMARY)
    res["rank_primary"] = rank(res["composite_primary"])
    res["composite_equal_25"] = composite(scaled, WEIGHTS_EQUAL)
    res["composite_tech40"] = composite(scaled, WEIGHTS_TECH)
    res["rank_equal_25"] = rank(res["composite_equal_25"])
    res["rank_tech40"] = rank(res["composite_tech40"])

    # population residualization of each pillar z-mean
    lp = df[["log10_population"]].to_numpy()
    resid = pd.DataFrame({p: zm[p] - LinearRegression().fit(lp, zm[[p]]).predict(lp).ravel() for p in PILLARS})
    rscaled = pd.DataFrame({p: minmax(resid[p]) for p in PILLARS})
    for p in PILLARS:
        res[f"resid_{p}"] = rscaled[p]
    res["resid_composite_primary"] = composite(rscaled, WEIGHTS_PRIMARY)
    res["resid_rank_primary"] = rank(res["resid_composite_primary"])
    res["resid_composite_equal_25"] = composite(rscaled, WEIGHTS_EQUAL)
    res["resid_rank_equal_25"] = rank(res["resid_composite_equal_25"])

    major = (df["population"] >= 15_000_000).to_numpy()
    res["major_rank_primary"] = np.nan
    res.loc[major, "major_rank_primary"] = rank(res.loc[major, "composite_primary"])
    res["major_rank_equal_25"] = np.nan
    res.loc[major, "major_rank_equal_25"] = rank(res.loc[major, "composite_equal_25"])
    res["major_rank_tech40"] = np.nan
    res.loc[major, "major_rank_tech40"] = rank(res.loc[major, "composite_tech40"])

    # bootstrap: resample countries, refit preprocessing, score all
    rng = np.random.default_rng(SEED)
    n = len(df)
    br = np.zeros((N_BOOT, n))
    for b in range(N_BOOT):
        idx = rng.integers(0, n, n)
        s = PillarScorer(log_feats).fit(df.iloc[idx])
        z = s.zmeans(df)
        # rescale with the bootstrap reference min/max
        zb = s.zmeans(df.iloc[idx])
        sc = pd.DataFrame({p: (z[p] - zb[p].min()) / (zb[p].max() - zb[p].min()) * 100 for p in PILLARS})
        br[b] = rank(composite(sc, WEIGHTS_PRIMARY))
    res["boot_rank_p05"] = np.percentile(br, 5, axis=0)
    res["boot_rank_p95"] = np.percentile(br, 95, axis=0)
    res["boot_prob_top10"] = (br <= 10).mean(axis=0)

    # compare with previous rankings
    prev_pca = pd.read_csv(OUT / "before_commodities" / "all_countries_scored.csv")[["iso3", "readiness_rank"]]
    res = res.merge(prev_pca.rename(columns={"readiness_rank": "rank_pca_core_previous"}), on="iso3", how="left")
    comm = pd.read_csv(OUT / "commodities_model_a_comparison.csv")[["iso3", "rank_with_commodities"]]
    res = res.merge(comm.rename(columns={"rank_with_commodities": "rank_pca_with_commodities"}), on="iso3", how="left")
    res["rank_shift_primary_vs_equal"] = res["rank_equal_25"] - res["rank_primary"]
    res = res.sort_values("rank_primary")
    res.round(3).to_csv(OUT / "four_pillar_scores.csv", index=False)

    # monotonicity check: perturb each feature upward for each country; pillar must not decrease
    mono = {}
    for p, feats in PILLARS.items():
        ok = True
        for f in feats:
            d2 = df.copy()
            # only observed values are raised; missing values stay missing (they are imputed)
            d2[f] = d2[f] + 0.01 * (df[f].max() - df[f].min() + 1e-9)
            ok &= bool((scorer.zmeans(d2)[p] >= zm[p] - 1e-12).all())
        mono[p] = ok

    metrics = {
        "pillars": PILLARS,
        "log1p_features": log_feats,
        "method": __doc__.strip().splitlines()[0],
        "weights_primary": WEIGHTS_PRIMARY,
        "weights_equal": WEIGHTS_EQUAL, "weights_tech40": WEIGHTS_TECH,
        "pillar_monotonic_in_each_feature": mono,
        "pillar_correlations_spearman": scaled.corr(method="spearman").round(3).to_dict(),
        "composite_vs_log10_population": {
            "pearson": round(float(pearsonr(res["composite_equal_25"], np.log10(res["population"])).statistic), 4),
            "spearman": round(float(spearmanr(res["composite_equal_25"], np.log10(res["population"])).statistic), 4)},
        "spearman_primary_vs_equal_25": round(float(spearmanr(res["rank_primary"], res["rank_equal_25"]).statistic), 4),
        "spearman_primary_vs_tech40": round(float(spearmanr(res["rank_primary"], res["rank_tech40"]).statistic), 4),
        "spearman_equal_vs_tech40": round(float(spearmanr(res["rank_equal_25"], res["rank_tech40"]).statistic), 4),
        "spearman_equal_vs_previous_pca_core": round(float(spearmanr(res["rank_equal_25"], res["rank_pca_core_previous"]).statistic), 4),
        "spearman_equal_vs_pca_with_commodities": round(float(spearmanr(res["rank_equal_25"], res["rank_pca_with_commodities"]).statistic), 4),
        "bootstrap": {"n": N_BOOT, "mean_spearman": round(float(np.mean([spearmanr(br[b], res.sort_values("iso3")["rank_equal_25"]).statistic for b in range(N_BOOT)])), 4)}
        if False else None,
    }
    top = lambda col, k=10: res.dropna(subset=[col]).sort_values(col).head(k)["country"].tolist()
    metrics["top10"] = {
        "overall_primary": top("rank_primary"),
        "major_economies_primary": top("major_rank_primary"),
        "population_residualized_primary": top("resid_rank_primary"),
        "overall_equal_25": top("rank_equal_25"),
        "overall_tech40": top("rank_tech40"),
        "major_economies_equal_25": top("major_rank_equal_25"),
        "major_economies_tech40": top("major_rank_tech40"),
        "population_residualized_equal_25": top("resid_rank_equal_25"),
    }
    watch = ["CAN", "AUS", "NOR", "USA", "SWE", "FIN", "CHN", "SGP", "LUX", "BRA", "CHL"]
    metrics["watchlist"] = res[res.iso3.isin(watch)][["country", "rank_equal_25", "rank_tech40", "major_rank_equal_25",
                                                     "resid_rank_equal_25", "rank_pca_core_previous",
                                                     "rank_pca_with_commodities"]].to_dict("records")
    (OUT / "four_pillar_metrics.json").write_text(json.dumps(metrics, indent=2, default=str))

    pd.set_option("display.width", 250)
    cols = ["rank_primary", "country", "composite_primary"] + list(PILLARS) + [
        "rank_equal_25", "composite_equal_25", "rank_shift_primary_vs_equal", "major_rank_primary", "resid_rank_primary",
        "rank_tech40", "major_rank_equal_25", "resid_rank_equal_25", "boot_rank_p05", "boot_rank_p95", "boot_prob_top10",
        "rank_pca_core_previous", "rank_pca_with_commodities"]
    print(res[cols].round(1).to_string(index=False))
    print(pd.DataFrame(skew_rows).to_string(index=False))
    print(json.dumps({k: v for k, v in metrics.items() if k not in ("pillars",)}, indent=1, default=str))


if __name__ == "__main__":
    main()
