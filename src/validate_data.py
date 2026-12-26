#!/usr/bin/env python3
"""Automated validation of data/abundance_countries_clean.csv.

Checks:
  1. lowcarbon_kwh_pc_latest == electricity_demand_kwh_per_capita * low_carbon_electricity_share_pct / 100
  2. base * (1 + cagr/100) ** window_years == latest for every CAGR column
  3. latest_share - base_share == share change (pp), and pp / window_years == pp_per_yr
  4. no harmonized modeling value has an observation year < 2020, and vintage gaps are consistent
  5. derived windows start at the documented base year (2020 for energy and productivity)
Exit code 1 if any check fails.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data" / "abundance_countries_clean.csv"
TOL = 1e-6

HARMONIZED = [
    "global_ai_index_2026", "rd_expenditure_pct_gdp", "researchers_per_million",
    "high_tech_exports_pct_manufactured", "scientific_articles_per_million", "robot_density_per_10k",
    "low_carbon_electricity_share_pct", "electricity_demand_kwh_per_capita", "gdp_per_capita_ppp",
    "internet_users_pct", "fixed_broadband_per_100", "gov_effectiveness_wgi", "regulatory_quality_wgi",
    "labor_productivity_gdp_per_worker",
]


def close(a: pd.Series, b: pd.Series, tol: float = TOL) -> pd.Series:
    both_nan = a.isna() & b.isna()
    return both_nan | np.isclose(a.astype(float), b.astype(float), rtol=tol, atol=tol)



def wb_latest(code):
    payload = json.loads((ROOT / "raw" / "commodities" / f"{code}.json").read_text())
    best = {}
    for row in payload[1]:
        if row["value"] is not None:
            iso, y = row["countryiso3code"], int(row["date"])
            if iso not in best or y > best[iso][0]:
                best[iso] = (y, float(row["value"]))
    return best


def validate_commodities(results_all):
    path = ROOT / "data" / "abundance_countries_with_commodities.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    clean = pd.read_csv(CLEAN)

    def check(name, ok):
        bad = df.loc[~ok, "iso3"].tolist()
        results_all.append(("commodities: " + name, bool(ok.all()), len(df) - len(bad), bad))

    check("45 countries, same set as clean file", pd.Series([len(df) == 45 and set(df.iso3) == set(clean.iso3)] * len(df)))
    shared = [c for c in clean.columns if c in df.columns]
    same = pd.Series(True, index=df.index)
    a = df.sort_values("iso3").reset_index(drop=True)
    b = clean.sort_values("iso3").reset_index(drop=True)
    for c in shared:
        if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
            same &= close(a[c], b[c], 1e-6)
        else:
            same &= (a[c].astype(str) == b[c].astype(str)) | (a[c].isna() & b[c].isna())
    check("pre-existing clean columns unchanged", same)

    check("energy_self_sufficiency_pct == 100 - net_energy_imports_pct_energy_use",
          close(df["energy_self_sufficiency_pct"], 100.0 - df["net_energy_imports_pct_energy_use"]))
    pop = wb_latest("SP.POP.TOTL")
    praw = json.loads((ROOT / "raw" / "commodities" / "SP.POP.TOTL.json").read_text())
    pyear = {}
    for row in praw[1]:
        if row["value"] is not None:
            pyear.setdefault(row["countryiso3code"], {})[int(row["date"])] = float(row["value"])
    implied = []
    for r in df.itertuples():
        if pd.isna(r.cereal_production_tonnes):
            implied.append(np.nan)
        else:
            implied.append(r.cereal_production_tonnes / pyear[r.iso3][int(r.cereal_production_kg_per_capita_year)] * 1000.0)
    check("cereal_production_kg_per_capita == tonnes / population(same year) * 1000",
          close(df["cereal_production_kg_per_capita"], pd.Series(implied, index=df.index), 1e-5))

    raw_map = {"net_energy_imports_pct_energy_use": "EG.IMP.CONS.ZS", "mineral_rents_pct_gdp": "NY.GDP.MINR.RT.ZS",
               "ores_metals_exports_pct_merchandise": "TX.VAL.MMTL.ZS.UN",
               "renewable_internal_freshwater_m3_per_capita": "ER.H2O.INTR.PC",
               "arable_land_ha_per_person": "AG.LND.ARBL.HA.PC"}
    for col, code in raw_map.items():
        latest = wb_latest(code)
        exp_v = df["iso3"].map(lambda i: latest[i][1] if i in latest else np.nan)
        exp_y = df["iso3"].map(lambda i: latest[i][0] if i in latest else np.nan)
        check(f"{col} equals latest value in raw World Bank snapshot {code}", close(df[col], exp_v, 1e-5))
        check(f"{col}_year equals latest year in raw snapshot", close(df[f"{col}_year"], exp_y))
    cer = pd.read_csv(ROOT / "raw" / "commodities" / "owid_cereal-production.csv")
    cl = cer.dropna(subset=["Code"]).sort_values("Year").groupby("Code").tail(1).set_index("Code")
    exp = df["iso3"].map(lambda i: 0.0 if i == "SGP" else (cl.loc[i, "Cereals - Production (tonnes)"] if i in cl.index else np.nan))
    check("cereal_production_tonnes equals latest value in raw OWID snapshot (SGP=0.0 city-state)", close(df["cereal_production_tonnes"], exp, 1e-5))
    check("sgp_cereal_zero_filled flags only SGP with 0.0 cereal",
          (df["sgp_cereal_zero_filled"].astype(bool) == (df["iso3"] == "SGP")) & df["cereal_production_kg_per_capita"].notna())

    cols = list(raw_map) + ["energy_self_sufficiency_pct", "cereal_production_kg_per_capita"]
    for col in cols:
        h, year = df[f"{col}_harmonized"], df[f"{col}_year"]
        check(f"{col}_harmonized: no value observed before 2020", h.isna() | (year >= 2020))
        check(f"vintage_gap_{col} == 2025 - year", year.isna() | (df[f"vintage_gap_{col}"] == 2025 - year))
        check(f"{col}_harmonized equals original wherever present", h.isna() | close(h, df[col]))
        check(f"{col}: missing only where source has no observation", df[col].notna() | year.isna())



def validate_edu_jobs(results_all):
    path = ROOT / "data" / "abundance_countries_4pillar.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    base = pd.read_csv(ROOT / "data" / "abundance_countries_with_commodities.csv")

    def check(name, ok):
        bad = df.loc[~ok, "iso3"].tolist()
        results_all.append(("edu_jobs: " + name, bool(ok.all()), len(df) - len(bad), bad))

    check("45 countries, same set as commodities file", pd.Series([len(df) == 45 and set(df.iso3) == set(base.iso3)] * len(df)))
    a = df.sort_values("iso3").reset_index(drop=True)
    b = base.sort_values("iso3").reset_index(drop=True)
    same = pd.Series(True, index=a.index)
    for c in base.columns:
        if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
            same &= close(a[c], b[c], 1e-6)
        else:
            same &= (a[c].astype(str) == b[c].astype(str)) | (a[c].isna() & b[c].isna())
    check("pre-existing commodities-file columns unchanged", same)
    check("employment_rate_pct == 100 - unemployment_pct",
          close(df["employment_rate_pct"], 100.0 - df["unemployment_pct"]))

    def wb_edu(code):
        payload = json.loads((ROOT / "raw" / "edu_jobs" / f"{code}.json").read_text())
        best = {}
        for row in payload[1]:
            if row["value"] is not None:
                iso, y = row["countryiso3code"], int(row["date"])
                if iso not in best or y > best[iso][0]:
                    best[iso] = (y, float(row["value"]))
        return best

    for col, code in {"tertiary_enrollment_gross_pct": "SE.TER.ENRR",
                      "gov_education_expenditure_pct_gdp": "SE.XPD.TOTL.GD.ZS",
                      "labor_force_participation_15_64_pct": "SL.TLF.ACTI.ZS",
                      "unemployment_pct": "SL.UEM.TOTL.ZS",
                      "wage_salaried_workers_pct": "SL.EMP.WORK.ZS"}.items():
        latest = wb_edu(code)
        check(f"{col} equals latest value in raw World Bank snapshot {code}",
              close(df[col], df["iso3"].map(lambda i: latest[i][1] if i in latest else np.nan), 1e-5))
        check(f"{col}_year equals latest year in raw snapshot",
              close(df[f"{col}_year"], df["iso3"].map(lambda i: latest[i][0] if i in latest else np.nan)))
    mys = pd.read_csv(ROOT / "raw" / "edu_jobs" / "owid_mean-years-of-schooling.csv")
    ml = mys.dropna(subset=["Code"]).sort_values("Year").groupby("Code").tail(1).set_index("Code")
    check("mean_years_schooling equals latest value in raw OWID snapshot",
          close(df["mean_years_schooling"], df["iso3"].map(lambda i: ml.loc[i, "Average years of schooling"] if i in ml.index else np.nan), 1e-5))
    check("mean_years_schooling_year equals latest year in raw OWID snapshot",
          close(df["mean_years_schooling_year"], df["iso3"].map(lambda i: ml.loc[i, "Year"] if i in ml.index else np.nan)))

    for col in ["tertiary_enrollment_gross_pct", "gov_education_expenditure_pct_gdp", "mean_years_schooling",
                "labor_force_participation_15_64_pct", "unemployment_pct", "employment_rate_pct",
                "wage_salaried_workers_pct"]:
        h, year = df[f"{col}_harmonized"], df[f"{col}_year"]
        check(f"{col}_harmonized: no value observed before 2020", h.isna() | (year >= 2020))
        check(f"vintage_gap_{col} == 2025 - year", year.isna() | (df[f"vintage_gap_{col}"] == 2025 - year))
        check(f"{col}_harmonized equals original wherever present", h.isna() | close(h, df[col]))
        check(f"stale_{col} == (year < 2020)", df[f"stale_{col}"].astype(bool) == (year.notna() & (year < 2020)))

    scores = ROOT / "outputs" / "four_pillar_scores.csv"
    if scores.exists():
        sc = pd.read_csv(scores).set_index("iso3").loc[df["iso3"].tolist()].reset_index()
        pillars = ["pillar1_tech_ai_innovation", "pillar2_clean_energy_institutions",
                   "pillar3_commodities_resource_security", "pillar4_education_jobs"]
        df = sc.assign(iso3=sc["iso3"])
        has_cp = "composite_primary" in sc.columns
        check("composite_primary column present in four_pillar_scores.csv", pd.Series([has_cp] * len(sc)))
        if has_cp:
            primary = 0.35 * sc[pillars[0]] + 0.20 * sc[pillars[1]] + 0.20 * sc[pillars[2]] + 0.25 * sc[pillars[3]]
            check("composite_primary == 0.35*P1 + 0.20*P2 + 0.20*P3 + 0.25*P4",
                  close(sc["composite_primary"], primary, 1e-3))
        check("composite_equal_25 == mean of the four pillar sub-indices",
              close(sc["composite_equal_25"], sc[pillars].mean(axis=1), 1e-3))
        tech = 0.4 * sc[pillars[0]] + 0.2 * sc[pillars[1]] + 0.2 * sc[pillars[2]] + 0.2 * sc[pillars[3]]
        check("composite_tech40 == 0.4*P1 + 0.2*(P2+P3+P4)", close(sc["composite_tech40"], tech, 1e-3))
        for pc in pillars:
            check(f"{pc} within 0-100", (sc[pc] >= -1e-9) & (sc[pc] <= 100 + 1e-9))


def validate_scale(results_all):
    """Checks for the Scale & Physical-AI track (data/abundance_countries_full.csv and its scores)."""
    path = ROOT / "data" / "abundance_countries_full.csv"
    if not path.exists():
        return
    df = pd.read_csv(path)
    base = pd.read_csv(ROOT / "data" / "abundance_countries_4pillar.csv")
    raw = ROOT / "raw" / "scale_physical_ai"

    def check(name, ok):
        ok = pd.Series(ok).reset_index(drop=True)
        bad = df.loc[~ok.to_numpy(), "iso3"].tolist()
        results_all.append(("scale: " + name, bool(ok.all()), len(df) - len(bad), bad))

    check("45 countries, same set as 4-pillar file", pd.Series([len(df) == 45 and set(df.iso3) == set(base.iso3)] * len(df)))
    a = df.sort_values("iso3").reset_index(drop=True)
    b = base.sort_values("iso3").reset_index(drop=True)
    same = pd.Series(True, index=a.index)
    for c in base.columns:
        if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
            same &= close(a[c], b[c], 1e-6)
        else:
            same &= (a[c].astype(str) == b[c].astype(str)) | (a[c].isna() & b[c].isna())
    check("pre-existing 4-pillar columns unchanged", same)

    scale_cols = ["electricity_generation_twh", "manufacturing_value_added_usd", "high_tech_exports_usd",
                  "rd_capital_usd_ppp"]
    for c in scale_cols + ["electricity_generation_added_5y_twh"]:
        check(f"{c} present for all 45 countries", df[c].notna())
        check(f"{c}_year >= 2020", df[f"{c}_year"] >= 2020)
    for c in scale_cols:
        check(f"{c} > 0", df[c] > 0)
    check("electricity_generation_twh_year >= 2023", df["electricity_generation_twh_year"] >= 2023)
    check("generation-added window is exactly 5 years",
          df["electricity_generation_added_5y_twh_year"] - df["electricity_generation_added_5y_base_year"] == 5)

    # agreement with raw snapshots
    gen = pd.read_csv(raw / "owid_electricity-generation.csv")
    piv = gen[gen["Code"].isin(df["iso3"])].pivot(index="Code", columns="Year", values="Total electricity")
    exp_gen = [piv.loc[i, int(y)] for i, y in zip(df["iso3"], df["electricity_generation_twh_year"])]
    check("electricity_generation_twh equals raw OWID/Ember snapshot", close(df["electricity_generation_twh"], pd.Series(exp_gen), 1e-6))
    exp_add = [piv.loc[i, int(y)] - piv.loc[i, int(yb)] for i, y, yb in
               zip(df["iso3"], df["electricity_generation_added_5y_twh_year"], df["electricity_generation_added_5y_base_year"])]
    check("electricity_generation_added_5y_twh equals latest minus 5-years-earlier raw value",
          close(df["electricity_generation_added_5y_twh"], pd.Series(exp_add), 1e-6))

    def wb_latest(code):
        payload = json.loads((raw / f"{code}.json").read_text())
        best = {}
        for row in payload[1]:
            if row["value"] is not None:
                i, y = row["countryiso3code"], int(row["date"])
                if i not in best or y > best[i][0]:
                    best[i] = (y, float(row["value"]))
        return best

    for col, code in [("manufacturing_value_added_usd", "NV.IND.MANF.CD"), ("high_tech_exports_usd", "TX.VAL.TECH.CD")]:
        latest = wb_latest(code)
        check(f"{col} equals latest value in raw World Bank snapshot {code}",
              close(df[col], df["iso3"].map(lambda i: latest[i][1]), 1e-6))
        check(f"{col}_year equals latest year in raw snapshot",
              close(df[f"{col}_year"], df["iso3"].map(lambda i: latest[i][0])))

    defl_payload = json.loads((raw / "USA_NY.GDP.DEFL.ZS.json").read_text())
    defl_raw = {int(r["date"]): float(r["value"]) for r in defl_payload[1] if r["value"] is not None}
    defl_mult = {y: defl_raw[2015] / v for y, v in defl_raw.items()}
    for nom, cst in [("manufacturing_value_added_usd", "manufacturing_value_added_const2015_usd"),
                     ("high_tech_exports_usd", "high_tech_exports_const2015_usd")]:
        exp_cst = [float(v) * defl_mult[int(y)] for v, y in zip(df[nom], df[f"{nom}_year"])]
        check(f"{cst} equals nominal * USA GDP deflator (2015=100)", close(df[cst], pd.Series(exp_cst), 1e-5))
        check(f"{cst} > 0", df[cst] > 0)
    check("energy_5y_window_shifted flags exact 3 shifted countries (ARE, SAU, IDN)",
          df["energy_5y_window_shifted"].astype(bool) == df["iso3"].isin(["ARE", "SAU", "IDN"]))
    rd_std = (df["rd_base_year"] == 2018) & (df["rd_latest_year"] == 2023)
    check("rd_5y_window_nonstandard flags all non-2018-2023 / missing R&D windows",
          df["rd_5y_window_nonstandard"].astype(bool) == ~rd_std.fillna(False))

    payload = json.loads((raw / "NY.GDP.MKTP.PP.CD.json").read_text())
    gdp = {(row["countryiso3code"], int(row["date"])): float(row["value"]) for row in payload[1] if row["value"] is not None}
    exp_rd = [df.loc[k, "rd_expenditure_pct_gdp"] / 100.0 * gdp[(i, int(y))]
              for k, (i, y) in enumerate(zip(df["iso3"], df["rd_capital_usd_ppp_year"]))]
    check("rd_capital_usd_ppp == rd_expenditure_pct_gdp / 100 * GDP PPP (same year)",
          close(df["rd_capital_usd_ppp"], pd.Series(exp_rd), 1e-6))
    check("rd_capital_usd_ppp_year == rd_expenditure_pct_gdp_year", df["rd_capital_usd_ppp_year"] == df["rd_expenditure_pct_gdp_year"])

    scores = ROOT / "outputs" / "scale_physical_ai_scores.csv"
    if scores.exists():
        sc = pd.read_csv(scores).set_index("iso3").loc[df["iso3"].tolist()].reset_index()
        fp_scores = pd.read_csv(ROOT / "outputs" / "four_pillar_scores.csv").set_index("iso3")
        df = sc.assign(iso3=sc["iso3"])
        for c in ["scale_physical_ai_index", "per_capita_readiness", "dual_track_combined_score"]:
            check(f"{c} within 0-100", (sc[c] >= -1e-9) & (sc[c] <= 100 + 1e-9))
            check(f"{c} non-null", sc[c].notna())
        check("per_capita_readiness == primary 35/20/20/25 composite",
              close(sc["per_capita_readiness"], sc["iso3"].map(fp_scores["composite_primary"]), 1e-3))
        check("dual_track_combined_score == 0.5 * per_capita_readiness + 0.5 * scale_physical_ai_index",
              close(sc["dual_track_combined_score"],
                    0.5 * sc["per_capita_readiness"] + 0.5 * sc["scale_physical_ai_index"], 1e-3))
        check("scale_rank consistent with scale_physical_ai_index",
              (sc["scale_physical_ai_index"].rank(ascending=False, method="min").astype(int) == sc["scale_rank"]))
        check("dual_track_rank consistent with dual_track_combined_score",
              (sc["dual_track_combined_score"].rank(ascending=False, method="min").astype(int) == sc["dual_track_rank"]))
        metrics_path = ROOT / "outputs" / "scale_physical_ai_metrics.json"
        if metrics_path.exists():
            m = json.loads(metrics_path.read_text())
            mono = m.get("index_monotonic_in_each_feature", {})
            check("scale index monotonic in each scale feature",
                  pd.Series([bool(mono) and all(mono.values())] * len(sc)))


def validate_timeline(results_all):
    """Comprehensive checks for data/abundance_timeline_4pillar_index.csv (all 945 rows)."""
    path = ROOT / "data" / "abundance_timeline_4pillar_index.csv"
    if not path.exists():
        results_all.append(("timeline: file exists", False, 0, ["missing"]))
        return
    tl = pd.read_csv(path)
    base = pd.read_csv(ROOT / "data" / "abundance_countries_4pillar.csv")
    n = len(tl)

    def check_tl(name, ok):
        ok = pd.Series(ok).reset_index(drop=True)
        bad = tl.loc[~ok.to_numpy(), "iso3"].unique().tolist()
        results_all.append(("timeline: " + name, bool(ok.all()), int(ok.sum()), bad))

    check_tl("exact 945 rows (45 countries x 21 years 2015-2035)", pd.Series([n == 945] * max(n, 1)))
    pairs = set(zip(tl["iso3"], tl["year"].astype(int)))
    expected_pairs = {(iso, y) for iso in base["iso3"] for y in range(2015, 2036)}
    check_tl("zero missing country-year pairs", pd.Series([pairs == expected_pairs] * n))

    pillars = ["pillar1_tech_ai_innovation", "pillar2_clean_energy_institutions",
               "pillar3_commodities_resource_security", "pillar4_education_jobs"]
    check_tl("composite within documented fixed-reference bounds [-65, 110]",
             (tl["composite"] >= -65.0) & (tl["composite"] <= 110.0))
    for col in pillars:
        check_tl(f"{col} within documented fixed-reference bounds [-65, 110] (historical 2015-2025)",
                 (tl[col].isna() & (tl["kind"] == "projected")) | ((tl[col] >= -65.0) & (tl[col] <= 110.0)))
    ref2025 = tl[tl["year"] == 2025]
    for col in pillars:
        ok25 = (ref2025[col] >= -1e-6) & (ref2025[col] <= 100.0 + 1e-6)
        results_all.append((f"timeline: 2025 reference year {col} within [0, 100]",
                            bool(ok25.all()), int(ok25.sum()), ref2025.loc[~ok25, "iso3"].tolist()))

    check_tl("n_carried_forward <= 15", tl["n_carried_forward"].fillna(0) <= 15)
    check_tl("heavy_carry_forward_flag == (n_carried_forward >= 8)",
             tl["heavy_carry_forward_flag"].astype(bool) == (tl["n_carried_forward"].fillna(0) >= 8))

    tl_s = tl.sort_values(["iso3", "year"]).reset_index(drop=True)
    comp_dy = tl_s.groupby("iso3")["composite"].diff()
    check_tl("zero YoY |delta| >= 8 jumps in composite", comp_dy.isna() | (comp_dy.abs() < 8.0))
    jump_expected = pd.Series(False, index=tl_s.index)
    for col in ["composite"] + pillars:
        jump_expected |= (tl_s.groupby("iso3")[col].diff().abs() >= 8.0)
    check_tl("yoy_jump_ge8_flag matches all |delta| >= 8 rows across composite & pillars",
             tl_s["yoy_jump_ge8_flag"].astype(bool) == jump_expected)


def validate_semantic_sanity(results_all):
    """Semantic/sanity checks on abundance_countries_full.csv, external tables, and integer year formatting."""
    full_path = ROOT / "data" / "abundance_countries_full.csv"
    df = pd.read_csv(full_path)

    def check_s(name, ok):
        ok = pd.Series(ok).reset_index(drop=True)
        bad = df.loc[~ok.to_numpy(), "iso3"].tolist()
        results_all.append(("sanity: " + name, bool(ok.all()), len(df) - len(bad), bad))

    # Known negative energy_self_sufficiency_pct (entrepôt/net importers SGP, LUX) bounded > -250%
    neg_ess = df["energy_self_sufficiency_pct"] < 0
    check_s("negative energy_self_sufficiency_pct only in expected entrepot/importers (SGP, LUX) and > -250%",
            (~neg_ess) | (df["iso3"].isin(["SGP", "LUX"]) & (df["energy_self_sufficiency_pct"] > -250.0)))

    # Gross tertiary enrollment >100% plausible (< 200%)
    check_s("tertiary_enrollment_gross_pct within plausible UNESCO gross range (0, 200)",
            (df["tertiary_enrollment_gross_pct"] > 0) & (df["tertiary_enrollment_gross_pct"] < 200.0))

    # Extreme CAGRs finite and bounded (< 150%)
    for c in [col for col in df.columns if "cagr" in col.lower()]:
        check_s(f"{c} finite and bounded in (-100, 150)",
                df[c].isna() | ((df[c] > -100.0) & (df[c] < 150.0)))

    # Country name standardization (Türkiye, no Turkiye drift)
    check_s("standardized country spelling (Türkiye, no Turkiye)",
            ~df["country"].astype(str).str.contains("Turkiye", na=False))

    # IFR external CSV cleanliness
    ifr = pd.read_csv(ROOT / "data" / "external" / "ifr_robot_density_2025.csv")
    results_all.append(("sanity: ifr_robot_density_2025.csv has zero blank notes",
                        bool(ifr["note"].notna().all() and (ifr["note"].astype(str).str.strip() != "").all()),
                        int(ifr["note"].notna().sum()), []))
    joint_isos = set(ifr.loc[ifr["is_joint_reported"].astype(bool), "iso3"].tolist())
    results_all.append(("sanity: ifr_robot_density_2025.csv flags BEL & LUX as joint-reported",
                        joint_isos == {"BEL", "LUX"}, len(joint_isos), sorted(joint_isos ^ {"BEL", "LUX"})))
    results_all.append(("sanity: ifr_robot_density_2025.csv clarifies 2025 data / 2026 edition",
                        bool((ifr["data_year"] == 2025).all() and (ifr["report_edition"] == "IFR World Robotics 2026").all()),
                        len(ifr), []))

    # Clean integer formatting: zero '.0' float strings in year columns across key data CSVs
    for fname in ["abundance_countries_clean.csv", "abundance_countries_4pillar.csv",
                  "abundance_countries_full.csv", "abundance_timeline_4pillar_index.csv"]:
        raw_df = pd.read_csv(ROOT / "data" / fname, dtype=str)
        ycols = [c for c in raw_df.columns if c.lower() == "year" or c.lower().endswith("_year") or c.lower().endswith("_window_years")]
        bad_cols = [c for c in ycols if raw_df[c].dropna().str.endswith(".0").any()]
        results_all.append((f"sanity: {fname} has zero '.0' floats in {len(ycols)} year columns",
                            len(bad_cols) == 0, len(ycols) - len(bad_cols), bad_cols))


def validate_two_scenarios(results_all):
    """Checks for the canonical two-scenario table, once the pipeline has written it."""
    path = ROOT / "outputs" / "two_scenario_rankings.csv"
    scale_path = ROOT / "outputs" / "scale_physical_ai_scores.csv"
    if not scale_path.exists():
        return
    if not path.exists():
        results_all.append(("two-scenario: outputs/two_scenario_rankings.csv exists", False, 0, ["missing"]))
        return
    tw = pd.read_csv(path)
    expected = [
        "iso3", "country", "population", "quadrant",
        "pillar1_tech_ai", "pillar2_energy_inst", "pillar3_commodities", "pillar4_edu_jobs",
        "composite_primary", "supervised_ens_28feat", "scenario1_everyday_readiness", "scenario1_rank",
        "scale_physical_ai_index", "scale_rank", "scenario2_dual_track", "scenario2_rank",
        "major_economy_scenario2_rank",
    ]

    def check(name, ok):
        ok = pd.Series(ok).reset_index(drop=True)
        bad = tw.loc[~ok.to_numpy(), "iso3"].tolist() if len(ok) == len(tw) else []
        results_all.append(("two-scenario: " + name, bool(ok.all()), int(ok.sum()), bad))

    check("45 countries", pd.Series([len(tw) == 45 and tw["iso3"].nunique() == 45] * len(tw)))
    check("exact expected columns", pd.Series([list(tw.columns) == expected] * len(tw)))
    required = [c for c in expected if c != "major_economy_scenario2_rank"]
    check("zero missing values outside major-economy rank", tw[required].notna().all(axis=1))
    for c in ["pillar1_tech_ai", "pillar2_energy_inst", "pillar3_commodities", "pillar4_edu_jobs",
              "composite_primary", "supervised_ens_28feat", "scenario1_everyday_readiness",
              "scale_physical_ai_index", "scenario2_dual_track"]:
        check(f"{c} within 0-100", (tw[c] >= -1e-6) & (tw[c] <= 100 + 1e-6))
    check("scenario1_everyday_readiness == 0.5*composite_primary + 0.5*supervised_ens_28feat",
          close(tw["scenario1_everyday_readiness"], 0.5 * tw["composite_primary"] + 0.5 * tw["supervised_ens_28feat"], 1e-3))
    check("scenario2_dual_track == 0.5*scenario1_everyday_readiness + 0.5*scale_physical_ai_index",
          close(tw["scenario2_dual_track"], 0.5 * tw["scenario1_everyday_readiness"] + 0.5 * tw["scale_physical_ai_index"], 1e-3))
    for rank_col, score_col in [("scenario1_rank", "scenario1_everyday_readiness"),
                                ("scenario2_rank", "scenario2_dual_track"),
                                ("scale_rank", "scale_physical_ai_index")]:
        expected_rank = tw[score_col].rank(ascending=False, method="min").astype(int)
        check(f"{rank_col} matches {score_col}",
              expected_rank == tw[rank_col].astype(int))
    major = tw["population"] >= 15_000_000
    check("major_economy_scenario2_rank present only for population >= 15 million",
          tw["major_economy_scenario2_rank"].notna() == major)
    maj_rank = tw.loc[major, "scenario2_dual_track"].rank(ascending=False, method="min")
    aligned = tw["major_economy_scenario2_rank"].astype("Float64")
    check("major_economy_scenario2_rank consistent within major economies",
          (~major) | (aligned == maj_rank.reindex(tw.index)))



def main() -> int:
    df = pd.read_csv(CLEAN)
    results = []

    def check(name: str, ok: pd.Series) -> None:
        bad = df.loc[~ok, "iso3"].tolist()
        results.append((name, bool(ok.all()), len(df) - len(bad), bad))

    # 1. energy identity (original latest columns)
    check("lowcarbon_kwh_pc_latest == electricity_kwh_pc * low_carbon_share / 100",
          close(df["lowcarbon_kwh_pc_latest"],
                df["electricity_demand_kwh_per_capita"] * df["low_carbon_electricity_share_pct"] / 100.0, 1e-5))
    check("lowcarbon_kwh_pc_base == electricity_kwh_pc_base * low_carbon_share_base / 100",
          close(df["lowcarbon_kwh_pc_base"], df["electricity_kwh_pc_base"] * df["low_carbon_share_base"] / 100.0, 1e-5))
    check("lowcarbon_kwh_pc_latest_common == electricity_kwh_pc_latest * low_carbon_share_latest / 100",
          close(df["lowcarbon_kwh_pc_latest_common"],
                df["electricity_kwh_pc_latest"] * df["low_carbon_share_latest"] / 100.0, 1e-5))

    # 2. CAGR identities
    for prefix, base, latest, years, rate in [
        ("lowcarbon_kwh_pc", "lowcarbon_kwh_pc_base", "lowcarbon_kwh_pc_latest_common", "energy_window_years",
         "lowcarbon_kwh_pc_cagr_pct_per_yr"),
        ("labor_productivity", "labor_productivity_base", "labor_productivity_latest", "labor_productivity_window_years",
         "labor_productivity_cagr_pct_per_yr"),
    ]:
        implied = df[base] * (1 + df[rate] / 100.0) ** df[years]
        check(f"{prefix}: base * (1 + cagr/100)^window_years == latest", close(implied, df[latest], 1e-6))
        check(f"{prefix}: window_years == latest_year - base_year",
              (df[years] == df[latest.replace("_common", "").replace("lowcarbon_kwh_pc_latest", "energy_latest_year")
                                   if prefix == "lowcarbon_kwh_pc" else "labor_productivity_latest_year"]
               - df["energy_base_year" if prefix == "lowcarbon_kwh_pc" else "labor_productivity_base_year"]))

    # 3. share change identities
    check("low_carbon_share_change_pp == latest_share - base_share",
          close(df["low_carbon_share_change_pp"], df["low_carbon_share_latest"] - df["low_carbon_share_base"]))
    check("low_carbon_share_change_pp_per_yr == change_pp / window_years",
          close(df["low_carbon_share_change_pp_per_yr"], df["low_carbon_share_change_pp"] / df["energy_window_years"]))
    check("rd_pct_gdp_change_pp == rd_latest_value - rd_base_value",
          close(df["rd_pct_gdp_change_pp"], df["rd_latest_value"] - df["rd_base_value"]))
    check("rd_pct_gdp_change_pp_per_yr == change_pp / window_years",
          close(df["rd_pct_gdp_change_pp_per_yr"], df["rd_pct_gdp_change_pp"] / df["rd_window_years"]))
    rd_ok = df["rd_window_years"].isna() | (df["rd_window_years"] == df["rd_latest_year"] - df["rd_base_year"])
    check("rd window_years == latest_year - base_year", rd_ok)

    # 4. vintage
    for col in HARMONIZED:
        h = df[f"{col}_harmonized"]
        year = df[f"{col}_year"]
        ok = h.isna() | (year >= 2020)
        check(f"{col}_harmonized: no value observed before 2020", ok)
        gap_ok = year.isna() | (df[f"vintage_gap_{col}"] == 2025 - year)
        check(f"vintage_gap_{col} == 2025 - year", gap_ok)
        same = h.isna() | close(h, df[col])
        check(f"{col}_harmonized equals original wherever present", same)

    # 5. derived windows
    check("energy_base_year == 2020", df["energy_base_year"] == 2020)
    check("labor_productivity window == 2020-2025",
          (df["labor_productivity_base_year"] == 2020) & (df["labor_productivity_latest_year"] == 2025))

    validate_commodities(results)
    validate_edu_jobs(results)
    validate_scale(results)
    validate_timeline(results)
    validate_semantic_sanity(results)
    validate_two_scenarios(results)

    failed = 0
    for name, ok, n_ok, bad in results:
        status = "PASS" if ok else "FAIL"
        failed += (not ok)
        print(f"[{status}] {name} ({n_ok}/{len(df)})" + (f" failing: {bad}" if bad else ""))
    print(f"{len(results) - failed}/{len(results)} checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
