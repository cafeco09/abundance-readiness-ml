#!/usr/bin/env python3
"""Build the audited, harmonized dataset data/abundance_countries_clean.csv.

Inputs (no downloads): data/abundance_countries.csv (original compiled dataset),
raw/wb/*.json and raw/owid/*.csv snapshots saved during the original build.

Audit fixes applied:
  a) Missingness: no newer verified values exist for NZL Global AI Index 2026 (NZL is not in the
     published 190-government table) or for researchers per million in ISR (never reported),
     AUS (latest 2010), GBR (latest 2017), BRA (latest 2014) in World Bank WDI, OWID or UNESCO UIS.
     Nothing is filled. robot_density_per_10k is kept but excluded from the primary feature set.
  b) Vintage: observations older than 2020 are flagged stale and set to missing in the harmonized
     modeling columns (<col>_harmonized). vintage_gap_<col> = 2025 - <col>_year.
  c) Derived changes: recomputed on common windows with explicit base/latest year and value,
     window length, and annualized rates.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = ROOT / "raw"
ANALYSIS_YEAR = 2025
MIN_YEAR = 2020

VINTAGE_COLS = [
    "global_ai_index_2026", "rd_expenditure_pct_gdp", "researchers_per_million",
    "high_tech_exports_pct_manufactured", "scientific_articles_per_million", "robot_density_per_10k",
    "low_carbon_electricity_share_pct", "electricity_demand_kwh_per_capita", "gdp_per_capita_ppp",
    "internet_users_pct", "fixed_broadband_per_100", "gov_effectiveness_wgi", "regulatory_quality_wgi",
    "labor_productivity_gdp_per_worker",
]


def wb(code: str) -> dict[str, dict[int, float]]:
    payload = json.loads((RAW / "wb" / f"{code}.json").read_text())
    out: dict[str, dict[int, float]] = {}
    for row in payload[1]:
        if row["value"] is not None:
            out.setdefault(row["countryiso3code"], {})[int(row["date"])] = float(row["value"])
    return out


def owid(slug: str, col: str) -> dict[str, dict[int, float]]:
    df = pd.read_csv(RAW / "owid" / f"{slug}.csv")
    out: dict[str, dict[int, float]] = {}
    for r in df.itertuples(index=False):
        code = getattr(r, "Code")
        val = getattr(r, "_" + str(list(df.columns).index(col))) if col not in df.columns else r[list(df.columns).index(col)]
        if isinstance(code, str) and pd.notna(val):
            out.setdefault(code, {})[int(r.Year)] = float(val)
    return out


def cagr(base: float, latest: float, years: int) -> float:
    return ((latest / base) ** (1.0 / years) - 1.0) * 100.0


def main() -> None:
    df = pd.read_csv(DATA / "abundance_countries.csv")
    log = []

    # ---- b) vintage gaps, stale flags, harmonized modeling columns
    for col in VINTAGE_COLS:
        year = df[f"{col}_year"]
        df[f"vintage_gap_{col}"] = ANALYSIS_YEAR - year
        stale = year.notna() & (year < MIN_YEAR)
        df[f"stale_{col}"] = stale
        df[f"{col}_harmonized"] = df[col].where(~stale)
        for iso, y, v in df.loc[stale, ["iso3", f"{col}_year", col]].itertuples(index=False):
            log.append({"iso3": iso, "column": col, "issue": "stale (<2020)", "original_year": int(y),
                        "original_value": v, "action": "flagged stale; set missing in harmonized modeling column"})
    gap_cols = [f"vintage_gap_{c}" for c in VINTAGE_COLS]
    df["max_vintage_gap"] = df[gap_cols].max(axis=1)
    core = [c for c in VINTAGE_COLS if c not in ("robot_density_per_10k", "labor_productivity_gdp_per_worker")]
    df["max_vintage_gap_core_features"] = df[[f"vintage_gap_{c}" for c in core]].max(axis=1)

    # ---- c) derived changes on common windows
    lc = owid("share-electricity-low-carbon", "Low-carbon")
    el = owid("per-capita-electricity-demand", "Total electricity")
    prod = wb("SL.GDP.PCAP.EM.KD")
    rd = wb("GB.XPD.RSDV.GD.ZS")

    rows = []
    for iso in df["iso3"]:
        rec: dict = {"iso3": iso}
        # energy: base 2020, latest = latest available (2024 or 2025)
        lcs, els = lc.get(iso, {}), el.get(iso, {})
        common = sorted(set(lcs) & set(els))
        latest = common[-1]
        base = 2020
        rec["energy_base_year"] = base
        rec["energy_latest_year"] = latest
        rec["energy_window_years"] = latest - base
        rec["low_carbon_share_base"] = lcs[base]
        rec["low_carbon_share_latest"] = lcs[latest]
        rec["electricity_kwh_pc_base"] = els[base]
        rec["electricity_kwh_pc_latest"] = els[latest]
        v0 = els[base] * lcs[base] / 100.0
        v1 = els[latest] * lcs[latest] / 100.0
        rec["lowcarbon_kwh_pc_base"] = v0
        rec["lowcarbon_kwh_pc_latest_common"] = v1
        rec["lowcarbon_kwh_pc_cagr_pct_per_yr"] = cagr(v0, v1, latest - base) if v0 > 0 else np.nan
        rec["low_carbon_share_change_pp"] = lcs[latest] - lcs[base]
        rec["low_carbon_share_change_pp_per_yr"] = (lcs[latest] - lcs[base]) / (latest - base)

        # labor productivity: 2020 -> 2025
        ps = prod.get(iso, {})
        if 2020 in ps and 2025 in ps:
            rec.update({"labor_productivity_base_year": 2020, "labor_productivity_latest_year": 2025,
                        "labor_productivity_window_years": 5, "labor_productivity_base": ps[2020],
                        "labor_productivity_latest": ps[2025],
                        "labor_productivity_cagr_pct_per_yr": cagr(ps[2020], ps[2025], 5)})

        # R&D % GDP: target window 2018 -> 2023; otherwise nearest observed years
        # (base in 2016-2019 closest to 2018, latest in 2021-2024 closest to 2023; ties -> later year)
        rs = rd.get(iso, {})
        b = 2018 if 2018 in rs else None
        if b is None:
            cands = [y for y in rs if 2016 <= y <= 2019]
            b = min(cands, key=lambda y: (abs(y - 2018), -y)) if cands else None
        l = 2023 if 2023 in rs else None
        if l is None:
            cands = [y for y in rs if 2021 <= y <= 2024]
            l = min(cands, key=lambda y: (abs(y - 2023), -y)) if cands else None
        if b is not None and l is not None and l > b:
            rec.update({"rd_base_year": b, "rd_latest_year": l, "rd_window_years": l - b,
                        "rd_base_value": rs[b], "rd_latest_value": rs[l],
                        "rd_pct_gdp_change_pp": rs[l] - rs[b],
                        "rd_pct_gdp_change_pp_per_yr": (rs[l] - rs[b]) / (l - b),
                        "rd_window_is_2018_2023": (b == 2018 and l == 2023)})
        else:
            rec.update({"rd_base_year": np.nan, "rd_latest_year": np.nan, "rd_window_years": np.nan,
                        "rd_base_value": np.nan, "rd_latest_value": np.nan, "rd_pct_gdp_change_pp": np.nan,
                        "rd_pct_gdp_change_pp_per_yr": np.nan, "rd_window_is_2018_2023": False})
        rows.append(rec)

    derived = pd.DataFrame(rows)
    # drop old, heterogeneously windowed derived columns from the clean file (kept in original CSV)
    old = ["lowcarbon_kwh_pc_5y_cagr_pct", "lowcarbon_kwh_pc_base_year", "low_carbon_share_5y_change_pp",
           "labor_productivity_5y_cagr_pct", "labor_productivity_5y_window", "rd_pct_gdp_change", "rd_change_window"]
    clean = df.drop(columns=[c for c in old if c in df.columns]).merge(derived, on="iso3", how="left")
    clean.to_csv(DATA / "abundance_countries_clean.csv", index=False, float_format="%.8g")
    pd.DataFrame(log).to_csv(DATA / "audit_stale_values.csv", index=False)
    print(f"Wrote {DATA / 'abundance_countries_clean.csv'} {clean.shape}")
    print(pd.DataFrame(log).to_string(index=False))
    print(clean[["iso3", "energy_base_year", "energy_latest_year", "energy_window_years",
                 "rd_base_year", "rd_latest_year", "rd_window_years", "rd_window_is_2018_2023"]].to_string(index=False))


if __name__ == "__main__":
    main()
