#!/usr/bin/env python3
"""Add the Education & Jobs (Human Capital & Labor Market) pillar.

Reads data/abundance_countries_with_commodities.csv and raw/edu_jobs/ snapshots
(World Bank API and Our World in Data, downloaded in this step) and writes
data/abundance_countries_4pillar.csv.

Selected indicators (highest coverage, all latest observations >= 2020):
  tertiary_enrollment_gross_pct        World Bank SE.TER.ENRR
  gov_education_expenditure_pct_gdp    World Bank SE.XPD.TOTL.GD.ZS
  mean_years_schooling                 Our World in Data / UNDP, mean-years-of-schooling (2020)
  labor_force_participation_15_64_pct  World Bank SL.TLF.ACTI.ZS (ILO modelled)
  unemployment_pct                     World Bank SL.UEM.TOTL.ZS (ILO modelled)
  employment_rate_pct                  = 100 - unemployment_pct (inverted so higher = healthier)
  wage_salaried_workers_pct            World Bank SL.EMP.WORK.ZS (ILO modelled)
Checked but not used: youth unemployment SL.UEM.1524.ZS (2025, complete, but correlates 0.95 with total
unemployment), secondary enrolment SE.SEC.ENRR (China latest 2012, stale), adult literacy SE.ADT.LITR.ZS
(missing for 24/45, mostly high-income countries), SL.TLF.CACT.ZS (15+, overlaps the 15-64 rate).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw" / "edu_jobs"
DATA = ROOT / "data"

WB_MAP = {
    "tertiary_enrollment_gross_pct": "SE.TER.ENRR",
    "gov_education_expenditure_pct_gdp": "SE.XPD.TOTL.GD.ZS",
    "labor_force_participation_15_64_pct": "SL.TLF.ACTI.ZS",
    "unemployment_pct": "SL.UEM.TOTL.ZS",
    "wage_salaried_workers_pct": "SL.EMP.WORK.ZS",
}
EDU_JOBS_COLS = ["tertiary_enrollment_gross_pct", "gov_education_expenditure_pct_gdp", "mean_years_schooling",
                 "labor_force_participation_15_64_pct", "unemployment_pct", "employment_rate_pct",
                 "wage_salaried_workers_pct"]


def cast_year_cols(df: pd.DataFrame) -> pd.DataFrame:
    for c in df.columns:
        cl = c.lower()
        if cl == "year" or cl.endswith("_year") or cl.endswith("_window_years") or cl.startswith("vintage_gap_"):
            if pd.api.types.is_numeric_dtype(df[c]):
                df[c] = df[c].round().astype("Int64")
    if "country" in df.columns:
        df["country"] = df["country"].replace({"Turkiye": "Türkiye", "Turkey": "Türkiye"})
    return df


def wb(code: str) -> dict[str, dict[int, float]]:
    payload = json.loads((RAW / f"{code}.json").read_text())
    out: dict[str, dict[int, float]] = {}
    for row in payload[1]:
        if row["value"] is not None:
            out.setdefault(row["countryiso3code"], {})[int(row["date"])] = float(row["value"])
    return out


def main() -> None:
    df = pd.read_csv(DATA / "abundance_countries_with_commodities.csv")
    new: dict[str, list] = {}
    for col, code in WB_MAP.items():
        s = wb(code)
        new[col] = [s[i][max(s[i])] if s.get(i) else np.nan for i in df["iso3"]]
        new[f"{col}_year"] = [max(s[i]) if s.get(i) else np.nan for i in df["iso3"]]
    mys = pd.read_csv(RAW / "owid_mean-years-of-schooling.csv")
    mys = mys.dropna(subset=["Code", "Average years of schooling"]).sort_values("Year").groupby("Code").tail(1).set_index("Code")
    new["mean_years_schooling"] = [mys.loc[i, "Average years of schooling"] if i in mys.index else np.nan for i in df["iso3"]]
    new["mean_years_schooling_year"] = [int(mys.loc[i, "Year"]) if i in mys.index else np.nan for i in df["iso3"]]
    new["employment_rate_pct"] = [np.nan if pd.isna(v) else 100.0 - v for v in new["unemployment_pct"]]
    new["employment_rate_pct_year"] = list(new["unemployment_pct_year"])
    for col in EDU_JOBS_COLS:
        year = pd.Series(new[f"{col}_year"], dtype=float)
        new[f"vintage_gap_{col}"] = (2025 - year).tolist()
        stale = year.notna() & (year < 2020)
        new[f"stale_{col}"] = stale.tolist()
        new[f"{col}_harmonized"] = pd.Series(new[col], dtype=float).where(~stale).tolist()
    df = pd.concat([df, pd.DataFrame(new, index=df.index)], axis=1)
    df = cast_year_cols(df)
    df.to_csv(DATA / "abundance_countries_4pillar.csv", index=False, float_format="%.8g")
    print("wrote", df.shape)
    for col in EDU_JOBS_COLS:
        y = df[f"{col}_year"].dropna().astype(int)
        print(col, "missing", int(df[col].isna().sum()), "years", y.value_counts().sort_index().to_dict(),
              "stale", int(df[f"stale_{col}"].sum()))


if __name__ == "__main__":
    main()
