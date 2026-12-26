#!/usr/bin/env python3
"""Add the Commodities & Resource Security pillar.

Reads data/abundance_countries_clean.csv and the raw snapshots in raw/commodities/
(downloaded from the World Bank API and Our World in Data) and writes
data/abundance_countries_with_commodities.csv.

New indicators (latest observation per country):
  net_energy_imports_pct_energy_use            World Bank EG.IMP.CONS.ZS (negative = net exporter)
  energy_self_sufficiency_pct                  = 100 - net_energy_imports_pct_energy_use
  mineral_rents_pct_gdp                        World Bank NY.GDP.MINR.RT.ZS
  ores_metals_exports_pct_merchandise          World Bank TX.VAL.MMTL.ZS.UN
  renewable_internal_freshwater_m3_per_capita  World Bank ER.H2O.INTR.PC
  arable_land_ha_per_person                    World Bank AG.LND.ARBL.HA.PC
  cereal_production_tonnes                     Our World in Data / FAO, cereal-production
  cereal_production_kg_per_capita              = cereal_production_tonnes / population(same year) * 1000
Singapore (SGP) is a city-state with effectively zero commercial cereal farming and no FAO cereal
production row; its cereal production is explicitly set to 0.0 (year 2024) with
sgp_cereal_zero_filled = True instead of being KNN-imputed.
Vintage rule as in the audit: observations before 2020 are flagged stale and set missing in *_harmonized.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw" / "commodities"
DATA = ROOT / "data"
ANALYSIS_YEAR = 2025

WB_MAP = {
    "net_energy_imports_pct_energy_use": "EG.IMP.CONS.ZS",
    "mineral_rents_pct_gdp": "NY.GDP.MINR.RT.ZS",
    "ores_metals_exports_pct_merchandise": "TX.VAL.MMTL.ZS.UN",
    "renewable_internal_freshwater_m3_per_capita": "ER.H2O.INTR.PC",
    "arable_land_ha_per_person": "AG.LND.ARBL.HA.PC",
}
COMMODITY_COLS = list(WB_MAP) + ["energy_self_sufficiency_pct", "cereal_production_kg_per_capita"]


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


def cereal() -> dict[str, dict[int, float]]:
    df = pd.read_csv(RAW / "owid_cereal-production.csv")
    out: dict[str, dict[int, float]] = {}
    for r in df.itertuples(index=False):
        if isinstance(r.Code, str) and pd.notna(r._3):
            out.setdefault(r.Code, {})[int(r.Year)] = float(r._3)
    return out


def main() -> None:
    df = pd.read_csv(DATA / "abundance_countries_clean.csv")
    series = {col: wb(code) for col, code in WB_MAP.items()}
    cer, pop = cereal(), wb("SP.POP.TOTL")
    for col, s in series.items():
        vals, years = [], []
        for iso in df["iso3"]:
            obs = s.get(iso, {})
            y = max(obs) if obs else None
            vals.append(obs[y] if y else np.nan)
            years.append(y if y else np.nan)
        df[col] = vals
        df[f"{col}_year"] = years
    df["energy_self_sufficiency_pct"] = 100.0 - df["net_energy_imports_pct_energy_use"]
    df["energy_self_sufficiency_pct_year"] = df["net_energy_imports_pct_energy_use_year"]

    ct, cy, cpc, sgp_zero = [], [], [], []
    latest_cereal_year = max(max(v) for v in cer.values() if v)
    for iso in df["iso3"]:
        obs = cer.get(iso, {})
        if obs:
            y = max(obs)
            ct.append(obs[y]); cy.append(y)
            cpc.append(obs[y] / pop[iso][y] * 1000.0)
            sgp_zero.append(False)
        elif iso == "SGP":
            ct.append(0.0); cy.append(latest_cereal_year); cpc.append(0.0)
            sgp_zero.append(True)
        else:
            ct.append(np.nan); cy.append(np.nan); cpc.append(np.nan)
            sgp_zero.append(False)
    df["cereal_production_tonnes"] = ct
    df["cereal_production_kg_per_capita"] = cpc
    df["cereal_production_kg_per_capita_year"] = cy
    df["sgp_cereal_zero_filled"] = sgp_zero

    for col in COMMODITY_COLS:
        year = df[f"{col}_year"]
        df[f"vintage_gap_{col}"] = ANALYSIS_YEAR - year
        stale = year.notna() & (year < 2020)
        df[f"stale_{col}"] = stale
        df[f"{col}_harmonized"] = df[col].where(~stale)
    df = cast_year_cols(df)
    df.to_csv(DATA / "abundance_countries_with_commodities.csv", index=False, float_format="%.8g")
    print("wrote", df.shape)
    for col in COMMODITY_COLS:
        print(col, "missing", int(df[col].isna().sum()), "years", sorted(df[f"{col}_year"].dropna().astype(int).unique()),
              "stale", int(df[f"stale_{col}"].sum()))


if __name__ == "__main__":
    main()
