#!/usr/bin/env python3
"""Build the Scale & Physical-AI indicators and merge them into data/abundance_countries_full.csv.

Inputs (committed raw snapshots in raw/scale_physical_ai/, so the build is offline and deterministic):
  owid_electricity-generation.csv  Our World in Data / Ember, total electricity generation (TWh)
  NV.IND.MANF.CD.json              World Bank, manufacturing value added (current US$)
  TX.VAL.TECH.CD.json              World Bank, high-technology exports (current US$)
  USA_NY.GDP.DEFL.ZS.json          World Bank, US GDP deflator (normalized to 2015 = 100) to convert
                                   nominal current US$ series to constant 2015 US$ across all 45 countries
  NY.GDP.MKTP.PP.CD.json           World Bank, GDP, PPP (current international $)
  data/abundance_countries_4pillar.csv  audited 4-pillar dataset (R&D % GDP, Global AI Index 2026, robot density)

New columns (each with <col>_year):
  electricity_generation_twh                 latest generation, 2025 where available, otherwise 2024 (>= 2023 everywhere)
  electricity_generation_added_5y_twh        generation(latest) - generation(latest - 5); window ends in 2024 or 2025
  energy_5y_window_shifted                   True when electricity 5y window is 2019-2024 instead of 2020-2025 (ARE, SAU, IDN)
  rd_5y_window_nonstandard                   True when R&D 5y change window is missing or not 2018-2023
  manufacturing_value_added_usd              latest NV.IND.MANF.CD (nominal current US$)
  manufacturing_value_added_const2015_usd    manufacturing_value_added_usd deflated to constant 2015 US$ via US GDP deflator
  high_tech_exports_usd                      latest TX.VAL.TECH.CD (nominal current US$)
  high_tech_exports_const2015_usd            high_tech_exports_usd deflated to constant 2015 US$ via US GDP deflator
  rd_capital_usd_ppp                         rd_expenditure_pct_gdp / 100 * GDP PPP in the same year as the R&D observation
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw" / "scale_physical_ai"
BASE = ROOT / "data" / "abundance_countries_4pillar.csv"
OUT = ROOT / "data" / "abundance_countries_full.csv"


def cast_year_cols(df: pd.DataFrame) -> pd.DataFrame:
    for c in df.columns:
        cl = c.lower()
        if cl == "year" or cl.endswith("_year") or cl.endswith("_window_years") or cl.startswith("vintage_gap_"):
            if pd.api.types.is_numeric_dtype(df[c]):
                df[c] = df[c].round().astype("Int64")
    if "country" in df.columns:
        df["country"] = df["country"].replace({"Turkiye": "Türkiye", "Turkey": "Türkiye"})
    return df


def wb_series(code: str) -> pd.DataFrame:
    payload = json.loads((RAW / f"{code}.json").read_text())
    rows = pd.DataFrame(payload[1])
    rows = rows[rows["value"].notna()].copy()
    rows["date"] = rows["date"].astype(int)
    rows["value"] = rows["value"].astype(float)
    return rows


def wb_latest(code: str) -> pd.DataFrame:
    rows = wb_series(code)
    last = rows.sort_values("date").groupby("countryiso3code").tail(1).set_index("countryiso3code")
    return last[["value", "date"]]


def us_deflator_2015() -> dict[int, float]:
    """Return multiplier deflator[2015] / deflator[year] to convert nominal US$ to constant 2015 US$."""
    payload = json.loads((RAW / "USA_NY.GDP.DEFL.ZS.json").read_text())
    raw = {int(r["date"]): float(r["value"]) for r in payload[1] if r["value"] is not None}
    base = raw[2015]
    return {y: base / v for y, v in raw.items()}


def main() -> None:
    df = pd.read_csv(BASE)
    iso = df["iso3"].tolist()
    defl = us_deflator_2015()

    # Electricity generation (TWh)
    gen = pd.read_csv(RAW / "owid_electricity-generation.csv")
    gen = gen[gen["Code"].isin(iso)]
    piv = gen.pivot(index="Code", columns="Year", values="Total electricity")
    latest_year, latest_val, added = {}, {}, {}
    for i in iso:
        y = 2025 if pd.notna(piv.loc[i, 2025]) else 2024
        if pd.isna(piv.loc[i, y]) or pd.isna(piv.loc[i, y - 5]):
            raise SystemExit(f"missing electricity generation for {i}")
        if y < 2023:
            raise SystemExit(f"electricity generation for {i} older than 2023")
        latest_year[i] = y
        latest_val[i] = float(piv.loc[i, y])
        added[i] = float(piv.loc[i, y] - piv.loc[i, y - 5])

    new = pd.DataFrame({"iso3": iso})
    new["electricity_generation_twh"] = new["iso3"].map(latest_val)
    new["electricity_generation_twh_year"] = new["iso3"].map(latest_year)
    new["electricity_generation_added_5y_twh"] = new["iso3"].map(added)
    new["electricity_generation_added_5y_twh_year"] = new["iso3"].map(latest_year)
    new["electricity_generation_added_5y_base_year"] = new["iso3"].map(lambda i: latest_year[i] - 5)
    new["energy_5y_window_shifted"] = new["electricity_generation_added_5y_base_year"] != 2020

    # Flag non-standard R&D 5-year change windows (standard = 2018-2023)
    rd_std = (df["rd_base_year"] == 2018) & (df["rd_latest_year"] == 2023)
    new["rd_5y_window_nonstandard"] = ~rd_std.fillna(False)

    # World Bank absolute scale indicators (nominal + constant 2015 US$)
    for col, const_col, code in [
        ("manufacturing_value_added_usd", "manufacturing_value_added_const2015_usd", "NV.IND.MANF.CD"),
        ("high_tech_exports_usd", "high_tech_exports_const2015_usd", "TX.VAL.TECH.CD"),
    ]:
        last = wb_latest(code)
        new[col] = new["iso3"].map(last["value"])
        new[f"{col}_year"] = new["iso3"].map(last["date"])
        new[const_col] = [float(v) * defl[int(y)] for v, y in zip(new[col], new[f"{col}_year"])]
        new[f"{const_col}_year"] = new[f"{col}_year"]

    # Total R&D capital = R&D % GDP x GDP PPP (same year as the R&D observation)
    gdp = wb_series("NY.GDP.MKTP.PP.CD").set_index(["countryiso3code", "date"])["value"]
    vals, years = [], []
    for i, pct, y in zip(df["iso3"], df["rd_expenditure_pct_gdp"], df["rd_expenditure_pct_gdp_year"]):
        y = int(y)
        if (i, y) not in gdp.index:
            raise SystemExit(f"missing GDP PPP for {i} {y}")
        vals.append(float(pct) / 100.0 * float(gdp.loc[(i, y)]))
        years.append(y)
    new["rd_capital_usd_ppp"] = vals
    new["rd_capital_usd_ppp_year"] = years

    df = df.merge(new, on="iso3", how="left", validate="one_to_one")
    df = cast_year_cols(df)
    df.to_csv(OUT, index=False)
    scale_cols = ["electricity_generation_twh", "electricity_generation_added_5y_twh",
                  "manufacturing_value_added_const2015_usd", "high_tech_exports_const2015_usd",
                  "rd_capital_usd_ppp", "global_ai_index_2026"]
    print(f"wrote {OUT.relative_to(ROOT)}: {len(df)} countries, {df.shape[1]} columns")
    print(f"  energy_5y_window_shifted: {int(df['energy_5y_window_shifted'].sum())}/45 ({df.loc[df['energy_5y_window_shifted'], 'iso3'].tolist()})")
    print(f"  rd_5y_window_nonstandard: {int(df['rd_5y_window_nonstandard'].sum())}/45 ({df.loc[df['rd_5y_window_nonstandard'], 'iso3'].tolist()})")
    for c in scale_cols:
        print(f"  {c}: missing {int(df[c].isna().sum())}/{len(df)}")


if __name__ == "__main__":
    main()
