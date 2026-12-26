#!/usr/bin/env python3
"""Build data/abundance_countries.csv from real public sources.

Sources (all downloaded or snapshotted during the project run, 26 Dec 2026 IST):
  * World Bank World Development Indicators API (api.worldbank.org/v2)
  * World Bank Worldwide Governance Indicators API (source=3)
  * Our World in Data grapher CSVs (Ember / Energy Institute electricity data)
  * Global AI Index 2026 (https://globalaiindex.org/rankings/), table snapshot in
    data/external/global_ai_index_2026.csv (the site returns HTTP 403 to curl, so the
    table was captured via a browser-grade fetch and stored verbatim)
  * IFR World Robotics 2026 press chart "Robot density in the manufacturing industry 2025"
    (https://ifr.org/downloads/press_docs/Teaser_Robot_Density.jpg), values transcribed in
    data/external/ifr_robot_density_2025.csv

No value is imputed here. Missing values stay empty and are imputed inside the
scikit-learn pipelines in src/train_models.py.
"""
from __future__ import annotations

import csv
import json
import math
import sys
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "raw"
DATA = ROOT / "data"
EXT = DATA / "external"

# Sample: major advanced and emerging economies with broad coverage.
# Taiwan is a notable AI/semiconductor contender but is not covered by the World Bank
# WDI/WGI APIs (R&D, governance, productivity, GDP), so it is excluded rather than
# filled with non-comparable figures. See data/sources.md.
COUNTRIES = {
    "USA": "United States", "CHN": "China", "SGP": "Singapore", "KOR": "South Korea",
    "JPN": "Japan", "DEU": "Germany", "FRA": "France", "GBR": "United Kingdom",
    "SWE": "Sweden", "CHE": "Switzerland", "DNK": "Denmark", "FIN": "Finland",
    "NOR": "Norway", "NLD": "Netherlands", "CAN": "Canada", "AUS": "Australia",
    "ISR": "Israel", "ARE": "United Arab Emirates", "SAU": "Saudi Arabia", "IND": "India",
    "ESP": "Spain", "ITA": "Italy", "IRL": "Ireland", "AUT": "Austria", "BEL": "Belgium",
    "BRA": "Brazil", "MYS": "Malaysia", "CZE": "Czechia", "POL": "Poland",
    "SVN": "Slovenia", "SVK": "Slovakia", "HUN": "Hungary", "EST": "Estonia",
    "LUX": "Luxembourg", "PRT": "Portugal", "NZL": "New Zealand", "MEX": "Mexico",
    "THA": "Thailand", "TUR": "Turkiye", "IDN": "Indonesia", "ZAF": "South Africa",
    "CHL": "Chile", "QAT": "Qatar", "VNM": "Vietnam", "GRC": "Greece",
}

GAI_NAMES = {"KOR": "Republic of Korea", "TUR": "Turkiye", "VNM": "Viet Nam", "CZE": "Czechia"}

WB_INDICATORS = {
    "rd_expenditure_pct_gdp": ("GB.XPD.RSDV.GD.ZS", None),
    "researchers_per_million": ("SP.POP.SCIE.RD.P6", None),
    "high_tech_exports_pct_manufactured": ("TX.VAL.TECH.MF.ZS", None),
    "scientific_articles": ("IP.JRN.ARTC.SC", None),
    "population": ("SP.POP.TOTL", None),
    "gdp_per_capita_ppp": ("NY.GDP.PCAP.PP.KD", None),
    "labor_productivity_gdp_per_worker": ("SL.GDP.PCAP.EM.KD", None),
    "internet_users_pct": ("IT.NET.USER.ZS", None),
    "fixed_broadband_per_100": ("IT.NET.BBND.P2", None),
    "gov_effectiveness_wgi": ("GOV_WGI_GE.EST", 3),
    "regulatory_quality_wgi": ("GOV_WGI_RQ.EST", 3),
}

OWID_SERIES = {
    "low_carbon_electricity_share_pct": ("share-electricity-low-carbon", "Low-carbon"),
    "electricity_demand_kwh_per_capita": ("per-capita-electricity-demand", "Total electricity"),
}


def download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "abundance-ml/1.0 (research)"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        dest.write_bytes(resp.read())


def fetch_all(refresh: bool = True) -> None:
    (RAW / "wb").mkdir(parents=True, exist_ok=True)
    (RAW / "owid").mkdir(parents=True, exist_ok=True)
    for _, (code, source) in WB_INDICATORS.items():
        dest = RAW / "wb" / f"{code}.json"
        src = f"&source={source}" if source else ""
        url = f"https://api.worldbank.org/v2/country/all/indicator/{code}?format=json&per_page=20000&date=2010:2026{src}"
        if refresh or not dest.exists():
            try:
                download(url, dest)
            except Exception as exc:  # fall back to cached snapshot
                if not dest.exists():
                    raise
                print(f"WARN: download failed for {code} ({exc}); using cached snapshot", file=sys.stderr)
    for _, (slug, _) in OWID_SERIES.items():
        dest = RAW / "owid" / f"{slug}.csv"
        url = f"https://ourworldindata.org/grapher/{slug}.csv?v=1&csvType=full&useColumnShortNames=false"
        if refresh or not dest.exists():
            try:
                download(url, dest)
            except Exception as exc:
                if not dest.exists():
                    raise
                print(f"WARN: download failed for {slug} ({exc}); using cached snapshot", file=sys.stderr)


def wb_series(code: str) -> dict[str, dict[int, float]]:
    payload = json.loads((RAW / "wb" / f"{code}.json").read_text())
    out: dict[str, dict[int, float]] = {}
    for row in payload[1] or []:
        iso = row.get("countryiso3code") or ""
        if row["value"] is None or iso not in COUNTRIES:
            continue
        out.setdefault(iso, {})[int(row["date"])] = float(row["value"])
    return out


def owid_series(slug: str, col: str) -> dict[str, dict[int, float]]:
    out: dict[str, dict[int, float]] = {}
    with open(RAW / "owid" / f"{slug}.csv", newline="") as fh:
        for row in csv.DictReader(fh):
            iso = row["Code"]
            if iso in COUNTRIES and row[col] not in ("", None):
                out.setdefault(iso, {})[int(row["Year"])] = float(row[col])
    return out


def latest(series: dict[int, float] | None) -> tuple[float | None, int | None]:
    if not series:
        return None, None
    y = max(series)
    return series[y], y


def main() -> None:
    refresh = "--cached" not in sys.argv
    fetch_all(refresh=refresh)

    wb = {name: wb_series(code) for name, (code, _) in WB_INDICATORS.items()}
    ow = {name: owid_series(slug, col) for name, (slug, col) in OWID_SERIES.items()}

    gai = pd.read_csv(EXT / "global_ai_index_2026.csv")
    gai_map = dict(zip(gai["government"], gai["overall"]))
    ifr = pd.read_csv(EXT / "ifr_robot_density_2025.csv")
    ifr_map = dict(zip(ifr["iso3"], ifr["robot_density_2025"]))

    records = []
    for iso, name in COUNTRIES.items():
        rec: dict = {"iso3": iso, "country": name}

        gname = GAI_NAMES.get(iso, name)
        rec["global_ai_index_2026"] = gai_map.get(gname)
        rec["global_ai_index_2026_year"] = 2026 if gname in gai_map else None

        for feat in ["rd_expenditure_pct_gdp", "researchers_per_million",
                     "high_tech_exports_pct_manufactured", "gdp_per_capita_ppp",
                     "labor_productivity_gdp_per_worker", "internet_users_pct",
                     "fixed_broadband_per_100", "gov_effectiveness_wgi",
                     "regulatory_quality_wgi"]:
            v, y = latest(wb[feat].get(iso))
            rec[feat] = v
            rec[f"{feat}_year"] = y

        # Scientific journal articles per million people, same year for numerator and population.
        arts = wb["scientific_articles"].get(iso, {})
        pops = wb["population"].get(iso, {})
        common = sorted(set(arts) & set(pops))
        if common:
            y = common[-1]
            rec["scientific_articles_per_million"] = arts[y] / pops[y] * 1e6
            rec["scientific_articles_per_million_year"] = y
        else:
            rec["scientific_articles_per_million"] = None
            rec["scientific_articles_per_million_year"] = None

        rec["robot_density_per_10k"] = ifr_map.get(iso)
        rec["robot_density_per_10k_year"] = 2025 if iso in ifr_map else None

        for feat in OWID_SERIES:
            v, y = latest(ow[feat].get(iso))
            rec[feat] = v
            rec[f"{feat}_year"] = y

        # Momentum: low-carbon electricity per capita = demand per capita x low-carbon share.
        lc = ow["low_carbon_electricity_share_pct"].get(iso, {})
        el = ow["electricity_demand_kwh_per_capita"].get(iso, {})
        y1_candidates = sorted(set(lc) & set(el))
        if y1_candidates:
            y1 = y1_candidates[-1]
            y0 = y1 - 5
            rec["lowcarbon_kwh_pc_latest"] = el[y1] * lc[y1] / 100.0
            rec["lowcarbon_kwh_pc_latest_year"] = y1
            if y0 in lc and y0 in el:
                v0 = el[y0] * lc[y0] / 100.0
                v1 = rec["lowcarbon_kwh_pc_latest"]
                rec["lowcarbon_kwh_pc_5y_cagr_pct"] = ((v1 / v0) ** (1 / 5) - 1) * 100 if v0 > 0 else None
                rec["lowcarbon_kwh_pc_base_year"] = y0
            else:
                rec["lowcarbon_kwh_pc_5y_cagr_pct"] = None
                rec["lowcarbon_kwh_pc_base_year"] = None
            rec["low_carbon_share_5y_change_pp"] = (lc[y1] - lc[y0]) if y0 in lc else None

        prod = wb["labor_productivity_gdp_per_worker"].get(iso, {})
        if prod:
            y1 = max(prod)
            y0 = y1 - 5
            if y0 in prod and prod[y0] > 0:
                rec["labor_productivity_5y_cagr_pct"] = ((prod[y1] / prod[y0]) ** (1 / 5) - 1) * 100
                rec["labor_productivity_5y_window"] = f"{y0}-{y1}"
            else:
                rec["labor_productivity_5y_cagr_pct"] = None
                rec["labor_productivity_5y_window"] = None

        rd = wb["rd_expenditure_pct_gdp"].get(iso, {})
        if rd:
            y1 = max(rd)
            prior = [y for y in rd if y <= y1 - 5]
            if prior:
                y0 = max(prior)
                rec["rd_pct_gdp_change"] = rd[y1] - rd[y0]
                rec["rd_change_window"] = f"{y0}-{y1}"
        records.append(rec)

    df = pd.DataFrame.from_records(records)
    DATA.mkdir(exist_ok=True)
    out = DATA / "abundance_countries.csv"
    df.to_csv(out, index=False, float_format="%.6g")

    feature_cols = [
        "global_ai_index_2026", "rd_expenditure_pct_gdp", "researchers_per_million",
        "high_tech_exports_pct_manufactured", "scientific_articles_per_million",
        "robot_density_per_10k", "low_carbon_electricity_share_pct",
        "electricity_demand_kwh_per_capita", "gdp_per_capita_ppp",
        "internet_users_pct", "fixed_broadband_per_100", "gov_effectiveness_wgi",
        "regulatory_quality_wgi", "labor_productivity_gdp_per_worker",
    ]
    miss = df[feature_cols].isna().sum()
    print(f"Wrote {out} with {df.shape[0]} countries and {df.shape[1]} columns")
    print("Missing values per feature:")
    for c in feature_cols:
        print(f"  {c}: {int(miss[c])} ({miss[c] / len(df):.1%})")
    for c in feature_cols:
        yc = f"{c}_year"
        if yc in df:
            yrs = df[yc].dropna().astype(int)
            if len(yrs):
                print(f"  {c}: years {yrs.min()}-{yrs.max()}")


if __name__ == "__main__":
    main()
