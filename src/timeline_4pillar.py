#!/usr/bin/env python3
"""Two-panel timeline of the 4-pillar sign-aligned composite, 2015-2025 historical + 2026-2035 projected.

Left: Overall Top 10 (4-pillar, equal weights). Right: Major economies >= 15M Top 10 (4-pillar).

Assumptions:
  * Features: the 22 yearly features among the 23 pillar features. The Global AI Index 2026 is a single
    cross-section and is left out, so pillar 1 on the timeline uses 6 features.
  * Year t uses the value observed in t, else the latest earlier observation within 3 years; otherwise
    missing and KNN-imputed by the fixed reference imputer. Exception: mean years of schooling (UNDP via
    OWID) is published only every 5 years (2015, 2020), so its latest earlier value is carried forward
    without the 3-year limit.
  * Reference: pillar preprocessing (selective log1p, KNN, z-scaling) fitted once on the latest
    cross-section of the 22 timeline features (45 countries); each pillar z-mean rescaled 0-100 with the
    reference min/max; composite = 25% per pillar. Applied unchanged to every year.
  * Projection: OLS linear trend of each country's 2015-2025 composite, extended to 2026-2035. No
    uncertainty interval; ignores shocks, saturation and policy.
"""
from __future__ import annotations

import json
import sys
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import four_pillar_model as fp  # noqa: E402

RAW = ROOT / "raw"
OUT = ROOT / "outputs"
HIST = list(range(2015, 2026))
PROJ = list(range(2026, 2036))
MAX_CARRY = 3
UNLIMITED_CARRY = {"mean_years_schooling"}


def wb(path):
    p = json.loads(Path(path).read_text())
    out = {}
    for x in p[1]:
        if x["value"] is not None:
            out.setdefault(x["countryiso3code"], {})[int(x["date"])] = float(x["value"])
    return out


def owid(path, col):
    df = pd.read_csv(path)
    out = {}
    for _, r in df.iterrows():
        if isinstance(r["Code"], str) and pd.notna(r[col]):
            out.setdefault(r["Code"], {})[int(r["Year"])] = float(r[col])
    return out


def value_at(series, year, unlimited=False):
    lags = range(0, year - 1900) if unlimited else range(0, MAX_CARRY + 1)
    for lag in lags:
        if year - lag in series:
            return series[year - lag], year - lag
    return np.nan, None


def main():
    df = fp.load()
    log_feats, _ = fp.log_choice(df, fp.ALL_FEATURES)
    scores = pd.read_csv(OUT / "four_pillar_scores.csv")
    top = scores.sort_values("rank_equal_25").head(10)
    major = scores.dropna(subset=["major_rank_equal_25"]).sort_values("major_rank_equal_25").head(10)

    W, C, E = RAW / "wb", RAW / "commodities", RAW / "edu_jobs"
    pops = wb(C / "SP.POP.TOTL.json")
    arts = wb(W / "IP.JRN.ARTC.SC.json")
    art_pm = {i: {y: v / pops[i][y] * 1e6 for y, v in s.items() if y in pops.get(i, {})} for i, s in arts.items()}
    imp = wb(C / "EG.IMP.CONS.ZS.json")
    cer = owid(C / "owid_cereal-production.csv", "Cereals - Production (tonnes)")
    une = wb(E / "SL.UEM.TOTL.ZS.json")
    series = {
        "rd_expenditure_pct_gdp": wb(W / "GB.XPD.RSDV.GD.ZS.json"),
        "researchers_per_million": wb(W / "SP.POP.SCIE.RD.P6.json"),
        "high_tech_exports_pct_manufactured": wb(W / "TX.VAL.TECH.MF.ZS.json"),
        "scientific_articles_per_million": art_pm,
        "internet_users_pct": wb(W / "IT.NET.USER.ZS.json"),
        "fixed_broadband_per_100": wb(W / "IT.NET.BBND.P2.json"),
        "low_carbon_electricity_share_pct": owid(RAW / "owid" / "share-electricity-low-carbon.csv", "Low-carbon"),
        "electricity_demand_kwh_per_capita": owid(RAW / "owid" / "per-capita-electricity-demand.csv", "Total electricity"),
        "gov_effectiveness_wgi": wb(W / "GOV_WGI_GE.EST.json"),
        "regulatory_quality_wgi": wb(W / "GOV_WGI_RQ.EST.json"),
        "energy_self_sufficiency_pct": {i: {y: 100.0 - v for y, v in s.items()} for i, s in imp.items()},
        "renewable_internal_freshwater_m3_per_capita": wb(C / "ER.H2O.INTR.PC.json"),
        "arable_land_ha_per_person": wb(C / "AG.LND.ARBL.HA.PC.json"),
        "cereal_production_kg_per_capita": {i: {y: v / pops[i][y] * 1000.0 for y, v in s.items() if y in pops.get(i, {})}
                                            for i, s in cer.items()},
        "mineral_rents_pct_gdp": wb(C / "NY.GDP.MINR.RT.ZS.json"),
        "ores_metals_exports_pct_merchandise": wb(C / "TX.VAL.MMTL.ZS.UN.json"),
        "tertiary_enrollment_gross_pct": wb(E / "SE.TER.ENRR.json"),
        "gov_education_expenditure_pct_gdp": wb(E / "SE.XPD.TOTL.GD.ZS.json"),
        "mean_years_schooling": owid(E / "owid_mean-years-of-schooling.csv", "Average years of schooling"),
        "labor_force_participation_15_64_pct": wb(E / "SL.TLF.ACTI.ZS.json"),
        "employment_rate_pct": {i: {y: 100.0 - v for y, v in s.items()} for i, s in une.items()},
        "wage_salaried_workers_pct": wb(E / "SL.EMP.WORK.ZS.json"),
    }
    features = [f for f in fp.ALL_FEATURES if f != "global_ai_index_2026"]
    assert set(features) == set(series), set(features) ^ set(series)

    saved = fp.PILLARS
    fp.PILLARS = {p: [f for f in v if f != "global_ai_index_2026"] for p, v in saved.items()}
    try:
        ref = df[["iso3"] + features].copy()
        scorer = fp.PillarScorer(log_feats).fit(ref)
        zref = scorer.zmeans(ref)
        bounds = {p: (zref[p].min(), zref[p].max()) for p in fp.PILLARS}

        rows = []
        for iso in df["iso3"]:
            for t in HIST:
                rec = {"iso3": iso, "year": t}
                carried = missing = 0
                for f in features:
                    v, sy = value_at(series[f].get(iso, {}), t, f in UNLIMITED_CARRY)
                    rec[f] = v
                    if sy is None:
                        missing += 1
                    elif sy != t:
                        carried += 1
                rec["n_carried_forward"] = carried
                rec["n_missing_imputed"] = missing
                rows.append(rec)
        panel = pd.DataFrame(rows)
        z = scorer.zmeans(panel)
        for p in fp.PILLARS:
            lo, hi = bounds[p]
            panel[p] = (z[p] - lo) / (hi - lo) * 100.0
        panel["composite"] = sum(panel[p] * 0.25 for p in fp.PILLARS)
    finally:
        fp.PILLARS = saved
    panel = panel.merge(df[["iso3", "country"]], on="iso3")

    proj_rows, slopes = [], {}
    for iso, g in panel.groupby("iso3"):
        g = g.sort_values("year")
        b, _ = np.polyfit(g["year"], g["composite"], 1)
        slopes[iso] = float(b)
        last = float(g.loc[g.year == 2025, "composite"].iloc[0])
        for t in [2025] + PROJ:
            proj_rows.append({"iso3": iso, "year": t, "composite": last + b * (t - 2025), "kind": "projected"})
    proj = pd.DataFrame(proj_rows).merge(df[["iso3", "country"]], on="iso3")
    hist = panel[["iso3", "country", "year", "composite"] + list(saved) + ["n_carried_forward", "n_missing_imputed"]].copy()
    hist["kind"] = "historical"
    out = pd.concat([hist, proj[proj.year > 2025]], ignore_index=True)
    out["trend_slope_per_year_2015_2025"] = out["iso3"].map(slopes)
    out.round(4).to_csv(OUT / "abundance_timeline_4pillar_index.csv", index=False)

    idx_2025 = panel[panel.year == 2025].set_index("iso3")["composite"]
    fig, axes = plt.subplots(1, 2, figsize=(20, 9.2), sharex=True)
    cmap = plt.get_cmap("tab10")
    summaries = []
    panels = [("Overall Top 10 (4-pillar composite)", top, "rank_equal_25"),
              ("Major economies ≥ 15M Top 10 (4-pillar composite)", major, "major_rank_equal_25")]
    for ax, (title, group, rcol) in zip(axes, panels):
        iso_list = group["iso3"].tolist()
        frontier = float(idx_2025[iso_list].min())
        f_iso = idx_2025[iso_list].idxmin()
        for i, (iso, name, rank) in enumerate(zip(group["iso3"], group["country"], group[rcol])):
            h = panel[panel.iso3 == iso].sort_values("year")
            p = proj[proj.iso3 == iso].sort_values("year")
            c = cmap(i)
            ax.plot(h["year"], h["composite"], color=c, lw=2.2, marker="o", ms=3.5, label=f"{int(rank)}. {name}")
            ax.plot(p["year"], p["composite"], color=c, lw=2.0, ls="--")
            summaries.append({"panel": title, "iso3": iso, "country": name, "rank": int(rank),
                              "index_2015": round(float(h.loc[h.year == 2015, "composite"].iloc[0]), 2),
                              "index_2025": round(float(idx_2025[iso]), 2),
                              "trend_per_year": round(slopes[iso], 3),
                              "projected_2035": round(float(p.loc[p.year == 2035, "composite"].iloc[0]), 2)})
        ax.axhline(frontier, color="#444444", lw=1.3, ls=":")
        ax.axvline(2025.5, color="#888888", lw=1.0)
        ax.set_xlim(2014.7, 2035.3)
        ax.set_xticks(list(range(2015, 2036)))
        ax.tick_params(axis="x", labelrotation=90, labelsize=8)
        y0, y1 = ax.get_ylim()
        ax.set_ylim(y0 - 0.08 * (y1 - y0), y1 + 0.06 * (y1 - y0))
        y0, y1 = ax.get_ylim()
        ax.text(2025.7, y1 - 0.04 * (y1 - y0), "Projected →", fontsize=10, color="#555555")
        ax.text(2024.9, y1 - 0.04 * (y1 - y0), "← Historical", fontsize=10, color="#555555", ha="right")
        fname = df.set_index("iso3").loc[f_iso, "country"]
        ax.text(2035.1, y0 + 0.01 * (y1 - y0),
                f"Frontier threshold = {frontier:.1f} (lowest 2025 value in this panel: {fname}), dotted line",
                fontsize=8.5, color="#333333", ha="right", va="bottom")
        ax.set_xlabel("Year", fontsize=11)
        ax.set_title(title + "\nSolid = historical 2015–2025; dashed = linear-trend projection 2026–2035", fontsize=12)
        ax.legend(title="Rank", loc="upper left", bbox_to_anchor=(1.005, 1.0), fontsize=9)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("4-Pillar Composite Abundance Score (timeline proxy, 25% per pillar)", fontsize=10)
    note = ("Assumptions: composite = equal-weight average of four sign-aligned pillar sub-indices (Tech/AI/Innovation; Clean Energy & Institutions; "
            "Commodities & Resource Security; Education & Jobs), each an equal-weighted mean of positively oriented standardized features, rescaled 0–100 on the latest cross-section. "
            "Timeline uses 22 yearly features (Global AI Index 2026 excluded: single cross-section). Missing yearly values carried forward up to 3 years, otherwise KNN-imputed; "
            "mean years of schooling is published every 5 years (2015, 2020), so its last value is carried forward. "
            "Projection = OLS linear trend of each country's 2015–2025 composite continued to 2035; no uncertainty interval, no saturation or policy effects.")
    fig.text(0.01, 0.005, "\n".join(textwrap.wrap(note, 225)), fontsize=8, color="#333333")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(OUT / "abundance_timeline_4pillar.png", dpi=170)
    plt.close(fig)
    s = pd.DataFrame(summaries)
    s.to_csv(OUT / "abundance_timeline_4pillar_summary.csv", index=False)
    shown = set(top.iso3) | set(major.iso3)
    sub = panel[panel.iso3.isin(shown)]
    meta = {"timeline_features": features, "log1p_features": [f for f in features if f in log_feats],
            "carry_forward_share_shown": round(float(sub.n_carried_forward.sum() / (len(shown) * len(HIST) * len(features))), 4),
            "imputed_share_shown": round(float(sub.n_missing_imputed.sum() / (len(shown) * len(HIST) * len(features))), 4)}
    (OUT / "abundance_timeline_4pillar_meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=1))
    print(s.to_string(index=False))
    cmp = scores[["iso3", "country", "composite_equal_25"]].copy()
    cmp["timeline_2025"] = cmp.iso3.map(idx_2025).round(2)
    print(cmp.sort_values("composite_equal_25", ascending=False).head(12).to_string(index=False))


if __name__ == "__main__":
    main()
