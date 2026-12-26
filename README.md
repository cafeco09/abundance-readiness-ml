# Abundance Readiness ML

## How Countries Are Reaching the Age of Abundance (Plain-English Guide)

![Who Will Reach the Age of Abundance First?](outputs/quadrant_executive_friendly.png)

**What does "Age of Abundance" mean?** It is a future in which artificial intelligence, robots, and plentiful
clean energy make everyday goods, energy, and services dramatically cheaper and easier for people to get.
Nobody can measure that future directly, so this project looks at the foundations countries are building today.

**Getting there takes two different things:**

1. **Ability to Build at Massive Scale.** Can a country build huge amounts of electricity, factories,
   research labs, and AI infrastructure? This is about the *total* size of what a nation builds.
2. **Everyday Readiness per Person.** Do ordinary citizens have clean power, digital connectivity,
   good education, decent jobs, and reliable resources, so they can actually benefit?

The chart above places 45 economies on these two measures. The dashed lines mark the middle of the group,
which splits the chart into four paths.

### The four paths

**Front-Runners: strong on both.**
United States, South Korea, Singapore, Japan, France, Germany, Canada, United Kingdom, Australia,
Netherlands, Switzerland, and Sweden. They combine large national scale with high everyday readiness.
The **United States leads Scenario 2 overall**: it is #1 on the dual-track score because it pairs massive
AI, power, and research scale (#2 in the world on scale) with solid everyday readiness (#11 in Scenario 1).

**Ready per Person: excellent foundations, smaller national scale.**
Denmark, Norway, Finland, Ireland, Austria, United Arab Emirates, Belgium, New Zealand, Slovenia,
Estonia, and Luxembourg. These countries have smaller populations, so they do not build on the factory
scale of continents. But they lead in clean energy, education, institutions, and everyday readiness,
which means their citizens can adopt and benefit quickly as global AI and clean technology scale up.
**Denmark ranks #1 in Scenario 1, Everyday Readiness per Person.**
(Switzerland is often grouped with these countries, but on the scale measure it sits right at the median
cutoff, so on this chart it falls among the Front-Runners.)

**Mega Builders: huge scale, still catching up per person.**
China, Spain, Israel, Poland, Italy, Malaysia, Brazil, Türkiye, India, Mexico, and Vietnam.
They are building power stations, grids, factories, and engineering talent at remarkable speed.
**China is #1 in physical scale** and **#1 in electricity added over the last five years**. India is #3 on scale
and #2 in electricity added, and Brazil is #9 on scale. Their main challenge is raising everyday readiness
per person across very large populations: China is #36 in Scenario 1, Brazil #39, and India #45.

**Still Building: working on both fronts.**
Saudi Arabia, Czechia, Hungary, Portugal, Greece, Slovakia, Thailand, Chile, Qatar, South Africa, and
Indonesia. These economies are expanding power and industry while strengthening education, jobs, and
digital foundations.

*A note on the "average" lines:* they mark the median, the middle country of the 45, not a pass mark.
Countries close to a line could move between paths with small changes.

### Datasets & Data Sources

You can browse or download the datasets directly in this repository:

- **[Full 45-Country Dataset (`data/abundance_countries_full.csv`)](data/abundance_countries_full.csv)** — Complete dataset combining all 4 per-capita readiness pillars and the 5 Scale & Physical-AI indicators (with constant-2015 US$ deflation and window flags).
- **[4-Pillar Per-Capita Dataset (`data/abundance_countries_4pillar.csv`)](data/abundance_countries_4pillar.csv)** — Cleaned per-capita indicators (Tech & AI, Clean Energy & Institutions, Commodities & Resource Security, Education & Jobs).
- **[2015–2025 Historical Timeline (`data/abundance_timeline_4pillar_index.csv`)](data/abundance_timeline_4pillar_index.csv)** — Annual pillar and composite index series used for the timeline charts and 2026–2035 projections.
- **[External AI & Robotics Tables](data/external/)** — [Global AI Index 2026 (`global_ai_index_2026.csv`)](data/external/global_ai_index_2026.csv) and [IFR Robot Density 2025 (`ifr_robot_density_2025.csv`)](data/external/ifr_robot_density_2025.csv).
- **[Data Dictionary (`data/data_dictionary.md`)](data/data_dictionary.md)** & **[Full Source Log (`data/sources.md`)](data/sources.md)** — Exact column definitions, vintage years, transforms, caveats, and missingness notes.
- **[Offline Raw Snapshots (`raw/`)](raw/)** — Original World Bank API JSONs (including US GDP deflator `NY.GDP.DEFL.ZS`) and Our World in Data CSV snapshots for reproducible offline runs.

**Primary public data sources:**

- **[World Bank Open Data — World Development Indicators (WDI)](https://data.worldbank.org/)** — R&D spending (`GB.XPD.RSDV.GD.ZS`), researchers (`SP.POP.SCIE.RD.P6`), scientific articles (`IP.JRN.ARTC.SC`), high-tech exports (`TX.VAL.TECH.MF.ZS`, `TX.VAL.TECH.CD`), manufacturing value added (`NV.IND.MANF.CD`), US GDP deflator (`NY.GDP.DEFL.ZS`), GDP PPP (`NY.GDP.MKTP.PP.CD`, `NY.GDP.PCAP.PP.KD`), labor productivity (`SL.GDP.PCAP.EM.KD`), internet & broadband (`IT.NET.USER.ZS`, `IT.NET.BBND.P2`), education (`SE.TER.ENRR`, `SE.XPD.TOTL.GD.ZS`), and resources (`AG.LND.ARBL.HA.PC`, `ER.H2O.INTR.PC`, `EG.IMP.CONS.ZS`, `NY.GDP.MINR.RT.ZS`, `TX.VAL.MMTL.ZS.UN`).
- **[World Bank Worldwide Governance Indicators (WGI)](https://www.worldbank.org/en/publication/worldwide-governance-indicators)** — Government Effectiveness (`GOV_WGI_GE.EST`) and Regulatory Quality (`GOV_WGI_RQ.EST`).
- **[Our World in Data (OWID) / Ember](https://ourworldindata.org/energy)** — [Total electricity generation](https://ourworldindata.org/grapher/electricity-generation.csv), [low-carbon electricity share](https://ourworldindata.org/grapher/share-electricity-low-carbon.csv), [electricity demand per capita](https://ourworldindata.org/grapher/per-capita-electricity-demand.csv), [mean years of schooling](https://ourworldindata.org/grapher/mean-years-of-schooling), and [cereal production](https://ourworldindata.org/grapher/cereal-production).
- **[International Labour Organization (ILOSTAT via World Bank)](https://ilostat.ilo.org/)** — Labor force participation (`SL.TLF.ACTI.ZS`), unemployment (`SL.UEM.TOTL.ZS`), and wage & salaried employment (`SL.EMP.WORK.ZS`).
- **[Global AI Index 2026](https://globalaiindex.org/rankings/)** — National AI capacity rankings (August 2026 edition).
- **[International Federation of Robotics (IFR) — World Robotics 2026](https://ifr.org/ifr-press-releases/news/robot-density-highest-in-south-korea-singapore-and-germany)** — Industrial robot density per 10,000 manufacturing workers (2025 data; used in sensitivity analysis).

The technical details, data caveats, and the two scenario rankings follow below.

---

This repository scores **45 economies** with **two unified scenarios**. Both use all 28 indicators:
the 23 per-capita pillar indicators and the 5 Scale & Physical-AI indicators. The canonical results table is
[outputs/two_scenario_rankings.csv](outputs/two_scenario_rankings.csv).

1. **Scenario 1 — Everyday Readiness per Person (Citizen-First).** 50% of the primary 4-pillar composite
   (35% Tech & AI, 20% Clean Energy & Institutions, 20% Commodities & Resource Security, 25% Education & Jobs)
   plus 50% of the 28-feature supervised ensemble, which predicts log GDP per worker from all 23 per-capita
   indicators and all 5 scale indicators. It answers: *where will ordinary citizens feel the Age of Abundance first?*
2. **Scenario 2 — Dual-Track Scale & Readiness (Builders + Readiness Combined).** 50% Scenario 1 plus 50% of the
   Scale & Physical-AI Index (electricity generation, electricity added over 5 years, manufacturing value added
   in constant 2015 US$, high-tech exports in constant 2015 US$, total R&D capital in PPP, and the Global AI Index 2026).
   It answers: *who has both the national scale to build abundance and the per-person readiness to deliver it?*

The executive chart plots Ability to Build at Massive Scale on the horizontal axis and Scenario 1 on the vertical axis.
There is no observed label for "reaching abundance", so every score is a proxy and should be read as such.

## Data Caveats & Limitations

- **Taiwan is excluded (major hardware/AI limitation)**: World Bank WDI and WGI APIs do not publish Taiwan series for R&D, researchers, governance, GDP per capita, or labour productivity. Because Taiwan is central to leading-edge semiconductor manufacturing and AI hardware (and ranks #20 in the Global AI Index 2026 with 303 robots per 10,000 workers in IFR 2025 data), its omission is an important limitation of the 45-economy sample.
- **Weak-proxy caveats**:
  - `mineral_rents_pct_gdp` (20/45 zeros) measures domestic extraction income (% GDP), not critical-mineral refining or supply-chain access.
  - `high_tech_exports_pct_manufactured` is inflated by entrepôt/re-export trade hubs (Singapore, Ireland).
  - `tertiary_enrollment_gross_pct` is a UNESCO gross ratio that legitimately exceeds `100%` (e.g., Greece 165.4%, Türkiye 112.7%).
- **Shifted multi-year windows**: 3 countries (`ARE`, `SAU`, `IDN`) use `2019–2024` electricity windows instead of `2020–2025` (`energy_5y_window_shifted = True`), and 13 countries have non-standard or missing R&D 5-year windows (`rd_5y_window_nonstandard = True`: 11 shifted + `SAU`/`IDN` missing).
- **Timeline fixed-reference scale & carry-forwards**: `data/abundance_timeline_4pillar_index.csv` (945 rows, 2015–2035) evaluates historical years on the fixed 2025 reference scale so genuine progress is not erased by per-year rescaling; historical pillar values can therefore fall outside `[0, 100]` (e.g., India −58.70 in 2015 Pillar 1, Norway 106.54 in 2020 Pillar 4). Rows with `n_carried_forward >= 8` (49 rows, including USA 2025 with 11) are flagged via `heavy_carry_forward_flag`, and all 32 pillar-level YoY jumps `|Δ| >= 8` (0 in composite) are flagged via `yoy_jump_ge8_flag`.

## The four pillars

Each pillar is the equal-weighted mean of its positively oriented, standardized features. Skewness transforms
are applied before KNN imputation (k = 5): `sqrt(x)` on `cereal_production_kg_per_capita` (with city-state
Singapore explicitly set to `0.0` rather than imputed; skew drops from `+1.52` to `+0.37`), smooth signed-log
`asinh(x/50)` on `energy_self_sufficiency_pct` (handling negative entrepôt and extreme exporter values; skew
drops from `+3.13` to `-0.10`), and `log1p(x)` on other non-negative features with `skew > 0.75`. Because all
features are sign-aligned, a higher value on any feature never lowers its pillar. Each pillar is rescaled to
0–100, and the primary composite combines them with these weights:

| Pillar | Primary weight |
|---|---:|
| 1. Technology, AI & Innovation | 35% |
| 2. Clean Energy & Institutions | 20% |
| 3. Commodities & Resource Security | 20% |
| 4. Education & Jobs | 25% |

The primary composite is stored as `composite_primary` (rank `rank_primary`). The earlier equal weighting
(25% per pillar, `composite_equal_25`) is kept as a sensitivity check. Spearman correlation between the
35/20/20/25 and equal 25/25/25/25 composites: **0.992**.

| Pillar | Features |
|---|---|
| 1. Technology, AI & Innovation | Global AI Index 2026, R&D expenditure (% GDP), researchers per million, scientific articles per million, high-tech exports (% manufactured), internet users (%), fixed broadband per 100 |
| 2. Clean Energy & Institutions | low-carbon electricity share, electricity demand per capita, government effectiveness (WGI), regulatory quality (WGI) |
| 3. Commodities & Resource Security | energy self-sufficiency, renewable internal freshwater per capita, arable land per person, cereal production per capita, mineral rents (% GDP), ores & metals exports (% merchandise) |
| 4. Education & Jobs | tertiary enrolment, government education expenditure (% GDP), mean years of schooling, labour force participation (15–64), employment rate, wage & salaried workers share |

A population-residualized version (each pillar regressed on log10 population) is also reported, alongside
sensitivity weightings: equal 25% per pillar, and 40% on Pillar 1 with 20% on each of the others.

## Supervised ML ensemble (28 features)

Target: log GDP per person employed. The ensemble uses all 28 indicators: the 23 pillar features plus
electricity generation, electricity added over 5 years, manufacturing value added (constant 2015 US$),
high-tech exports (constant 2015 US$), and total R&D capital. ElasticNet, Ridge, XGBoost and LightGBM are
evaluated with leave-one-out cross-validation. Their out-of-fold predictions are combined with weights
proportional to each model's LOOCV R², then rescaled to 0–100 as supervised_ens_28feat.

| Feature set | LOOCV R² | RMSE | MAE |
|---|---:|---:|---:|
| 23 pillar features | 0.7935 | 0.2429 | 0.1882 |
| **28 features (used in Scenario 1)** | **0.7934** | **0.2430** | **0.1858** |

Adding the five scale features does not raise R² on this sample (0.7934 versus 0.7935), but it slightly
lowers MAE (0.1858 versus 0.1882). Scenario 1 uses the 28-feature ensemble so that every dataset enters
the citizen-first score.

## Scenario 1: Top 15 Everyday Readiness per Person

| Rank | Country | Scenario 1 | 4-Pillar Composite (35/20/20/25) | 28-feature ensemble |
|---:|---|---:|---:|---:|
| 1 | Denmark | 83.94 | 81.57 | 86.31 |
| 2 | Singapore | 82.76 | 65.52 | 100.00 |
| 3 | Norway | 81.31 | 86.35 | 76.27 |
| 4 | Switzerland | 78.43 | 77.71 | 79.15 |
| 5 | Australia | 76.77 | 87.02 | 66.51 |
| 6 | Finland | 75.29 | 79.60 | 70.98 |
| 7 | Sweden | 74.47 | 83.13 | 65.81 |
| 8 | Canada | 74.24 | 80.06 | 68.42 |
| 9 | South Korea | 72.54 | 74.23 | 70.85 |
| 10 | Ireland | 70.76 | 65.23 | 76.30 |
| 11 | United States | 70.74 | 77.84 | 63.64 |
| 12 | United Kingdom | 70.33 | 70.30 | 70.36 |
| 13 | Netherlands | 69.64 | 69.73 | 69.56 |
| 14 | Belgium | 68.43 | 64.68 | 72.19 |
| 15 | Germany | 67.88 | 70.39 | 65.36 |

## Scenario 2: Top 15 Dual-Track Scale & Readiness

| Rank | Country | Scenario 2 | Scenario 1 | Scale & Physical-AI | Scale rank | Major-economy rank |
|---:|---|---:|---:|---:|---:|---:|
| 1 | United States | 82.27 | 70.74 | 93.80 | 2 | 1 |
| 2 | China | 72.63 | 45.25 | 100.00 | 1 | 2 |
| 3 | South Korea | 70.57 | 72.54 | 68.60 | 4 | 3 |
| 4 | Singapore | 65.96 | 82.76 | 49.15 | 13 |  |
| 5 | Japan | 65.87 | 63.97 | 67.77 | 5 | 4 |
| 6 | France | 62.36 | 61.12 | 63.60 | 6 | 5 |
| 7 | Germany | 62.25 | 67.88 | 56.63 | 7 | 6 |
| 8 | Canada | 61.81 | 74.24 | 49.38 | 12 | 7 |
| 9 | United Kingdom | 61.28 | 70.33 | 52.23 | 8 | 8 |
| 10 | Australia | 61.04 | 76.77 | 45.31 | 15 | 9 |
| 11 | Netherlands | 60.19 | 69.64 | 50.73 | 10 | 10 |
| 12 | Switzerland | 59.89 | 78.43 | 41.35 | 23 |  |
| 13 | Denmark | 59.87 | 83.94 | 35.80 | 30 |  |
| 14 | Sweden | 58.85 | 74.47 | 43.24 | 19 |  |
| 15 | Norway | 57.30 | 81.31 | 33.30 | 32 |  |

Major economies are those with population of at least 15 million.

![Scenario 1 vs Scenario 2 Top 15](outputs/two_scenarios_top15_clean.png)

Charts: outputs/quadrant_executive_friendly.png and outputs/two_scenarios_top15_clean.png.
The 2015–2035 timelines, the 4-pillar breakdown, and the factor heatmap remain available as supporting views
of the same underlying indicators.

## Repository layout

```
data/
  abundance_countries_full.csv             audited 4-pillar + Scale & Physical-AI dataset (45 countries, 191 cols)
  abundance_countries_4pillar.csv          audited 4-pillar dataset (45 countries)
  abundance_countries_with_commodities.csv dataset before the education & jobs pillar was added
  abundance_countries_clean.csv            audited, vintage-harmonized core dataset
  abundance_countries.csv                  original core dataset
  abundance_timeline_4pillar_index.csv     2015–2035 4-pillar timeline (945 rows, fixed 2025 reference scale, flags)
  audit_stale_values.csv                   log of stale (pre-2020) values set missing
  external/                                verified Global AI Index 2026 and IFR robot density inputs
  data_dictionary.md, sources.md           column definitions, transforms, caveats, and sources
raw/
  commodities/, edu_jobs/, scale_physical_ai/  World Bank (incl. USA GDP deflator) and OWID snapshots
outputs/
  before_commodities/all_countries_scored.csv   earlier PCA ranking (comparison column)
  commodities_model_a_comparison.csv, commodities_model_b.csv   earlier commodities-stage results (comparison)
  quadrant_executive_friendly.png               executive quadrant chart embedded in README.md
  (everything else in outputs/ is generated by the pipeline)
src/
  fetch_data.py, clean_data.py             core World Bank / OWID ingestion and vintage harmonization
  build_commodities.py, build_edu_jobs.py  Pillar 3 (Commodities) and Pillar 4 (Education & Jobs) builders
  build_scale_physical_ai.py               Scale & Physical-AI builder (constant-2015 US$ deflation + window flags)
  timeline_4pillar.py                      2015–2035 fixed-reference timeline generator
  validate_data.py                         240 automated data, timeline, and semantic/sanity checks
  four_pillar_model.py                     4-pillar scores (primary 35/20/20/25 + equal sensitivity), bootstrap, residualized
  four_pillar_model_b.py                   supervised models on the 23 pillar features (LOOCV)
  ensemble_blend.py                        R²-weighted supervised ensemble and 50/50 blended consensus
  scale_physical_ai_model.py               Scale & Physical-AI index, Dual-Track Combined score, and ML comparison
  render_*.py                              clean timeline, blend, driver, scale, and executive quadrant charts
  train_models.py                          shared preprocessing (log1p, sqrt, asinh50) and modelling helpers
.github/workflows/abundance-pipeline.yml   CI pipeline
```

The pipeline runs fully offline from the committed files; no downloads are needed.

## Run locally

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt

.venv/bin/python src/validate_data.py            # pre-model data, timeline & sanity checks
.venv/bin/python src/four_pillar_model.py        # outputs/four_pillar_scores.csv, four_pillar_metrics.json
.venv/bin/python src/four_pillar_model_b.py      # outputs/four_pillar_model_b.csv
.venv/bin/python src/ensemble_blend.py           # outputs/ensemble_blend_rankings.csv
.venv/bin/python src/render_clean_timelines.py   # outputs/timeline_*_clean.png
.venv/bin/python src/render_clean_blend.py       # outputs/blended_consensus_top15_clean.png
.venv/bin/python src/render_driver_charts.py     # outputs/pillar_breakdown_top15_clean.png, country_factor_heatmap_clean.png
.venv/bin/python src/build_scale_physical_ai.py  # data/abundance_countries_full.csv
.venv/bin/python src/scale_physical_ai_model.py  # outputs/scale_physical_ai_scores.csv, two_scenario_rankings.csv
.venv/bin/python src/render_scale_charts.py      # outputs/quadrant_readiness_vs_scale_clean.png, scale_vs_combined_top15_clean.png
.venv/bin/python src/render_executive_quadrant.py # outputs/quadrant_executive_friendly.png
.venv/bin/python src/render_two_scenarios.py     # outputs/two_scenarios_top15_clean.png
.venv/bin/python src/validate_data.py            # expect: 240/240 checks passed
```

Run the steps in this order: later steps read outputs written by earlier ones.

## Continuous integration

`.github/workflows/abundance-pipeline.yml` runs on every push to `main` and on manual dispatch
(`workflow_dispatch`). On `ubuntu-latest` with Python 3.12 it installs `requirements.txt`, runs the steps
above in order, commits the regenerated binary PNG if `outputs/quadrant_executive_friendly.png` changed,
and uploads `outputs/` (CSV, JSON and PNG charts) as the workflow artifact `abundance-outputs`.
