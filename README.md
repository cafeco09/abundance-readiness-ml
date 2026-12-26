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
United States, South Korea, Australia, Canada, Japan, France, Germany, Sweden, United Kingdom, Netherlands,
Switzerland, Singapore, and Israel. They combine large national scale with high everyday readiness.
The **United States leads overall**: it is #1 on the combined score because it pairs massive AI, power, and
research scale (#2 in the world on scale) with high readiness per person (#7).

**Ready per Person: excellent foundations, smaller national scale.**
Norway, Denmark, Finland, Ireland, Austria, Belgium, New Zealand, Estonia, Slovenia, and Luxembourg.
These countries have smaller populations, so they do not build on the factory scale of continents. But they
lead in clean energy, education, institutions, and everyday readiness, which means their citizens can adopt
and benefit quickly as global AI and clean technology scale up. **Norway ranks #1 per person.**
(Switzerland is often grouped with these countries, but on the scale measure it sits just above the middle,
so on this chart it falls among the Front-Runners.)

**Mega Builders: huge scale, still catching up per person.**
China, India, Brazil, Spain, Poland, Italy, Malaysia, Türkiye, Mexico, and Vietnam.
They are building power stations, grids, factories, and engineering talent at remarkable speed.
**China is #1 in physical scale** and **#1 in electricity added over the last five years**. India is #3 on scale
and #2 in electricity added, and Brazil is #9 on scale. Their main challenge is raising everyday readiness
per person across very large populations: China is #32 per person, Brazil #37, and India #45.

**Still Building: working on both fronts.**
United Arab Emirates, Czechia, Saudi Arabia, Hungary, Portugal, Greece, Chile, Thailand, Slovakia,
Indonesia, Qatar, and South Africa. These economies are expanding power and industry while strengthening
education, jobs, and digital foundations.

*A note on the "average" lines:* they mark the median, the middle country of the 45, not a pass mark.
Countries close to a line could move between paths with small changes.

### Datasets & Data Sources

You can browse or download the datasets directly in this repository:

- **[Full 45-Country Dataset (`data/abundance_countries_full.csv`)](data/abundance_countries_full.csv)** — Complete dataset combining all 4 per-capita readiness pillars and the 5 Scale & Physical-AI indicators.
- **[4-Pillar Per-Capita Dataset (`data/abundance_countries_4pillar.csv`)](data/abundance_countries_4pillar.csv)** — Cleaned per-capita indicators (Tech & AI, Clean Energy & Institutions, Commodities & Resource Security, Education & Jobs).
- **[2015–2025 Historical Timeline (`data/abundance_timeline_4pillar_index.csv`)](data/abundance_timeline_4pillar_index.csv)** — Annual pillar and composite index series used for the timeline charts and 2026–2035 projections.
- **[External AI & Robotics Tables](data/external/)** — [Global AI Index 2026 (`global_ai_index_2026.csv`)](data/external/global_ai_index_2026.csv) and [IFR Robot Density 2025 (`ifr_robot_density_2025.csv`)](data/external/ifr_robot_density_2025.csv).
- **[Data Dictionary (`data/data_dictionary.md`)](data/data_dictionary.md)** & **[Full Source Log (`data/sources.md`)](data/sources.md)** — Exact column definitions, vintage years, and missingness notes.
- **[Offline Raw Snapshots (`raw/`)](raw/)** — Original World Bank API JSONs and Our World in Data CSV snapshots for reproducible offline runs.

**Primary public data sources:**

- **[World Bank Open Data — World Development Indicators (WDI)](https://data.worldbank.org/)** — R&D spending (`GB.XPD.RSDV.GD.ZS`), researchers (`SP.POP.SCIE.RD.P6`), scientific articles (`IP.JRN.ARTC.SC`), high-tech exports (`TX.VAL.TECH.MF.ZS`, `TX.VAL.TECH.CD`), manufacturing value added (`NV.IND.MANF.CD`), GDP PPP (`NY.GDP.MKTP.PP.CD`, `NY.GDP.PCAP.PP.KD`), labor productivity (`SL.GDP.PCAP.EM.KD`), internet & broadband (`IT.NET.USER.ZS`, `IT.NET.BBND.P2`), education (`SE.TER.ENRR`, `SE.XPD.TOTL.GD.ZS`), and resources (`AG.LND.ARBL.HA.PC`, `ER.H2O.INTR.PC`, `EG.IMP.CONS.ZS`, `NY.GDP.MINR.RT.ZS`, `TX.VAL.MMTL.ZS.UN`).
- **[World Bank Worldwide Governance Indicators (WGI)](https://www.worldbank.org/en/publication/worldwide-governance-indicators)** — Government Effectiveness (`GOV_WGI_GE.EST`) and Regulatory Quality (`GOV_WGI_RQ.EST`).
- **[Our World in Data (OWID) / Ember](https://ourworldindata.org/energy)** — [Total electricity generation](https://ourworldindata.org/grapher/electricity-generation.csv), [low-carbon electricity share](https://ourworldindata.org/grapher/share-electricity-low-carbon.csv), [electricity demand per capita](https://ourworldindata.org/grapher/per-capita-electricity-demand.csv), [mean years of schooling](https://ourworldindata.org/grapher/mean-years-of-schooling), and [cereal production](https://ourworldindata.org/grapher/cereal-production).
- **[International Labour Organization (ILOSTAT via World Bank)](https://ilostat.ilo.org/)** — Labor force participation (`SL.TLF.ACTI.ZS`), unemployment (`SL.UEM.TOTL.ZS`), and wage & salaried employment (`SL.EMP.WORK.ZS`).
- **[Global AI Index 2026](https://globalaiindex.org/rankings/)** — National AI capacity rankings (August 2026 edition).
- **[International Federation of Robotics (IFR) — World Robotics 2026](https://ifr.org/ifr-press-releases/news/robot-density-highest-in-south-korea-singapore-and-germany)** — Industrial robot density per 10,000 manufacturing workers (used in sensitivity analysis).

The technical details, model methodology, and full rankings follow below.

---

Which countries are best positioned for an incoming "Age of Abundance"? This repository scores and ranks
**45 economies** with two complementary approaches and combines them into a **50/50 blended consensus**:

1. **4-Pillar Composite Abundance Score** (transparent weighted index: 35% Tech & AI, 20% Clean Energy & Institutions, 20% Commodities & Resource Security, 25% Education & Jobs)
2. **Supervised ML Ensemble** (predicts log labour productivity, GDP per person employed)
3. **Blended Consensus** = 0.5 x primary 4-Pillar Composite (35/20/20/25) + 0.5 x Supervised Ensemble score

There is no observed label for "reaching abundance", so every score is a proxy and should be read as such.

## The four pillars

Each pillar is the equal-weighted mean of its positively oriented, standardized features (skewed
non-negative features are `log1p`-transformed first; missing values are KNN-imputed, k = 5). Because the
features are sign-aligned, a higher value on any feature never lowers its pillar. Each pillar is rescaled
to 0-100, and the primary composite combines them with these weights:

| Pillar | Primary weight |
|---|---:|
| 1. Technology, AI & Innovation | 35% |
| 2. Clean Energy & Institutions | 20% |
| 3. Commodities & Resource Security | 20% |
| 4. Education & Jobs | 25% |

The primary composite is stored as `composite_primary` (rank `rank_primary`). The earlier equal weighting
(25% per pillar, `composite_equal_25`) is kept as a sensitivity check. Spearman correlation between the
35/20/20/25 and equal 25/25/25/25 composites: **0.993**.

| Pillar | Features |
|---|---|
| 1. Technology, AI & Innovation | Global AI Index 2026, R&D expenditure (% GDP), researchers per million, scientific articles per million, high-tech exports (% manufactured), internet users (%), fixed broadband per 100 |
| 2. Clean Energy & Institutions | low-carbon electricity share, electricity demand per capita, government effectiveness (WGI), regulatory quality (WGI) |
| 3. Commodities & Resource Security | energy self-sufficiency, renewable internal freshwater per capita, arable land per person, cereal production per capita, mineral rents (% GDP), ores & metals exports (% merchandise) |
| 4. Education & Jobs | tertiary enrolment, government education expenditure (% GDP), mean years of schooling, labour force participation (15-64), employment rate, wage & salaried workers share |

A population-residualized version (each pillar regressed on log10 population) is also reported, as is a
sensitivity weightings: equal 25% per pillar, and 40% on Pillar 1 with 20% on each of the others.

## Supervised ML ensemble

Target: log GDP per person employed. Predictors: all 23 pillar features. ElasticNet, Ridge, XGBoost and
LightGBM are evaluated with leave-one-out cross-validation (preprocessing refit inside each fold). Their
out-of-fold predictions are combined with weights proportional to each model's LOOCV R^2, and the ensemble
prediction is rescaled to 0-100. The R^2-weighted ensemble reaches **LOOCV R^2 = 0.791**.

The strongest global predictors are scientific articles per million, the wage & salaried workforce share,
regulatory quality, internet penetration, researchers per million and electricity demand per capita.

## Key results: Top 10 primary 4-Pillar Composite (35/20/20/25)

| Rank | Country | Primary Composite | Equal 25/25/25/25 Rank | Shift vs Equal |
|---:|---|---:|---:|---:|
| 1 | Norway | 88.09 | 1 | 0 |
| 2 | Australia | 87.02 | 2 | 0 |
| 3 | Sweden | 82.18 | 3 | 0 |
| 4 | Denmark | 79.80 | 6 | +2 |
| 5 | Canada | 79.19 | 4 | -1 |
| 6 | Finland | 78.66 | 5 | -1 |
| 7 | United States | 76.17 | 7 | 0 |
| 8 | Switzerland | 75.96 | 8 | 0 |
| 9 | South Korea | 72.80 | 10 | +1 |
| 10 | Germany | 69.11 | 11 | +1 |

## Key results: Top 15 Blended Consensus (50% primary 4-Pillar + 50% supervised ensemble)

| Rank | Country | 4-Pillar Composite (35/20/20/25) | Supervised Ensemble | Blended Score |
|---:|---|---:|---:|---:|
| 1 | Norway | 88.09 | 90.69 | 89.39 |
| 2 | Denmark | 79.80 | 96.99 | 88.40 |
| 3 | Singapore | 65.52 | 100.00 | 82.76 |
| 4 | Australia | 87.02 | 77.47 | 82.25 |
| 5 | Switzerland | 75.96 | 85.21 | 80.59 |
| 6 | Sweden | 82.18 | 78.22 | 80.20 |
| 7 | Finland | 78.66 | 79.61 | 79.13 |
| 8 | South Korea | 72.80 | 85.22 | 79.01 |
| 9 | Canada | 79.19 | 75.73 | 77.46 |
| 10 | United States | 76.17 | 71.12 | 73.64 |
| 11 | Netherlands | 68.15 | 78.59 | 73.37 |
| 12 | United Kingdom | 69.00 | 77.24 | 73.12 |
| 13 | Ireland | 64.06 | 81.73 | 72.90 |
| 14 | Belgium | 63.54 | 79.11 | 71.32 |
| 15 | Germany | 69.11 | 73.07 | 71.09 |

Spearman correlation between the primary 35/20/20/25 composite and the supervised ensemble: **0.779**.

Top 5 major economies (population >= 15M) by Blended Consensus: Australia (82.25), South Korea (79.01), Canada (77.46), United States (73.64), Netherlands (73.37).

## Scale & Physical-AI track and Dual-Track Combined score

Alongside the per-capita readiness model, a second track measures absolute build-out scale. The
**Scale & Physical-AI Index** (0-100) is the equal-weighted mean of six sign-aligned, standardized indicators:

| Indicator | Source | Missing |
|---|---|---|
| Total electricity generation (TWh), latest 2024-2025 | Our World in Data / Ember | 0/45 |
| Electricity generation added over 5 years (TWh) | Derived from the same series | 0/45 |
| Manufacturing value added (current US$) | World Bank NV.IND.MANF.CD | 0/45 |
| High-technology exports (current US$) | World Bank TX.VAL.TECH.CD | 0/45 |
| Total R&D capital (R&D % GDP x GDP PPP, same year) | World Bank NY.GDP.MKTP.PP.CD + R&D % GDP | 0/45 |
| Global AI Index 2026 | Global AI Index | 1/45 (New Zealand, KNN-imputed) |

Right-skewed positive indicators use log1p. Generation added includes negative values, so it uses the signed log
`sign(x) * log1p(|x|)`. No country-level AI data-centre dataset with complete coverage of the 45 economies was
verified, so none was added. Robot density (observed for 24/45) is only a sensitivity check.

**Dual-Track Combined Score** = 50% Per-Capita Readiness (35/20/20/25) + 50% Scale & Physical-AI Index.

| Scale rank | Country | Scale Index | Dual-track rank | Country | Combined | Per-capita | Scale |
|---:|---|---:|---:|---|---:|---:|---:|
| 1 | China | 100.00 | 1 | United States | 84.95 | 76.17 | 93.72 |
| 2 | United States | 93.72 | 2 | China | 74.55 | 49.10 | 100.00 |
| 3 | India | 69.68 | 3 | South Korea | 70.70 | 72.80 | 68.60 |
| 4 | South Korea | 68.60 | 4 | Australia | 66.17 | 87.02 | 45.31 |
| 5 | Japan | 67.69 | 5 | Canada | 64.15 | 79.19 | 49.12 |
| 6 | France | 63.60 | 6 | Japan | 64.12 | 60.55 | 67.69 |
| 7 | Germany | 56.63 | 7 | France | 63.61 | 63.62 | 63.60 |
| 8 | United Kingdom | 52.23 | 8 | Germany | 62.87 | 69.11 | 56.63 |
| 9 | Brazil | 50.81 | 9 | Sweden | 62.71 | 82.18 | 43.24 |
| 10 | Netherlands | 50.72 | 10 | Norway | 60.69 | 88.09 | 33.30 |

Supervised ML check (LOOCV, log GDP per worker, R^2-weighted ensemble): 23 pillar features R^2 = 0.7906,
MAE = 0.1902; adding the five new scale features (28 features) R^2 = 0.8207, MAE = 0.1704.

New charts: `outputs/quadrant_readiness_vs_scale_clean.png` and `outputs/scale_vs_combined_top15_clean.png`.

Three broad paths reach the top: resource + clean-grid powerhouses (Norway, Australia, Canada), dense
knowledge and AI hubs (Singapore, Switzerland, South Korea, Denmark), and frontier AI at scale (United States).

## Repository layout

```
data/
  abundance_countries_4pillar.csv          audited 4-pillar dataset (45 countries)
  abundance_countries_with_commodities.csv dataset before the education & jobs pillar was added
  abundance_countries_clean.csv            audited, vintage-harmonized core dataset
  abundance_countries.csv                  original core dataset
  abundance_timeline_4pillar_index.csv     2015-2035 4-pillar timeline, composite recomputed with 35/20/20/25 weights
  audit_stale_values.csv                   log of stale (pre-2020) values set missing
  external/                                Global AI Index 2026 and IFR robot density inputs
  data_dictionary.md, sources.md           column definitions and sources
raw/
  commodities/, edu_jobs/                  World Bank and OWID snapshots used by the validation checks
outputs/
  before_commodities/all_countries_scored.csv   earlier PCA ranking (comparison column)
  commodities_model_a_comparison.csv, commodities_model_b.csv   earlier commodities-stage results (comparison)
  (everything else in outputs/ is generated by the pipeline)
src/
  validate_data.py          148 automated data checks
  four_pillar_model.py      4-pillar scores (primary 35/20/20/25 + equal sensitivity), bootstrap, population-residualized scores
  four_pillar_model_b.py    supervised models on the 23 pillar features (LOOCV)
  ensemble_blend.py         R^2-weighted supervised ensemble and 50/50 blended consensus
  render_clean_timelines.py clean 2015-2035 timeline charts
  render_clean_blend.py     Top 15 blended consensus chart
  render_driver_charts.py   pillar breakdown and country factor heatmap
  train_models.py           shared preprocessing and modelling helpers
.github/workflows/abundance-pipeline.yml   CI pipeline
```

The pipeline runs fully offline from the committed files; no downloads are needed.

## Run locally

```bash
python -m venv .venv
.venv/bin/pip install -r requirements.txt

.venv/bin/python src/validate_data.py          # 142/142 before scores exist; 149/149 after the 4-pillar scores
.venv/bin/python src/four_pillar_model.py      # outputs/four_pillar_scores.csv, four_pillar_metrics.json
.venv/bin/python src/four_pillar_model_b.py    # outputs/four_pillar_model_b.csv
.venv/bin/python src/ensemble_blend.py         # outputs/ensemble_blend_rankings.csv
.venv/bin/python src/render_clean_timelines.py # outputs/timeline_*_clean.png
.venv/bin/python src/render_clean_blend.py     # outputs/blended_consensus_top15_clean.png
.venv/bin/python src/render_driver_charts.py   # outputs/pillar_breakdown_top15_clean.png, country_factor_heatmap_clean.png
.venv/bin/python src/build_scale_physical_ai.py  # data/abundance_countries_full.csv
.venv/bin/python src/scale_physical_ai_model.py  # outputs/scale_physical_ai_scores.csv
.venv/bin/python src/render_scale_charts.py      # outputs/quadrant_readiness_vs_scale_clean.png, scale_vs_combined_top15_clean.png
.venv/bin/python src/validate_data.py          # expect: 186/186 checks passed
```

Run the steps in this order: later steps read outputs written by earlier ones.

## Continuous integration

`.github/workflows/abundance-pipeline.yml` runs on every push to `main` and on manual dispatch
(`workflow_dispatch`). On `ubuntu-latest` with Python 3.12 it installs `requirements.txt`, runs the steps above in order, and uploads `outputs/` (CSV, JSON and PNG charts) as the workflow artifact
`abundance-outputs`.
