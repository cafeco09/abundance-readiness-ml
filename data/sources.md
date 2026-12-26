# Data Sources & Verification

All World Bank, Our World in Data, and external indicator snapshots were downloaded or verified on **26 December 2026 (IST)**. Country spelling is standardized to **Türkiye** across all tables and documentation. All nullable year columns (`*_year`, `year`, `*_window_years`) are serialized as clean integers (pandas `Int64`, zero `.0` floats).

## Sample & Major Exclusion (Taiwan)

- **Sample**: 45 major economies.
- **Taiwan exclusion (major hardware/AI limitation)**: Taiwan is excluded because the World Bank WDI and WGI APIs do not publish Taiwan series for R&D expenditure, researchers, governance, GDP per capita, or labour productivity, so its row would be mostly missing and not comparable across the 4-pillar model. Because Taiwan is a global leader in leading-edge semiconductor fabrication, AI hardware supply chains, and industrial robotics (303 robots per 10,000 workers in IFR 2025 data; #20 with score 54.0 in the Global AI Index 2026), its absence is a major limitation when interpreting global AI/hardware leadership.

## External Source Verification

1. **Global AI Index 2026 (`data/external/global_ai_index_2026.csv`)**:
   - Source: https://globalaiindex.org/rankings/ (edition *"Synthesis current as of 10 August 2026"*, 190 governments).
   - **Row-by-row verification (26 Dec 2026)**: Verified all 190 rows verbatim against the live upstream table (0 differences across all 190 rows). The upstream publisher itself computes `overall` as the exact equally weighted mean of its four published pillar sub-scores (producing identical decimal endings such as Singapore `74.8, 69.8, 68.8, 69.8 -> 70.8`), and **New Zealand (`NZL`) is genuinely absent** from the 190-government upstream table.
2. **IFR Robot Density (`data/external/ifr_robot_density_2025.csv`)**:
   - Vintage clarification: **2025 robot density data** published in the **IFR World Robotics 2026** press release (12 Nov 2026, https://ifr.org/ifr-press-releases/news/robot-density-highest-in-south-korea-singapore-and-germany, chart `Teaser_Robot_Density.jpg`). Both `data_year = 2025` and `report_edition = "IFR World Robotics 2026"` are stored explicitly in the CSV.
   - All 25 rows carry exact source citations (zero blank `note` cells), including supplementary 2025 IFR figures for United Kingdom (106, Drives & Controls 24 Nov 2026), Poland (86, zrobotyzowany.pl 16 Dec 2026), and Mexico (64, IFR press release 12 Nov 2026).
   - **Joint reporting**: Belgium and Luxembourg are reported jointly by IFR (`215`). Both rows are explicitly flagged with `is_joint_reported = True` and `joint_reporting_group = "BEL+LUX"` so downstream analyses do not treat them as independent observations. Robot density is observed for 24/45 sample countries (plus Taiwan) and is used **only as a sensitivity check**, not in the primary model.

## Complete Indicator Inventory

### Pillar 1 — Technology, AI & Innovation (35% weight)

| Column | Definition | Source | Year(s) used | Missing (raw / harmonized) |
| --- | --- | --- | --- | --- |
| `global_ai_index_2026` | Overall AI readiness score, 0–100 | Global AI Index 2026 (`data/external/global_ai_index_2026.csv`) | 2026 | 1/45 (`NZL`) / 1/45 |
| `rd_expenditure_pct_gdp` | R&D expenditure, % of GDP | World Bank WDI `GB.XPD.RSDV.GD.ZS` | 2020–2024 | 0/45 / 0/45 |
| `researchers_per_million` | Researchers in R&D per million people | World Bank WDI `SP.POP.SCIE.RD.P6` | 2010–2024 | 1/45 (`ISR`) / 4/45 (`ISR`, plus stale pre-2020 `AUS`, `BRA`, `GBR`) |
| `scientific_articles_per_million` | Journal articles (`IP.JRN.ARTC.SC`) / population (`SP.POP.TOTL`) × 1e6 | World Bank WDI | 2023 | 0/45 / 0/45 |
| `high_tech_exports_pct_manufactured` | High-tech exports, % of manufactured exports | World Bank WDI `TX.VAL.TECH.MF.ZS` | 2023–2025 | 0/45 / 0/45 |
| `internet_users_pct` | Individuals using the internet, % of population | World Bank WDI `IT.NET.USER.ZS` | 2024–2025 | 0/45 / 0/45 |
| `fixed_broadband_per_100` | Fixed broadband subscriptions per 100 people | World Bank WDI `IT.NET.BBND.P2` | 2023–2025 | 0/45 / 0/45 |

### Pillar 2 — Clean Energy & Institutions (20% weight)

| Column | Definition | Source | Year(s) used | Missing (raw / harmonized) |
| --- | --- | --- | --- | --- |
| `low_carbon_electricity_share_pct` | Renewables + nuclear share of electricity generation, % | Our World in Data / Ember (`share-electricity-low-carbon.csv`) | 2024–2025 | 0/45 / 0/45 |
| `electricity_demand_kwh_per_capita` | Electricity demand per capita, kWh | Our World in Data / Ember (`per-capita-electricity-demand.csv`) | 2024–2025 | 0/45 / 0/45 |
| `gov_effectiveness_wgi` | Government effectiveness estimate (WGI) | World Bank WGI `GOV_WGI_GE.EST` | 2023 | 0/45 / 0/45 |
| `regulatory_quality_wgi` | Regulatory quality estimate (WGI) | World Bank WGI `GOV_WGI_RQ.EST` | 2023 | 0/45 / 0/45 |

### Pillar 3 — Commodities & Resource Security (20% weight)

| Column | Definition | Source | Year(s) used | Missing (raw / harmonized) |
| --- | --- | --- | --- | --- |
| `net_energy_imports_pct_energy_use` | Net energy imports, % of energy use (negative = net exporter) | World Bank WDI `EG.IMP.CONS.ZS` | 2024 | 0/45 / 0/45 |
| `energy_self_sufficiency_pct` | Derived: `100 - net_energy_imports_pct_energy_use` | Derived from `EG.IMP.CONS.ZS` | 2024 | 0/45 / 0/45 |
| `renewable_internal_freshwater_m3_per_capita` | Renewable internal freshwater resources per capita, m³ | World Bank WDI `ER.H2O.INTR.PC` | 2021–2022 | 0/45 / 0/45 |
| `arable_land_ha_per_person` | Arable land, hectares per person | World Bank WDI `AG.LND.ARBL.HA.PC` | 2024 | 0/45 / 0/45 |
| `cereal_production_kg_per_capita` | Cereal production (`owid_cereal-production.csv`) / population (`SP.POP.TOTL`) × 1000 | Our World in Data / FAO + World Bank | 2024 | 0/45 / 0/45 (`SGP` explicitly set to `0.0` with `sgp_cereal_zero_filled = True`) |
| `mineral_rents_pct_gdp` | Mineral rents, % of GDP | World Bank WDI `NY.GDP.MINR.RT.ZS` | 2021 | 0/45 / 0/45 (20/45 zeros) |
| `ores_metals_exports_pct_merchandise` | Ores and metals exports, % of merchandise exports | World Bank WDI `TX.VAL.MMTL.ZS.UN` | 2023–2025 | 0/45 / 0/45 |

### Pillar 4 — Education & Jobs (25% weight)

| Column | Definition | Source | Year(s) used | Missing (raw / harmonized) |
| --- | --- | --- | --- | --- |
| `tertiary_enrollment_gross_pct` | Gross tertiary school enrolment ratio, % | World Bank WDI `SE.TER.ENRR` | 2022–2025 | 0/45 / 0/45 |
| `gov_education_expenditure_pct_gdp` | Government expenditure on education, % of GDP | World Bank WDI `SE.XPD.TOTL.GD.ZS` | 2021–2025 | 0/45 / 0/45 |
| `mean_years_schooling` | Average years of schooling (adults 25+) | Our World in Data / UNDP (`owid_mean-years-of-schooling.csv`) | 2020 | 0/45 / 0/45 |
| `labor_force_participation_15_64_pct` | Labour force participation rate, ages 15–64, % (ILO) | World Bank WDI `SL.TLF.ACTI.ZS` | 2025 | 0/45 / 0/45 |
| `unemployment_pct` | Total unemployment rate, % of labour force (ILO) | World Bank WDI `SL.UEM.TOTL.ZS` | 2025 | 0/45 / 0/45 |
| `employment_rate_pct` | Derived: `100 - unemployment_pct` | Derived from `SL.UEM.TOTL.ZS` | 2025 | 0/45 / 0/45 |
| `wage_salaried_workers_pct` | Wage and salaried workers, % of total employment (ILO) | World Bank WDI `SL.EMP.WORK.ZS` | 2025 | 0/45 / 0/45 |

### Target, Scale & Physical-AI Track, and Derived Momentum Columns

| Column | Definition | Source | Year(s) used | Missing |
| --- | --- | --- | --- | --- |
| `labor_productivity_gdp_per_worker` | Supervised target: GDP per person employed (constant 2021 PPP $) | World Bank WDI `SL.GDP.PCAP.EM.KD` | 2025 | 0/45 |
| `gdp_per_capita_ppp` | GDP per capita, PPP (constant 2021 international $; excluded from supervised predictors to prevent leakage) | World Bank WDI `NY.GDP.PCAP.PP.KD` | 2025 | 0/45 |
| `lowcarbon_kwh_pc_cagr_pct_per_yr` | Annualized 5-year CAGR of low-carbon electricity per capita, %/yr | Derived from OWID / Ember | 2020–2025 (42), 2019–2024 (3) | 0/45 |
| `labor_productivity_cagr_pct_per_yr` | Annualized 5-year CAGR of GDP per worker, %/yr | Derived from `SL.GDP.PCAP.EM.KD` | 2020–2025 | 0/45 |
| `rd_pct_gdp_change_pp`, `rd_pct_gdp_change_pp_per_yr` | 5-year change (percentage points and pp/yr) in R&D % GDP | Derived from `GB.XPD.RSDV.GD.ZS` | 2018–2023 (32), shifted (11), missing (2: `SAU`, `IDN`) | 2/45 |
| `electricity_generation_twh` | Total electricity generation, TWh | OWID / Ember (`owid_electricity-generation.csv`) | 2025 (42), 2024 (3) | 0/45 |
| `electricity_generation_added_5y_twh` | Derived: `generation(latest) - generation(latest - 5)`, TWh | Derived from `owid_electricity-generation.csv` | 2020–2025 (42), 2019–2024 (3) | 0/45 |
| `manufacturing_value_added_const2015_usd` | Manufacturing value added deflated to **constant 2015 US$** using World Bank USA GDP deflator (`NY.GDP.DEFL.ZS`, normalized 2015 = 100); raw nominal `NV.IND.MANF.CD` also retained | World Bank `NV.IND.MANF.CD` + `USA_NY.GDP.DEFL.ZS.json` | 2022–2025 | 0/45 |
| `high_tech_exports_const2015_usd` | High-technology exports deflated to **constant 2015 US$** using World Bank USA GDP deflator (`NY.GDP.DEFL.ZS`, 2015 = 100); raw nominal `TX.VAL.TECH.CD` also retained | World Bank `TX.VAL.TECH.CD` + `USA_NY.GDP.DEFL.ZS.json` | 2023–2025 | 0/45 |
| `rd_capital_usd_ppp` | Derived: `rd_expenditure_pct_gdp / 100 × NY.GDP.MKTP.PP.CD` (same year as R&D observation) | World Bank WDI | 2020–2024 | 0/45 |

*Note on constant-USD standardization*: World Bank `NV.IND.MANF.KD` (constant 2015 US$) omits China (`CHN`, 44/45 coverage). To preserve full 45/45 coverage on a single inflation-adjusted currency basis across countries and years (2022–2025), both `NV.IND.MANF.CD` and `TX.VAL.TECH.CD` are deflated via the World Bank US GDP deflator (`NY.GDP.DEFL.ZS`, normalized to 2015 = 100), snapshotted at `raw/scale_physical_ai/USA_NY.GDP.DEFL.ZS.json`.

## Exact Missingness Summary

In the harmonized 4-pillar + scale dataset (`data/abundance_countries_full.csv`):
- `global_ai_index_2026`: **1/45** missing (`NZL`, genuinely absent upstream; KNN-imputed inside models).
- `researchers_per_million_harmonized`: **4/45** missing (`ISR` absent upstream; `AUS` 2010, `BRA` 2014, `GBR` 2017 flagged stale pre-2020 and nulled in `*_harmonized` — logged in `data/audit_stale_values.csv`).
- `robot_density_per_10k`: **21/45** missing (sensitivity check only).
- `rd_pct_gdp_change_pp` / `rd_base_year`: **2/45** missing (`SAU`, `IDN`, momentum column only; not a pillar predictor).
- `cereal_production_kg_per_capita`: **0/45** missing after explicitly setting city-state Singapore (`SGP`) to `0.0` (`sgp_cereal_zero_filled = True`).
- All remaining **21 pillar features**, all **5 new Scale features**, and the supervised target `labor_productivity_gdp_per_worker`: **0/45** missing.

## Shifted Windows & Weak-Proxy Caveats

- **Shifted energy 5-year windows (`energy_5y_window_shifted = True`)**: 3 countries (`ARE`, `SAU`, `IDN`) use `2019–2024` instead of `2020–2025` because 2025 Ember electricity data is not yet published for them.
- **Non-standard R&D 5-year windows (`rd_5y_window_nonstandard = True`)**: 13 countries — 11 on non-`2018–2023` windows (`SGP`, `CHE`, `AUS`, `ARE`, `IND`, `MYS`, `NZL`, `ZAF`, `CHL`, `QAT`, `VNM`) plus 2 missing (`SAU`, `IDN`).
- **Weak proxies**:
  - `mineral_rents_pct_gdp` (20/45 zeros) measures domestic extraction income as a share of GDP, **not** critical-mineral refining or supply-chain access.
  - `high_tech_exports_pct_manufactured` is inflated by entrepôt/re-export trade hubs (`SGP`, `IRL`).
  - `tertiary_enrollment_gross_pct` is a UNESCO **gross** enrolment ratio (total tertiary students of any age divided by the 5-year post-secondary cohort) and therefore exceeds `100%` in several countries (`GRC` 165.4%, `TUR` 112.7%, `AUS` 107.8%, etc.).

## Companion Audited Tables

- `data/audit_stale_values.csv`: Complete audit log of pre-2020 values nulled in `*_harmonized` columns.
- `data/abundance_timeline_4pillar_index.csv`: 945-row panel (45 countries × 21 years, 2015–2025 historical + 2026–2035 linear projections) evaluated on the fixed 2025 reference scale. Historical values can fall outside `[0, 100]` (e.g., `IND` −58.70 in Pillar 1 in 2015; `NOR` 106.54 in Pillar 4 in 2020) intentionally so genuine multi-year progress is not erased by per-year rescaling. Rows with `n_carried_forward >= 8` (49 rows, including `USA` 2025 with 11 carried-forward features) are flagged via `heavy_carry_forward_flag = True`. All 945 rows were audited for YoY jumps `|Δ| >= 8`: there are **0** jumps in `composite` and **32** flagged rows (`yoy_jump_ge8_flag = True`) in individual pillars (23 in Pillar 1, 0 in Pillar 2, 4 in Pillar 3, 6 in Pillar 4 — reflecting real telecom/COVID/commodity shifts and 2025 carry-forward transitions in `AUS`, `CHL`, `ISR`, `QAT`).
