# Data dictionary — abundance_countries_clean.csv

Audited dataset: 45 countries. `data/abundance_countries.csv` is the original compiled file and is left unchanged.
Modeling uses the `*_harmonized` columns, which equal the original values except that observations from before 2020 are set to missing.

`vintage_gap_<col> = 2025 − <col>_year`. The 2026 Global AI Index therefore has a gap of −1.
`max_vintage_gap` is the largest gap across all indicators in the row. `max_vintage_gap_core_features` excludes robot density and the productivity target.
`stale_<col>` is True when the observation year is before 2020.

## Cross-sectional indicators

| Column | Unit / scale | Source | Vintage in sample | Notes |
| --- | --- | --- | --- | --- |
| global_ai_index_2026 | Index score, 0–100 | Global AI Index 2026, https://globalaiindex.org/rankings/ (190 governments) | 2026 | Missing for New Zealand: NZL is not in the published table. Left missing. |
| rd_expenditure_pct_gdp | % of GDP | World Bank WDI GB.XPD.RSDV.GD.ZS | 2020–2024 | |
| researchers_per_million | Researchers (FTE) per million people | World Bank WDI SP.POP.SCIE.RD.P6 (UNESCO UIS source) | 2010–2024 | Stale and set missing in harmonized column: AUS 2010 (4,568.57), BRA 2014 (903.20), GBR 2017 (4,472.69). ISR never reported. No newer verified value found in World Bank, OWID or UNESCO UIS (UIS RESDEN.INHAB.TFTE checked; latest UIS years are AUS 2010, GBR 2017, BRA 2014, ISR none). Harmonized missing: 4/45. |
| high_tech_exports_pct_manufactured | % of manufactured exports | World Bank WDI TX.VAL.TECH.MF.ZS | 2023–2025 | High values for SGP (64.46) and IRL (60.69) are genuine for this definition: electronics/pharma re-exports dominate manufactured exports. MYS 56.90 and VNM 44.26 are also high. |
| scientific_articles_per_million | Articles per million people | World Bank IP.JRN.ARTC.SC / SP.POP.TOTL | 2023 | Complete for all 45 countries. |
| robot_density_per_10k | Industrial robots per 10,000 manufacturing employees | IFR World Robotics 2026 chart (2025 data) plus IFR figures for UK, Poland, Mexico | 2025 | Missing for 21/45, clustered in Gulf states and emerging markets. Excluded from the primary model; used only in complete-case / sensitivity models. BEL and LUX share IFR's joint value 215. |
| low_carbon_electricity_share_pct | % of electricity generation (renewables + nuclear) | Our World in Data (Ember / Energy Institute) | 2024–2025 | |
| electricity_demand_kwh_per_capita | kWh per person | Our World in Data | 2024–2025 | |
| gdp_per_capita_ppp | Constant 2021 international $ per person | World Bank NY.GDP.PCAP.PP.KD | 2025 | Model A feature; excluded from Model B (leakage with GDP per worker). |
| internet_users_pct | % of population | World Bank IT.NET.USER.ZS | 2024–2025 | |
| fixed_broadband_per_100 | Subscriptions per 100 people | World Bank IT.NET.BBND.P2 | 2023–2025 | |
| gov_effectiveness_wgi | WGI estimate, approx. −2.5 (weak) to +2.5 (strong) | World Bank WGI GOV_WGI_GE.EST | 2025 | |
| regulatory_quality_wgi | WGI estimate, approx. −2.5 to +2.5 | World Bank WGI GOV_WGI_RQ.EST | 2025 | China: regulatory quality −0.111 vs government effectiveness +0.624. Both are 2025 estimates from the same WGI release, so the gap is a genuine difference between the two dimensions, not a vintage mismatch. India (−0.170), Brazil (−0.442), Mexico (−0.234), Türkiye (−0.172) and Vietnam (−0.140) also have negative regulatory quality. |
| labor_productivity_gdp_per_worker | GDP per person employed, constant 2021 PPP $ | World Bank SL.GDP.PCAP.EM.KD | 2025 | Model B target only. |

## Derived change columns (recomputed on common windows)

| Column | Definition |
| --- | --- |
| energy_base_year, energy_latest_year, energy_window_years | Base 2020 for all countries; latest 2025 (2024 for ARE, SAU, IDN, so window = 4 years) |
| low_carbon_share_base / low_carbon_share_latest | Low-carbon electricity share (%) in base / latest year |
| electricity_kwh_pc_base / electricity_kwh_pc_latest | Electricity demand per capita in base / latest year |
| lowcarbon_kwh_pc_base / lowcarbon_kwh_pc_latest_common | Demand per capita × low-carbon share / 100 |
| lowcarbon_kwh_pc_cagr_pct_per_yr | Annualized growth of low-carbon kWh per capita, % per year |
| low_carbon_share_change_pp, low_carbon_share_change_pp_per_yr | Change in low-carbon share (percentage points) and per year |
| labor_productivity_base_year … labor_productivity_cagr_pct_per_yr | 2020 → 2025 for all 45 countries, annualized % per year |
| rd_base_year, rd_latest_year, rd_window_years, rd_base_value, rd_latest_value | Target window 2018 → 2023. Where unavailable, nearest observed year (base in 2016–2019 closest to 2018; latest in 2021–2024 closest to 2023; ties go to the later year). rd_window_is_2018_2023 flags exact windows (32/45). |
| rd_pct_gdp_change_pp, rd_pct_gdp_change_pp_per_yr | Change in R&D % of GDP (percentage points) and per year |

R&D windows that are not exactly 2018–2023: SGP 2018–2022, CHE 2019–2023, AUS 2019–2021, ARE 2018–2021, IND 2018–2022, MYS 2018–2022, NZL 2019–2023, ZAF 2018–2022, CHL 2018–2022, QAT 2018–2021, VNM 2019–2023. SAU (no observation in 2016–2019) and IDN (latest 2020) have no usable window and are missing.

The old heterogeneously windowed columns (`*_5y_*`, `rd_pct_gdp_change`, `rd_change_window`) were removed from the clean file and remain in the original CSV. Note: in the original file the labour-productivity window is 2020–2025 for all 45 countries, including SAU, IDN and CAN.

Validation: `python src/validate_data.py` — 56/56 checks pass.

## Commodities & Resource Security pillar — data/abundance_countries_with_commodities.csv

Built by `src/build_commodities.py` from `data/abundance_countries_clean.csv` plus snapshots saved in `raw/commodities/` (World Bank API, last updated 2026-12-16; Our World in Data). All pre-existing columns are unchanged. Each indicator has `<col>_year`, `vintage_gap_<col>` (= 2025 − year), `stale_<col>` and `<col>_harmonized`. No commodity observation is older than 2020, so no value is dropped as stale.

| Column | Unit / scale | Source | Vintage in sample | Missing | Used in model | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| net_energy_imports_pct_energy_use | Net energy imports, % of energy use; negative = net exporter | World Bank EG.IMP.CONS.ZS | 2024 (all 45) | 0/45 | No (source of the next column) | Norway −729.0, Qatar −395.5, Australia −211.2; Singapore +293.9 and Luxembourg +109.8 exceed 100 because of bunkering / re-exports. |
| energy_self_sufficiency_pct | 100 − net energy imports (% of energy use); >100 = net exporter | Derived from EG.IMP.CONS.ZS | 2024 | 0/45 | Yes | Right-skewed (3.13) but negative for Singapore (−193.9), so not log-transformed. |
| mineral_rents_pct_gdp | Mineral rents, % of GDP (tin, gold, lead, zinc, iron, copper, nickel, silver, bauxite, phosphate) | World Bank NY.GDP.MINR.RT.ZS | 2021 (all 45) | 0/45 | Yes | Latest available year is 2021, inside the ≥2020 window (vintage gap 4). Many zeros. Skew 4.24, log1p 2.52. Measures extraction income, not access to minerals. |
| ores_metals_exports_pct_merchandise | Ores and metals exports, % of merchandise exports | World Bank TX.VAL.MMTL.ZS.UN | 2025 (42), 2024 (QAT), 2023 (ARE, VNM) | 0/45 | Yes | Skew 3.93, log1p 1.65. Chile 58.6, Australia 34.6, South Africa 30.1. |
| renewable_internal_freshwater_m3_per_capita | Cubic metres per person | World Bank ER.H2O.INTR.PC | 2022 (44), 2021 (ISR) | 0/45 | Yes | Skew 2.64, log1p −0.70. |
| arable_land_ha_per_person | Hectares per person | World Bank AG.LND.ARBL.HA.PC | 2024 (all 45) | 0/45 | Yes | Skew 2.65, log1p 2.01. Singapore ≈ 0.0001. |
| cereal_production_tonnes | Tonnes | Our World in Data cereal-production (FAO) | 2024 (44) | 1/45 (SGP) | No (source of the next column) | Singapore has no observation; left missing, not set to zero. |
| cereal_production_kg_per_capita | kg per person = tonnes / population in the same year × 1000 | OWID/FAO cereal-production and World Bank SP.POP.TOTL | 2024 | 1/45 (SGP), KNN-imputed inside the pipeline | Yes | Skew 1.52, log1p −1.63 (log over-corrects, but the rule applies log1p because raw skew > 0.75). |

Not used: World Bank food production index AG.PRD.FOOD.XD (an index relative to 2014–2016, not a level of capacity); OWID lithium and cobalt production (2025 data, but only 7 and 5 of the 45 countries are listed, so coverage is too narrow); EG.EGY.PROD.KT.OE (indicator not found in the API).

Corrected log rule (commodities rerun): log1p only when all observed values are ≥ 0 and sample skewness > 0.75. Applied to Global AI Index, R&D % GDP, high-tech exports, electricity per capita, GDP per capita, robot density, and the five non-negative commodity features. Not applied to researchers per million (skew 0.01), scientific articles per million (0.15), fixed broadband (−1.01), or energy self-sufficiency (negative values).

Validation: `python src/validate_data.py` — 99/99 checks pass, including the commodity identities, raw-snapshot agreement and vintage checks.

## Education & Jobs pillar — data/abundance_countries_4pillar.csv

Built by `src/build_edu_jobs.py` from `data/abundance_countries_with_commodities.csv` plus snapshots in `raw/edu_jobs/` (World Bank API, last updated 2026-12-16; Our World in Data). All earlier columns are unchanged. Each new indicator has `<col>_year`, `vintage_gap_<col>` (= 2025 − year), `stale_<col>` and `<col>_harmonized`. No selected observation is older than 2020.

| Column | Unit / scale | Source | Vintage in sample | Missing | Used in pillar 4 | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| tertiary_enrollment_gross_pct | Gross enrolment ratio, % (can exceed 100) | World Bank SE.TER.ENRR | 2024 (35), 2025 (9), 2022 (IRL) | 0/45 | Yes | Greece 165.4 is a genuine gross ratio. Luxembourg 22.4 is low because many residents study abroad. Skew 0.64, no log. |
| gov_education_expenditure_pct_gdp | % of GDP | World Bank SE.XPD.TOTL.GD.ZS | 2021–2025 (2023 for 30; 2021 ARE, IRL; 2022 USA, CAN, ISR, MEX, VNM) | 0/45 | Yes | Skew −0.31, no log. |
| mean_years_schooling | Years, adults | Our World in Data mean-years-of-schooling (UNDP) | 2020 (all 45); series is 5-yearly | 0/45 | Yes | vintage gap 5. Skew −0.59, no log. |
| labor_force_participation_15_64_pct | % of population aged 15–64, ILO modelled | World Bank SL.TLF.ACTI.ZS | 2025 | 0/45 | Yes | Skew −0.65, no log. |
| unemployment_pct | % of labour force, ILO modelled | World Bank SL.UEM.TOTL.ZS | 2025 | 0/45 | No (source of next column) | South Africa 32.4 is a genuine outlier. |
| employment_rate_pct | 100 − unemployment % | Derived from SL.UEM.TOTL.ZS | 2025 | 0/45 | Yes (inverted unemployment, higher = healthier) | Skew −4.33, no log. |
| wage_salaried_workers_pct | Wage and salaried workers, % of employment, ILO modelled | World Bank SL.EMP.WORK.ZS | 2025 | 0/45 | Yes | Skew −1.99, no log. India 25.1, Indonesia 46.7, Vietnam 46.7. |

Checked but not used: youth unemployment SL.UEM.1524.ZS (2025, complete, correlation 0.95 with total unemployment); secondary enrolment SE.SEC.ENRR (China latest 2012, stale); adult literacy SE.ADT.LITR.ZS (missing for 24/45, mostly high-income countries); labour force participation 15+ SL.TLF.CACT.ZS (overlaps the 15–64 rate).

Four-pillar scoring (`src/four_pillar_model.py`): per pillar, selective log1p → KNN imputation (k=5) → z-standardise → equal-weighted mean of positively oriented z-scores → rescale 0–100. Composite = 25% per pillar; sensitivity = 40% pillar 1 + 20% each of pillars 2–4. Outputs: `outputs/four_pillar_scores.csv`, `outputs/four_pillar_metrics.json`, `outputs/four_pillar_skewness.csv`.

Validation: `python src/validate_data.py` — 148/148 checks pass.

## Scale & Physical-AI track — data/abundance_countries_full.csv

Built by `src/build_scale_physical_ai.py` from `data/abundance_countries_4pillar.csv` plus snapshots in
`raw/scale_physical_ai/`. All earlier columns are unchanged. Each new indicator has `<col>_year`.

| Column | Unit | Source | Vintage in sample | Missing | Notes |
| --- | --- | --- | --- | --- | --- |
| electricity_generation_twh | TWh | Our World in Data electricity generation (Ember) | 2025 (42), 2024 (ARE, IDN, SAU) | 0/45 | Latest year is 2025 where published, otherwise 2024. log1p (skew 5.23). |
| electricity_generation_added_5y_twh | TWh | Derived from the same OWID/Ember series | window ends 2025 (42) or 2024 (3); base year = end − 5 | 0/45 | generation(end) − generation(end − 5). Negative for 11 countries whose generation fell. Signed log sign(x)·log1p(|x|) because of negative values (skew 6.14 → −0.26). |
| electricity_generation_added_5y_base_year | Year | Derived | 2020 (42), 2019 (3) | 0/45 | Start of the 5-year window. |
| manufacturing_value_added_usd | current US$ | World Bank NV.IND.MANF.CD | 2025 (40), 2024 (3), 2023 (NZL), 2022 (CAN) | 0/45 | log1p (skew 4.62). |
| high_tech_exports_usd | current US$ | World Bank TX.VAL.TECH.CD | 2025 (42), 2024 (QAT), 2023 (ARE, VNM) | 0/45 | Absolute value, unlike the existing high-tech share of manufactured exports. log1p (skew 4.19). |
| rd_capital_usd_ppp | current international $ | Derived: rd_expenditure_pct_gdp / 100 × World Bank NY.GDP.MKTP.PP.CD in the same year | same year as R&D % GDP: 2020–2024 (2023 for 33) | 0/45 | log1p (skew 4.16). |
| global_ai_index_2026 | 0–100 | Global AI Index 2026 (existing column) | 2026 | 1/45 (New Zealand) | Included as the AI & compute scale indicator. KNN-imputed (k=5) for New Zealand. log1p (skew 0.88). |

Scale & Physical-AI Index (`src/scale_physical_ai_model.py`): transform → KNN imputation (k=5) → z-standardise →
equal-weighted mean of the six indicators → rescale 0–100. Per-Capita Readiness = primary 35/20/20/25 composite.
Dual-Track Combined Score = 50% Per-Capita Readiness + 50% Scale & Physical-AI Index.
Outputs: `outputs/scale_physical_ai_scores.csv`, `outputs/scale_physical_ai_metrics.json`, `outputs/scale_physical_ai_skewness.csv`.

Not included: country-level AI data-centre or compute counts. Epoch AI's AI data-centre dataset covers 101 of the
largest sites (about 44% of estimated coverage), not a complete country table for all 45 economies, so it was not used.
Robot density (`robot_density_per_10k`, observed for 24/45) is reported only as a sensitivity check.
