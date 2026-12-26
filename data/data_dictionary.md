# Data Dictionary — Full Abundance Readiness Dataset

Covers `data/abundance_countries_full.csv` (45 countries, 191 columns) and its companion tables:
`data/abundance_countries_4pillar.csv`, `data/abundance_countries_with_commodities.csv`,
`data/abundance_countries_clean.csv`, `data/abundance_timeline_4pillar_index.csv`, and `data/external/*`.

Country spelling is standardized to **Türkiye**. All year columns (`year`, `*_year`, `*_window_years`)
are stored as clean integers (pandas `Int64`, no `.0` floats).

## Primary 4-Pillar Composite Weights & Transforms

Primary composite weights (`composite_primary`, `rank_primary`):
- **Pillar 1 — Technology, AI & Innovation**: **35%**
- **Pillar 2 — Clean Energy & Institutions**: **20%**
- **Pillar 3 — Commodities & Resource Security**: **20%**
- **Pillar 4 — Education & Jobs**: **25%**

Sensitivity checks (reported alongside primary): equal 25% per pillar (`composite_equal_25`, Spearman ρ = 0.992 vs primary) and Tech-40 (`40/20/20/20`, `composite_tech40`).

### Skewness Transforms (applied before KNN imputation k=5 and z-standardization)

| Rule / Feature | Transform | Formula | Rationale & Skewness Effect |
| --- | --- | --- | --- |
| `cereal_production_kg_per_capita` | Square root | `sqrt(x)` | Replaces `log1p` (which over-corrected skew from `+1.52` to `-1.71`); brings skew to `+0.37` with `SGP = 0.0`. |
| `energy_self_sufficiency_pct` | Smooth signed log | `asinh(x / 50)` | Handles extreme negative entrepôt (`SGP` `-193.9%`) and exporter (`NOR` `+829.0%`) values strictly monotonically; reduces skew from `+3.13` to `-0.10`. |
| Other non-negative features with `skew > 0.75` | Log1p | `log1p(x)` | Compresses heavy right tails (e.g., freshwater, arable land, mineral rents, electricity/capita, manufacturing, high-tech exports, R&D capital). |
| `electricity_generation_added_5y_twh` (Scale track) | Signed log | `sign(x)·log1p(\|x\|)` | Order-preserving signed log for 5-year generation changes that include negative values. |

## Core Identifiers & Audit Flags

| Column | Type | Meaning |
| --- | --- | --- |
| `iso3`, `country` | string | ISO-3 country code and standardized name (using **Türkiye**). Taiwan is excluded due to World Bank WDI/WGI omission (major semiconductor/AI limitation). |
| `<feature>_year` | Int64 | Observation year of the latest non-missing value. |
| `vintage_gap_<feature>` | Int64 | `2025 - <feature>_year`. |
| `stale_<feature>` | bool | `True` when observation year `< 2020`. |
| `<feature>_harmonized` | float | Equals `<feature>` when `year >= 2020`, else `NaN`. Used by all models. |
| `sgp_cereal_zero_filled` | bool | `True` only for Singapore (`SGP`), where `cereal_production_kg_per_capita` is explicitly set to `0.0` (city-state with zero commercial cereal farming) instead of KNN-imputed. |
| `energy_5y_window_shifted` | bool | `True` for the 3 countries (`ARE`, `SAU`, `IDN`) on `2019–2024` electricity windows rather than `2020–2025`. |
| `rd_5y_window_nonstandard` | bool | `True` for the 13 countries whose R&D 5-year change window is not `2018–2023` (11 shifted + `SAU`/`IDN` missing). |

## Scale & Physical-AI Track Columns (`abundance_countries_full.csv`)

| Column | Units | Source & Notes |
| --- | --- | --- |
| `electricity_generation_twh` | TWh | Latest total electricity generation (2025 for 42 countries, 2024 for 3). |
| `electricity_generation_added_5y_twh` | TWh | 5-year change `generation(latest) - generation(latest - 5)`; base year in `electricity_generation_added_5y_base_year`. |
| `manufacturing_value_added_const2015_usd` | constant 2015 US$ | `NV.IND.MANF.CD` deflated via World Bank USA GDP deflator (`NY.GDP.DEFL.ZS`, 2015 = 100). Primary Scale model input. Raw nominal `manufacturing_value_added_usd` also retained. |
| `high_tech_exports_const2015_usd` | constant 2015 US$ | `TX.VAL.TECH.CD` deflated via World Bank USA GDP deflator (`NY.GDP.DEFL.ZS`, 2015 = 100). Primary Scale model input. Raw nominal `high_tech_exports_usd` also retained. |
| `rd_capital_usd_ppp` | current international $ | `rd_expenditure_pct_gdp / 100 × NY.GDP.MKTP.PP.CD` (same year as R&D observation). |
| `global_ai_index_2026` | 0–100 | Global AI Index 2026 overall score (1/45 missing: `NZL`, KNN-imputed). |

## Known Proxy Caveats

- `mineral_rents_pct_gdp`: 20/45 zeros; measures domestic extraction rents (% GDP), not critical-mineral refining or supply-chain access.
- `high_tech_exports_pct_manufactured`: Inflated by entrepôt/re-export hubs (`SGP`, `IRL`).
- `tertiary_enrollment_gross_pct`: Gross enrolment ratio; legitimately exceeds `100%` (`GRC` 165.4%, `TUR` 112.7%, etc.).

## Timeline Companion Table (`data/abundance_timeline_4pillar_index.csv`)

| Column | Type | Meaning |
| --- | --- | --- |
| `iso3`, `country`, `year` | string, string, Int64 | 945 rows (45 countries × 21 years, 2015–2035). |
| `composite`, `pillar1_*`..`pillar4_*` | float | Evaluated on the **fixed 2025 reference scale** (so historical years can fall outside `[0, 100]`, e.g., `IND` −58.70 in 2015 Pillar 1, `NOR` 106.54 in 2020 Pillar 4; 2025 reference year is strictly within `[0, 100]`). Pillar columns are blank for 2026–2035 projected rows. |
| `n_carried_forward`, `n_missing_imputed` | Int64 | Count of features carried forward (≤3-year lag; unlimited for 5-year UNDP schooling) or KNN-imputed in that country-year. |
| `heavy_carry_forward_flag` | bool | `True` when `n_carried_forward >= 8` (49 rows, including `USA` 2025 with 11). |
| `yoy_jump_ge8_flag` | bool | `True` when any pillar or composite has `\|Δ\| >= 8` YoY (32 pillar rows; 0 in `composite`). |
| `kind` | string | `historical` (2015–2025) or `projected` (2026–2035 OLS trend). |

## External IFR Table (`data/external/ifr_robot_density_2025.csv`)

Columns: `country_ifr_label`, `iso3`, `robot_density_2025`, `data_year` (`2025`), `report_edition` (`"IFR World Robotics 2026"`), `is_joint_reported` (`True` for `BEL` and `LUX`), `joint_reporting_group` (`"BEL+LUX"` for `BEL`/`LUX`), and `note` (full source citation for all 25 rows).
