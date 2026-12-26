# Data sources

All values were downloaded or snapshotted on 26 December 2026 (IST). No country value in
`data/abundance_countries.csv` was estimated by hand. Missing values are left blank in the CSV
and imputed only inside the modelling pipelines (KNN imputation, k = 5), after log transforms.

Sample: 45 economies. Taiwan is excluded because the World Bank WDI and WGI APIs do not publish
Taiwan data for R&D, researchers, governance, GDP per capita or labour productivity, so its row
would be mostly missing and not comparable.

For each World Bank / OWID indicator the dataset stores the latest non-missing observation for
that country, plus a `*_year` column giving the year of that observation.

| Column | Pillar | Definition | Source | Year(s) used |
| --- | --- | --- | --- | --- |
| global_ai_index_2026 | AI & compute | Overall score, 0–100 | Global AI Index 2026, https://globalaiindex.org/rankings/ (edition "synthesis current as of 10 August 2026"). The site returns HTTP 403 to curl, so the published table was captured with a browser-grade fetch and stored verbatim in `data/external/global_ai_index_2026.csv` (190 governments). | 2026 |
| rd_expenditure_pct_gdp | AI & compute | R&D expenditure, % of GDP | World Bank WDI `GB.XPD.RSDV.GD.ZS`, https://api.worldbank.org/v2/country/all/indicator/GB.XPD.RSDV.GD.ZS | latest 2020–2024 |
| researchers_per_million | AI & compute | Researchers in R&D per million people | World Bank WDI `SP.POP.SCIE.RD.P6` | latest 2010–2024 (Australia 2010, Brazil 2014, UK 2017; Israel missing) |
| high_tech_exports_pct_manufactured | AI & compute | High-technology exports, % of manufactured exports | World Bank WDI `TX.VAL.TECH.MF.ZS` | latest 2023–2025 |
| scientific_articles_per_million | AI & compute | Scientific and technical journal articles (`IP.JRN.ARTC.SC`) divided by population (`SP.POP.TOTL`) × 1e6, same year | World Bank WDI | 2023 |
| robot_density_per_10k | Robotics | Industrial robots per 10,000 manufacturing employees, 2025 | IFR World Robotics 2026 chart "Robot density in the manufacturing industry 2025", https://ifr.org/downloads/press_docs/Teaser_Robot_Density.jpg (press release 12 Nov 2026, https://ifr.org/ifr-press-releases/news/robot-density-highest-in-south-korea-singapore-and-germany). Values transcribed into `data/external/ifr_robot_density_2025.csv`. Belgium and Luxembourg are reported jointly by IFR (215) and that joint value is used for both. Additional 2025 IFR figures: Mexico 64 (IFR press release), United Kingdom 106 (Drives & Controls, 24 Nov 2026, source IFR, https://drivesncontrols.com/uk-industrial-robots-sales-slump-as-do-the-number-of-robots-in-use/), Poland 86 (zrobotyzowany.pl, 16 Dec 2026, source IFR). | 2025 |
| low_carbon_electricity_share_pct | Clean energy | Low-carbon (renewables + nuclear) share of electricity generation, % | Our World in Data, https://ourworldindata.org/grapher/share-electricity-low-carbon.csv (Ember / Energy Institute) | latest 2024–2025 |
| electricity_demand_kwh_per_capita | Clean energy / abundant energy | Electricity demand per capita, kWh | Our World in Data, https://ourworldindata.org/grapher/per-capita-electricity-demand.csv | latest 2024–2025 |
| gdp_per_capita_ppp | Economy & institutions | GDP per capita, PPP, constant 2021 international $ | World Bank WDI `NY.GDP.PCAP.PP.KD` | 2025 |
| internet_users_pct | Infrastructure | Individuals using the internet, % of population | World Bank WDI `IT.NET.USER.ZS` | latest 2024–2025 |
| fixed_broadband_per_100 | Infrastructure | Fixed broadband subscriptions per 100 people | World Bank WDI `IT.NET.BBND.P2` | latest 2023–2025 |
| gov_effectiveness_wgi | Institutions | Government Effectiveness estimate (approx. −2.5 to +2.5) | World Bank Worldwide Governance Indicators `GOV_WGI_GE.EST` (source=3) | 2025 |
| regulatory_quality_wgi | Institutions | Regulatory Quality estimate | World Bank WGI `GOV_WGI_RQ.EST` (source=3) | 2025 |
| labor_productivity_gdp_per_worker | Model B target only | GDP per person employed, constant 2021 PPP $ | World Bank WDI `SL.GDP.PCAP.EM.KD` | 2025 |
| lowcarbon_kwh_pc_5y_cagr_pct | Momentum (descriptive) | 5-year CAGR of low-carbon electricity per capita = demand per capita × low-carbon share | Derived from the two OWID series above | latest year vs 5 years earlier |
| labor_productivity_5y_cagr_pct | Momentum (descriptive) | 5-year CAGR of GDP per person employed | Derived from `SL.GDP.PCAP.EM.KD` | 2020–2025 |
| rd_pct_gdp_change | Momentum (descriptive) | Change in R&D % GDP over about 5 years | Derived from `GB.XPD.RSDV.GD.ZS` | latest vs ≥5 years earlier |

## Not included

- WEF Energy Transition Index 2026: the WEF pages fetched during this run give ranks for only a
  few countries and no complete score table (the WEF site also returned HTTP 403 to curl), so ETI
  scores were not used. Clean-energy readiness is represented by the OWID low-carbon electricity share.
- Epoch AI compute and Stanford AI Index private-investment figures were not available as a
  complete, verifiable country table during this run, so they were not used. AI capacity is
  represented by the Global AI Index 2026 plus World Bank R&D indicators.

## Missingness (45 countries)

| Feature | Missing | Rate |
| --- | --- | --- |
| robot_density_per_10k | 21 | 46.7% |
| global_ai_index_2026 (New Zealand) | 1 | 2.2% |
| researchers_per_million (Israel) | 1 | 2.2% |
| all other model features and the target | 0 | 0% |

Robot density is missing for countries that IFR's published 2025 chart and press material do not
report: Norway, Australia, Israel, UAE, Saudi Arabia, India, Spain, Ireland, Brazil, Malaysia,
Estonia, Portugal, New Zealand, Thailand, Türkiye, Indonesia, South Africa, Chile, Qatar, Vietnam,
Greece. Because this missingness is large, `src/train_models.py` reports two sensitivity checks:
PCA without robot density, and PCA with median instead of KNN imputation.

## Scale & Physical-AI track

Snapshots saved under `raw/scale_physical_ai/` on 26 December 2026 (IST).

| Indicator | Source | Snapshot |
| --- | --- | --- |
| Total electricity generation (TWh) | Our World in Data, electricity generation (Ember), https://ourworldindata.org/grapher/electricity-generation.csv | `raw/scale_physical_ai/owid_electricity-generation.csv` (copy of the snapshot already used in this project) |
| Manufacturing, value added (current US$) | World Bank NV.IND.MANF.CD, https://api.worldbank.org/v2/country/all/indicator/NV.IND.MANF.CD (API last updated 2026-12-16) | `raw/scale_physical_ai/NV.IND.MANF.CD.json` |
| High-technology exports (current US$) | World Bank TX.VAL.TECH.CD, https://api.worldbank.org/v2/country/all/indicator/TX.VAL.TECH.CD (API last updated 2026-12-16) | `raw/scale_physical_ai/TX.VAL.TECH.CD.json` |
| GDP, PPP (current international $) | World Bank NY.GDP.MKTP.PP.CD, https://api.worldbank.org/v2/country/all/indicator/NY.GDP.MKTP.PP.CD (API last updated 2026-12-16) | `raw/scale_physical_ai/NY.GDP.MKTP.PP.CD.json` |
| Global AI Index 2026 | existing input, `data/external/global_ai_index_2026.csv` | unchanged |
