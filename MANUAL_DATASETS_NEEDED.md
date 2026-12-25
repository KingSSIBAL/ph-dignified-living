# Manual Datasets Needed (Blocked / Restricted Portals)

All 17 active feeds run in Stage 01 (`01_fetch_and_benchmarks.py`, ledger: `data/fetched/e1_external_fetch_status.csv`, 18 active `OK`/`OK_LOCAL` rows + 4 `MANUAL` rows):
- 13 live Tier-1 open data feeds (`OK`): PSA OpenSTAT `PO_2024`, `OWS 2024`, `PNHA`, `CMRPI`; HDX `cod-ab-phl`, Meta `RWI`, `Project CCHAIN`, `EM-DAT` PHL; NOAA `IBTrACS` (531 storms); HuggingFace `BIR Zonal Values`; World Bank `PIP` + FAO/WB `CoHD`; WHO/UNICEF JMP WASH & Nutrition (WB WDI API); Sakay `GTFS` NCR.
- 4 official agency downloads ingested locally (`OK_LOCAL` from `D:\Depdev\`):
  1. MWSS-RO Signed Water Tariffs (`mwss_ro_tariffs`, 8 PDFs, CY 2023-2026) -> `e1_mwss_ro_water_tariffs_2023_2026.csv` (NCR 15 m3 avg: 2025 = PHP 449.77 / PHP 29.98/m3, 2026 = PHP 476.79 / PHP 31.79/m3)
  2. LTFRB Official Fare Guides (`ltfrb_fare_matrices`, 8 official PDFs, 2025 & Sept 28, 2026) -> `e1_ltfrb_fare_matrices_2025_2026.csv` (8 commuter modes, 20% RA 11314 student/PWD discounts)
  3. BSP Residential Real Estate Price Index (`bsp_rrepi`, `rrepi.xls` + Technical Notes) -> `e1_bsp_rrepi_2016_2024.csv` (667 rows: 2016-2024 annual & quarterly; 2021->2024 NCR `+18.8%`, AONCR `+22.6%`)
  4. DHS Program NDHS 2022 (`ndhs_2022` & `ndhs_2022_spatial`, HR/PR/IR recodes + `PHGE81FL`/`PHGC81FL` GPS/GIS) -> `e1_ndhs_2022_regional_indicators.csv` (420 weighted aggregate rows) and `e1_ndhs_2022_spatial_112dom.csv` (118 atomic domains, zero coordinates/IDs; 2-10 km DHS displacement caveat; raw files stay outside the repo; no anthropometry or anemia biomarkers in the 2022 round)

Only 1 optional open/WAF tracker and 3 restricted or optional microdata items remain (`status = MANUAL`). The pipeline does not bypass HTTP 403/WAF or login gates.

## A. Remaining Open / Optional Items (`e1_external_fetch_status.csv`, 4 Items)

| # | Dataset ID | Working Official Link | Status / Barrier | Drop-In Path (`data/manual/`) | Current v2.0 Fallback | Exact Pipeline Upgrade Unlocked |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `erc_ec_tariffs` | [PRESYO-PH (ICSC)](https://presyo.icsc.ngo/) · [DOE PH](https://doe.gov.ph/) | ERC lacks a single downloadable 121-EC sheet (HTTP 403 / eFOI); use **PRESYO-PH** open tracker | `data/manual/erc_ec_rates_2025.csv` | Regional Meralco / EC composite benchmarks in `d1_regional_utility_tariffs_2025.csv` | Utility-by-utility monthly kWh residential tariff comparison across on-grid & off-grid ECs |
| 2 | `hecs_2023` | [PSA PSADA Portal](https://psa.gov.ph/psada) | PSADA microdata request required | `data/manual/hecs_2023/` | FIES 2023 Vol. 2 fuel flags + regional DOE LPG + Mastrucci cooling add-on | Direct appliance-level kWh load, cooling/AC ownership & cooking energy transition audit |
| 3 | `cph_2020_cbms_2024` | [PSA CBMS Portal](https://cbms.psa.gov.ph) | PSADA license required (optional) | `data/manual/cbms_2024/` | Stage 01 automates PSA OpenSTAT `PO_2024` (116 domains) + Meta RWI + BIR zonal values | City/municipality & barangay-level SAE downscaling beyond 112 atomic provinces/HUCs |
| 4 | `fnri_nns_2023` | [DOST-FNRI Main Portal](https://fnri.dost.gov.ph/) | `eNutrition` portal currently returns HTTP 500 / blocked; formal request via DOST-FNRI or [eFOI](https://www.foi.gov.ph/) | `data/manual/fnri_nns_2023/` | PDRI-2018 linear-program palatable diet + RA 8976 fortification + live WB nutrition series | Observed micronutrient intake deficiencies, anemia & actual food-cost validation |

## B. Already Covered / Removed

- MWSS-RO Water Tariffs (`mwss_ro_tariffs`): ingested locally (`OK_LOCAL`).
- LTFRB Official Fare Matrices (`ltfrb_fare_matrices`): ingested locally (`OK_LOCAL`).
- BSP RREPI (`bsp_rrepi`): ingested locally (`OK_LOCAL`).
- DHS NDHS 2022 (`ndhs_2022`, `ndhs_2022_spatial`): ingested locally (`OK_LOCAL`); WASH/housing/energy cross-check vs APIS (`d2_ndhs_apis_crosscheck.csv`), health access (`d5_ndhs_health_access.csv`), and 112-domain spatial SAE covariates + validation (`e1_ndhs_2022_spatial_112dom.csv`, `d7_ndhs_spatial_sae_validation.csv`).
- ILOSTAT Bulk (`ilostat_bulk`): removed as redundant. ILOSTAT PHL derives from PSA LFS, which is already ingested directly via FIES-LFS 2023/2025 and OpenSTAT OWS 2024.
- WHO/UNICEF JMP WASH (`jmp_wash`): automated live (`OK`). 14 official indicators (2015-2024) via World Bank WDI API (`e1_wb_jmp_wash_nutrition_phl.csv`). Optional Excel country workbooks live at [JMP Philippines Country Profile](https://washdata.org/countries/philippines) and [JMP Downloads](https://washdata.org/data/downloads).

## C. Supplementary Philippine Portals (Optional Future Additions)

| # | Portal / Dataset | Official Link | Access Note | Drop-In Path (`data/manual/`) | Exact Pipeline Upgrade Unlocked |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 6 | Meralco Monthly Rate Schedule | [Meralco Rates](https://company.meralco.com.ph/news-and-advisories/rates-archives) | WAF / dynamic archive PDFs | `data/manual/meralco_rates_2025_2026.csv` | Monthly NCR/CALABARZON/Central Luzon lifeline (<=100 kWh) & 140 kWh exact billing |
| 7 | NEA Electric Cooperative Rates | [National Electrification Administration](https://www.nea.gov.ph/) | WAF / periodic PDFs | `data/manual/nea_ec_rates_2025.pdf` | Off-Meralco rural EC residential rates for Visayas/Mindanao/CAR provinces |
| 8 | DICT NICTHS 2024/2025 | [DICT Philippines](https://dict.gov.ph/) | Portal report / request | `data/manual/dict_nicths.pdf` | Provincial broadband/mobile affordability & digital-divide covariate for Pillar 7 |
| 9 | FIES 2025 Vol. 2 / APIS 2024 / NTTA | [PSA PSADA Catalog](https://psa.gov.ph/psada) | Not yet publicly released / PSADA request | `data/manual/psada_future/` | Replaces 2023 Vol. 2 granular shares, updates APIS post-RA 12000 (NIR), & replaces 70/30 NTTA unpaid-care split |
| 10 | PhilHealth Claims & Case-Rate Stats | [PhilHealth Stats](https://www.philhealth.gov.ph/about_us/statsncharts/) | Dynamic PDFs / annual reports | `data/manual/philhealth_stats_2025.pdf` | Calibrates Lever 2 OOP-cap fiscal cost & inpatient ZBB substitution rates |
| 11 | DSWD 4Ps / Listahanan 3 Summaries | [DSWD Official Portal](https://www.dswd.gov.ph/) | Periodic bulletins / FOIA request | `data/manual/dswd_4ps_summary.csv` | Validates Lever 7 targeting exclusion/inclusion errors & PWD grant overlap |
| 12 | EM-DAT Full Event-Level Geo-Database | [EM-DAT Public Registration](https://public.emdat.be/) | Free registration | `data/manual/emdat_full_phl.xlsx` | Supplements HDX country summary with exact sub-national flood/earthquake loss histories |
