# Manual Datasets Needed (Blocked / Restricted Portals)

All active feeds run in Stage 01 (`01_fetch_and_benchmarks.py`, ledger: `data/fetched/e1_external_fetch_status.csv`, 21 active `OK`/`OK_LOCAL` rows + 4 `MANUAL` rows = 25 rows):
- 13 live Tier-1 open data feeds (`OK`): PSA OpenSTAT `PO_2024`, `OWS 2024`, `PNHA`, `CMRPI`; HDX `cod-ab-phl`, Meta `RWI`, `Project CCHAIN`, `EM-DAT` PHL; NOAA `IBTrACS` (531 storms); HuggingFace `BIR Zonal Values`; World Bank `PIP` + FAO/WB `CoHD`; WHO/UNICEF JMP WASH & Nutrition (WB WDI API); Sakay `GTFS` NCR.

Local official agency sources ingested (7 sources, `8 OK_LOCAL` rows from `<LOCAL_DATA_DIR>` and git-ignored cache):

- MWSS-RO Signed Water Tariffs (`mwss_ro_tariffs`, 8 PDFs, CY 2023-2026) -> `e1_mwss_ro_water_tariffs_2023_2026.csv` (NCR 15 m3 avg: 2025 = PHP 449.77 / PHP 29.98/m3, 2026 = PHP 476.79 / PHP 31.79/m3)
- LTFRB Official Fare Guides (`ltfrb_fare_matrices`, 8 official PDFs, 2025 & Sept 28, 2026) -> `e1_ltfrb_fare_matrices_2025_2026.csv` (8 commuter modes, 20% RA 11314 student/PWD discounts)
- BSP Residential Real Estate Price Index (`bsp_rrepi`, `rrepi.xls` + Technical Notes) -> `e1_bsp_rrepi_2016_2024.csv` (667 rows: 2016-2024 annual & quarterly; 2021->2024 NCR `+18.8%`, AONCR `+22.6%`)
- DHS Program NDHS 2022 (`ndhs_2022` & `ndhs_2022_spatial`, HR/PR/IR recodes + `PHGE81FL`/`PHGC81FL` GPS/GIS) -> `e1_ndhs_2022_regional_indicators.csv` (420 weighted aggregate rows) and `e1_ndhs_2022_spatial_112dom.csv` (118 atomic domains, zero coordinates/IDs; 2-10 km DHS displacement caveat; raw files stay outside the repo; no anthropometry or anemia biomarkers in the 2022 round)
- Meralco Monthly Rates Archive (`meralco_rates`, 60 mos / 180 PDFs cached in git-ignored `data/external_cache/meralco_rates_2022_2026/`, 2022-2026) -> `e1_meralco_rates_2022_2026.csv` (2025 150 kWh NL avg = PHP 12.74/kWh, 200 kWh = PHP 12.70/kWh; 2026 avg 200 kWh = PHP 14.47/kWh, Dec 2026 = PHP 15.59/kWh; Apr-Dec 2026 0-50 kWh lifeline = PHP 0)
- NEA 2024 & 2025 Annual Reports (`nea_ec_reports`, 2 PDFs covering 121 ECs) -> `e1_nea_ec_2024_2025.csv` (18 rows: 17 off-NCR regions + PH total; 17.08M / 18.67M served = 91.51%, 1.58M unserved; Dec 2025 sys rate PHP 10.03/kWh, res implied 10.10 pre-VAT / ~11.62 incl. ~11.4% eff. VAT + 0.37 UC/FiT-All)
- PhilHealth Stats & Charts (`philhealth_stats`, 5 PDFs, CY 2022 - 2026 1H) -> `e1_philhealth_stats_2022_2026.csv` (CY 2025: 108.15M registered = 95.0%, PHP 323.56B benefit expense, PHP 289.27B claims [61.1% private], GAMOT PHP 0.051B [0.016%], govt hospital NBB compliance 91%; `2026_1H` flags `claims_months=6` vs `fs_months=3`)

Only 1 optional open/WAF tracker and 3 restricted or optional microdata items remain (`status = MANUAL`). The pipeline does not bypass HTTP 403/WAF or login gates.

## A. Remaining Open / Optional Items (`e1_external_fetch_status.csv`, 4 Items)

| # | Dataset ID | Working Official Link | Status / Barrier | Drop-In Path (`data/manual/`) | Current v2.0 Fallback | Exact Pipeline Upgrade Unlocked |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | `erc_ec_tariffs` | [PRESYO-PH (ICSC)](https://presyo.icsc.ngo/) · [DOE PH](https://doe.gov.ph/) | NEA 2024-2025 regional EC reports ingested (`nea_ec_reports`); ERC lacks a single downloadable 121-EC monthly sheet (HTTP 403 / eFOI); use **PRESYO-PH** open tracker | `data/manual/erc_ec_rates_2025.csv` | Regional Meralco / EC composite benchmarks in `d1_regional_utility_tariffs_2025.csv` + `e1_nea_ec_2024_2025.csv` | Utility-by-utility monthly kWh residential tariff comparison across on-grid & off-grid ECs |
| 2 | `hecs_2023` | [PSA PSADA Portal](https://psa.gov.ph/psada) | PSADA microdata request required | `data/manual/hecs_2023/` | FIES 2023 Vol. 2 fuel flags + regional DOE LPG + Mastrucci cooling add-on | Direct appliance-level kWh load, cooling/AC ownership & cooking energy transition audit |
| 3 | `cph_2020_cbms_2024` | [PSA CBMS Portal](https://cbms.psa.gov.ph) | PSADA license required (optional) | `data/manual/cbms_2024/` | Stage 01 automates PSA OpenSTAT `PO_2024` (116 domains) + Meta RWI + BIR zonal values | City/municipality & barangay-level SAE downscaling beyond 112 atomic provinces/HUCs |
| 4 | `fnri_nns_2023` | [DOST-FNRI Main Portal](https://fnri.dost.gov.ph/) | `eNutrition` portal currently returns HTTP 500 / blocked; formal request via DOST-FNRI or [eFOI](https://www.foi.gov.ph/) | `data/manual/fnri_nns_2023/` | PDRI-2018 linear-program palatable diet + RA 8976 fortification + live WB nutrition series | Observed micronutrient intake deficiencies, anemia & actual food-cost validation |

## B. Already Covered / Removed

- MWSS-RO Water Tariffs (`mwss_ro_tariffs`): ingested locally (`OK_LOCAL`).
- LTFRB Official Fare Matrices (`ltfrb_fare_matrices`): ingested locally (`OK_LOCAL`).
- BSP RREPI (`bsp_rrepi`): ingested locally (`OK_LOCAL`).
- DHS NDHS 2022 (`ndhs_2022`, `ndhs_2022_spatial`): ingested locally (`OK_LOCAL`); WASH/housing/energy cross-check vs APIS (`d2_ndhs_apis_crosscheck.csv`), health access (`d5_ndhs_health_access.csv`), and 112-domain spatial SAE covariates + validation (`e1_ndhs_2022_spatial_112dom.csv`, `d7_ndhs_spatial_sae_validation.csv`).
- Meralco Monthly Rate Schedule (`meralco_rates`): ingested locally (`OK_LOCAL`, 60 mos / 180 PDFs, 2022-2026); validates NCR P3 electricity, 2026 surge microsim sensitivity (`d7_2026_col_crisis_microsim.csv`), and Apr-Dec 2026 0-50 kWh lifeline zero-bill policy.
- NEA Electric Cooperative Reports (`nea_ec_reports`): ingested locally (`OK_LOCAL`, 2024 & 2025 Annual Reports covering 121 ECs); cross-checked against APIS/NDHS electrification (`d2_nea_electrification_crosscheck.csv`) and MIMAROPA/national tariffs (`d3_external_benchmark_validation.csv`).
- PhilHealth Stats & Charts (`philhealth_stats`): ingested locally (`OK_LOCAL`, 5 PDFs, 2022-2026 1H); reconciled against FIES Vol. 2 OOP medicines, PNHA, NDHS/APIS coverage, and Lever 2 calibration (`d5_philhealth_claims_oop_audit.csv`, `d7_policy_counterfactuals.csv`).
- ILOSTAT Bulk (`ilostat_bulk`): removed as redundant. ILOSTAT PHL derives from PSA LFS, which is already ingested directly via FIES-LFS 2023/2025 and OpenSTAT OWS 2024.
- WHO/UNICEF JMP WASH (`jmp_wash`): automated live (`OK`). 14 official indicators (2015-2024) via World Bank WDI API (`e1_wb_jmp_wash_nutrition_phl.csv`). Optional Excel country workbooks live at [JMP Philippines Country Profile](https://washdata.org/countries/philippines) and [JMP Downloads](https://washdata.org/data/downloads).

## C. Supplementary Philippine Portals (Optional Future Additions)

| # | Portal / Dataset | Official Link | Access Note | Drop-In Path (`data/manual/`) | Exact Pipeline Upgrade Unlocked |
| :--- | :--- | :--- | :--- | :--- | :--- |
| 1 | DICT NICTHS 2024/2025 | [DICT Philippines](https://dict.gov.ph/) | Portal report / request | `data/manual/dict_nicths.pdf` | Provincial broadband/mobile affordability & digital-divide covariate for Pillar 7 |
| 2 | FIES 2025 Vol. 2 / APIS 2024 / NTTA | [PSA PSADA Catalog](https://psa.gov.ph/psada) | Not yet publicly released / PSADA request | `data/manual/psada_future/` | Replaces 2023 Vol. 2 granular shares, updates APIS post-RA 12000 (NIR), & replaces 70/30 NTTA unpaid-care split |
| 3 | DSWD 4Ps / Listahanan 3 Summaries | [DSWD Official Portal](https://www.dswd.gov.ph/) | Periodic bulletins / FOIA request | `data/manual/dswd_4ps_summary.csv` | Validates Lever 7 targeting exclusion/inclusion errors & PWD grant overlap |
| 4 | EM-DAT Full Event-Level Geo-Database | [EM-DAT Public Registration](https://public.emdat.be/) | Free registration | `data/manual/emdat_full_phl.xlsx` | Supplements HDX country summary with exact sub-national flood/earthquake loss histories |
