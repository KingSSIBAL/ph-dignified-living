# Data Provenance and Redistribution Policy

## Excluded Microdata (PSA PSADA Compliance)

Raw household and individual microdata from the 2021, 2023, and 2025 Family Income and Expenditure Survey (FIES Vol. 1 & Vol. 2), 2023 and 2025 Merged FIES-Labor Force Survey (FIES-LFS), and 2019, 2020, and 2022 Annual Poverty Indicators Survey (APIS) are excluded from version control under the Philippine Statistics Authority (PSA) PSADA Public Use File Terms of Use.

To replicate microdata stages (`02` through `07`) locally, request PUFs from:
- PSA PSADA Portal: https://psada.psa.gov.ph/

Only non-identifying, aggregated summary CSVs (`data/fetched/d1_*.csv` through `data/fetched/d7_*.csv`, `data/fetched/d4b_*.csv`, `data/fetched/d6b_*.csv`, `data/fetched/e1_*.csv`, `data/fetched/verified_dois.csv`, and small public benchmark tables) are committed. Large raw caches (`cpi_all_income.csv`, `cpi_bottom30.csv`, `retail_prices_agri.parquet`, `psa_2025_poverty.xlsx`), downloaded external raw files (`data/external_cache/`), and manually placed downloads (`data/manual/`) are ignored via `.gitignore`.

## Non-Bypass Compliance (WAF / Login / PSADA Portals)

The pipeline does not bypass HTTP 403/WAF blocks, use anti-bot workarounds, or access gated portals without authorization (`ro.mwss.gov.ph`, `www.erc.gov.ph`, `ltfrb.gov.ph`, `www.bsp.gov.ph`, DHS Program, PSA PSADA, CBMS, or DOST-FNRI). `scrape_meralco_rates.py` downloads Meralco's public, unauthenticated HTTP-200 rates archive PDFs using a transparent research User-Agent and writes raw outputs only to git-ignored folders (`data/external_cache/meralco_rates_2022_2026/` and `data/fetched/meralco_rates_2022_2026/`). Blocked or registration-gated datasets are listed in [MANUAL_DATASETS_NEEDED.md](MANUAL_DATASETS_NEEDED.md) and logged with `status=MANUAL` in `data/fetched/e1_external_fetch_status.csv`.

## Live Automated Tier-1 External Feeds (Stage 01, v2.0)

- **PSA OpenSTAT PXWeb API:** `PO_2024` Census (1,531 rows, 116 atomic domain matches across Tables 019/020/022/024), `OWS 2024` regional & industry wage rates (37 rows), `PNHA` 2014-2024 health financing schemes (8 rows), `CMRPI` NCR construction materials (8 rows).
- **Humanitarian Data Exchange (HDX):** `cod-ab-phl` ADM2/ADM3 boundaries (122 rows; `0.88 MB` simplified GeoJSON + `kNN-4 W` in `data/external_cache/`), Meta `Relative Wealth Index` (39,782/40,824 tiles mapped to 119 domains), `Project CCHAIN` (NOAH/VIIRS/Ookla/DOH for 12 cities, 10.7% of 112), `EM-DAT` PHL country profile summary (136 rows).
- **NOAA IBTrACS v04r01 (via HDX):** 1995-2025 Western North Pacific cyclone tracks (`531` unique storms, 150 km domain buffer across 122 centroids).
- **HuggingFace `bettergovph/bir-zonal-values`:** `entries_in_force.parquet` (179,013 residential entries aggregated to 116 atomic domains).
- **World Bank PIP, FAO/WB Source 88 CoHD & WDI JMP WASH/Nutrition APIs:** Philippine international poverty benchmarks (`$3.00`/`$4.20`/`$8.30`, SPL), Cost of a Healthy Diet series (23 rows), and 14 official WHO/UNICEF JMP WASH & nutrition indicators (`2015-2024`, `e1_wb_jmp_wash_nutrition_phl.csv`).
- **Sakay.ph GTFS (`sakayph/gtfs`):** NCR transit summary (`1,717` routes, `4,858` stops).
- **7 Official Agency Sources Ingested Locally (`8 OK_LOCAL` Rows):** These local files include signed MWSS-RO CY 2023-2026 Manila Water & Maynilad tariff notices (`e1_mwss_ro_water_tariffs_2023_2026.csv`), 8 official LTFRB fare guide PDFs for 2025 & Sept 28, 2026 (`e1_ltfrb_fare_matrices_2025_2026.csv`), and BSP RREPI `rrepi.xls` 2016-2024 annual/quarterly indices (`e1_bsp_rrepi_2016_2024.csv`, 667 rows). They also cover DHS Program NDHS 2022 HR/PR/IR recodes (`e1_ndhs_2022_regional_indicators.csv`, weighted regional aggregates only) plus GPS/GIS cluster covariates (`PHGE81FL.dbf`, `PHGC81FL.csv`, aggregated to 118 atomic domains in `e1_ndhs_2022_spatial_112dom.csv`), the Meralco monthly rates archive (`e1_meralco_rates_2022_2026.csv`, 60 mos / 180 PDFs cached in git-ignored `data/external_cache/meralco_rates_2022_2026/`), NEA 2024 & 2025 Annual Reports (`e1_nea_ec_2024_2025.csv`, 121 ECs), and PhilHealth Stats & Charts 2022-2026 1H (`e1_philhealth_stats_2022_2026.csv`, 5 PDFs). NDHS use follows DHS Program registered-user terms: raw `.DTA`, `.dbf`, and covariate files stay outside the repo (`<LOCAL_DATA_DIR>` or the git-ignored `data/manual/ndhs_2022/`), only domain- and region-level aggregates are published (zero cluster IDs or coordinates), and DHS GPS points carry 2-10 km random displacement.

## Active Programmatic Inputs

- **PSA FIES Vol. 1 (2021, 2023, 2025):** `499,213` households; full COICOP expenditure divisions, actual rent (`ACTRENT`), rental value (`RENTVAL`), imputed rent (`IMPUTED_RENT`, `BIMPUTED_RENT`), income (`TOINC`), consumption (`TOTEX`), calibrated person weights (`MEM_RFACT`), and sampling design IDs (`RPROV`, `RPSU`).
- **PSA FIES Vol. 2 (2023):** `163,268` matched households; granular COICOP sub-items for actual rent, electricity, piped water, LPG vs. solid/biomass fuels, public transit modes, mobile/broadband communication, personal hygiene/menstrual care, and childcare services.
- **PSA Merged FIES-LFS (2025):** `170,916` households / `685,830` individuals; basic daily pay (`C25_PBASIC`), class of worker (`C23_PCLASS`), nature of employment (`C17_NATEM`), normal and total hours worked (`C18_PNWHRS`, `C28_THOURS`), PSOC/PSIC codes (`CC14_MAJOR_OCC`, `CC16_MAJOR_IND`), and Washington Group Short Set disability flags (`C47_SEEING` through `C52_UNDERSTAND`).
- **PSA APIS (2019, 2020, 2022):** `124,671` households (`39,315` + `41,839` + `43,517`); durable housing materials, floor area, tenure, WASH, electricity/appliances, digital connectivity, PhilHealth membership & utilization, disaster exposure, displacement, recovery, and coping, and 2022 `RTK` monthly income (`K5`).
- **Inherited Public Reference Tables (from `ph-poverty-audit`):** PSA OpenSTAT 2018-based CPI All-Income & Bottom-30% (`2021 Jan - 2026 Nov`), PSA `2025 Full Year Official Poverty Statistics` (`tab16`, `tab2a`), live 2025 DOE regional 11-kg LPG monitoring averages (`doe_regional_lpg_2025.csv`), DOLE-NWPC 2021-2025 regional non-agriculture daily minimum wages (`nwpc_regional_wages.csv`), PhilFCT/PDRI-2018 MILP regional food costs (`u3_regional_milp_affordability.csv`), and palatability Pareto ratios (`f3_palatability_pareto.csv`).
- **2025 Official Philippine Statutory & Regulatory Benchmarks (`d1_official_benchmarks_2025.csv`):**
  - SSS Jan 2025 schedule (RA 11199): 15% total (5% EE / 10% ER), MSC PHP 5,000-35,000.
  - PhilHealth 2025 schedule (RA 11223): 5.0% total (2.5% EE / 2.5% ER), floor PHP 10,000, ceiling PHP 100,000.
  - Pag-IBIG (HDMF Circular No. 460): 2% EE (>PHP 1,500), MFS cap PHP 10,000 (max PHP 200/mo EE).
  - TRAIN Personal Income Tax (RA 10963, 2023-2025+): PHP 250,000/yr exempt; 15% to 35% graduated brackets; PHP 90,000 13th-month exemption.
  - Meralco 2025 residential benchmark `PHP 12.75/kWh` (Stage 03 baseline; reconciled against 12-month 2025 Meralco archive 150 kWh non-lifeline average `PHP 12.74/kWh`, range `PHP 11.78-13.51/kWh`; 200 kWh average `PHP 12.70/kWh`).
  - LTFRB traditional/modern jeepney base fare (`PHP 13.00/15.00` in 2025; `PHP 14.00/17.00` effective September 28, 2026).
  - DHSUD-DEPDev JMC 2025-001 socialized housing price ceilings (`PHP 844,440-950,000` horizontal; `PHP 1,800,000` vertical + `PHP 200,000` NCR/HUC zonal).
- **Crossref DOI Verification Ledger (`data/fetched/verified_dois.csv`):** All academic DOIs verified HTTP 200 directly against `https://api.crossref.org/works/`.

## Privacy (RA 10173) & Licensing

- **Client-Side Privacy (RA 10173):** The interactive calculator (`docs/calculator.html`) runs 100% client-side in your browser with zero server calls, trackers, or cookies. Nothing you enter leaves your device, consistent with the Philippine Data Privacy Act of 2012 (RA 10173).
- **Licensing:** Repository code is released under the **MIT License**. Report prose, figures, and derived aggregated CSV summary tables in `data/fetched/` are released under **CC-BY-4.0**.
