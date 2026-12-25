# Verification & Audit Log (`bugs.md`)

All pipeline, schema, statistical, numerical, and documentation issues detected and resolved during build:

1. **DuckDB `FIES_PUF_2025_Volume1.CSV` String Coercion (`BinderException`):**
   - *Issue:* DuckDB auto-typed `TOINC` as `VARCHAR` when sampling the first 20k rows, raising `Cannot compare values of type VARCHAR and type INTEGER_LITERAL`.
   - *Fix:* All FIES, FIES Vol. 2, and FIES-LFS queries in `dls_io.py`, `03_bottom_up_dignified_basket.py`, `06_living_wage_and_archetypes.py`, and `07_sae_inflation_and_policy.py` read with `all_varchar=true` and wrap every numeric field in `TRY_CAST(TRIM(...) AS DOUBLE/INT)`.

2. **APIS 2022 `RTK - Other Relevant Information.CSV` Unquoted Commas:**
   - *Issue:* Free-text column `K8_OTHERS` contains unquoted commas (e.g., line 20751: `FOREX TRADING, REVIEW FOR BAR EXAM`), crashing strict CSV parsers (`Expected 28, Found 29`).
   - *Fix:* Implemented a dedicated line-by-line parser in `load_apis_2022_bundle()` anchoring columns `0..13` from the left (before `K8_OTHERS`) and `K10`/`K11` from the right tail, asserting exact match of `43,517` rows and `100%` valid `K5` monthly income.

3. **APIS 2019 & 2020 Housing/WASH Column Renaming:**
   - *Issue:* APIS 2019 uses `RTJ` (`JQ2`, `JQ3`, `JQ6`) and `RTK` (`WSQ1`, `WSQ11A`, `WSQ15`), while APIS 2020 uses `RTI` (`I2`, `I3`, `I7`) and `RTJ` (`WS1`, `WS11A`, `WS15`).
   - *Fix:* Updated `_build_trends_19_22()` in `02_apis_dls_deprivation.py` with exact wave-specific column names.

4. **DOE 2025 Regional LPG Column Name:**
   - *Issue:* `doe_regional_lpg_2025.csv` uses column `lpg_11kg_php_2025` (index 3), not index 2 (`doe_zone`).
   - *Fix:* Matched column explicitly by name in `01_fetch_and_benchmarks.py`.

5. **Pandas Series Ambiguous Truth Value in Stage 04 Lookup:**
   - *Issue:* `b_map.get((rg, u)) or b_map.get((rg, 1))` raised `ValueError: The truth value of a Series is ambiguous`.
   - *Fix:* Replaced with explicit `if rec is None:` checks in `04_living_standards_ladder.py`.

6. **Exact PSA `tab16` Replication Gate (Passed to `0.00 pp`):**
   - Verified `MEM_RFACT` poverty incidence in `04_living_standards_ladder.csv` matches `ph-poverty-audit` exactly:
     - 2021: `17.88%` (diff `-0.00 pp`) | Subsistence `5.83%`
     - 2023: `15.54%` (diff `-0.00 pp`) | Subsistence `4.29%`
     - 2025: `9.73%` (diff `+0.00 pp`) | Subsistence `2.02%`

7. **2025 Statutory Tax & Social Contribution Engine Parity:**
   - Verified `solve_gross_from_net_2025()` inverts `gross_to_net_2025()` to `< PHP 0.05` across PHP 12,000-150,000/mo (both 12-mo and 13th-mo schedules) plus floor/cap unit assertions for SSS (RA 11199), PhilHealth (RA 11223), Pag-IBIG (HDMF Circ. 460), and TRAIN (RA 10963).
   - Verified JavaScript mirror in `docs/calculator.html` against Python `dls_io.py` outputs.

8. **Anker NFNH Internal Consistency Check (Historical v1.0 Gate):**
   - Historical v1.0 baseline: bottom-up 10-pillar national 4-pax DLF (`PHP 21,896/mo`) vs. strict Anker NFNH benchmark (`PHP 20,741/mo`, divergence `+5.57%`). Current v2.0.1 after NCR/MWSS calibration: `PHP 21,808/mo` vs. `PHP 20,469/mo` (`+6.54%`, well within the `+/- 25%` gate).

9. **Washington Group PWD Extra-Cost Robustness:**
   - Composite non-health SoL (`WG-SS >= 3`, age-65+ controlled): `+2.19%` (`SE = 0.75`, `t = -2.95`).
   - Engel inverse food share: `+5.20%` (`SE = 1.39`, `t = -3.85`).
   - Working-age PWD only (`18-64`): `+4.60%` (`SE = 1.01`, `t = -4.65`).
   - Discretionary share proxy alone is noisy/null (`-0.84%`, `SE = 2.17`, `t = 0.38`) and transparently reported in `d6_disability_extra_cost.csv` and Figure 8.

10. **NCR Urban-Only Stratum & D3/D4 Weight Parity (Planner Review Fix):**
    - *Issue:* `03_bottom_up_dignified_basket.py` fell back to all NCR when `urb == 2` was empty, creating a phantom `NCR Rural` row and double-counting NCR's population (`13.86M`), while weighting by `pop_w` instead of `mem_w`.
    - *Fix:* Skipped empty strata (exact **35 real strata**, matching `d3_vol2_granular_nonfood.csv`) and switched `d3` weights to `mem_w`. Post-fix parity at v1.0: `d3` national 4-pax DLF (`PHP 21,553.40/mo`) vs. `d4` multiverse baseline (`PHP 21,553.41/mo`, diff `-PHP 0.01`); current v2.0.1 parity after Vol. 2/MWSS updates: `PHP 21,808/mo`.

11. **2-Digit PSOC `CC14_MAJOR_OCC` Grouping (Planner Review Fix):**
    - *Issue:* `FIES-LFS PUF 2025 Household Members.CSV` encodes `CC14_MAJOR_OCC` as 2-digit PSOC (`'01'..'96'`). Filtering `occ_major == 1..9` accidentally kept only Armed Forces codes (`'01'..'03'`) and dropped all 9 civilian occupation groups.
    - *Fix:* Grouped via `CAST(FLOOR(TRY_CAST(TRIM(CC14_MAJOR_OCC) AS INT) / 10) AS INT)` in `06_living_wage_and_archetypes.py`. `d6_wage_audit_by_sector_occ.csv` now contains all 10 major occupations (`Managers` through `Elementary Occupations` + `Armed Forces`).

12. **Elimination of Fortification Double-Counting & Rent+Util Alignment (Planner Review Fix):**
    - *Issue:* Baseline `dlf_yr` already incorporates RA 8976 fortified food, so subtracting an additional fortification saving pushed costs below the fortified floor. Lever 4 also capped `ACTRENT` alone instead of `cash_housing_util`.
    - *Fix:* Reframed Lever 1 as the **averted unfortified gap** (`Unfortified -> 90% RA 8976 fortified`: v1.0 `-9.13 pp` / `10.40M` persons; current v2.0.1 `-8.95 pp` / `10.19M` persons at `PHP 2.96B/yr`), aligned Lever 4 to cap `cash_housing_util = HOUSING_WATER - IMPUTED_RENT - BIMPUTED_RENT` at `30%` of cash income for B40 renters (`-0.02 pp`), and defined Lever 9 (`Integrated Dignity Package`) strictly as **Levers 2-7** (v1.0: `-5.17 pp`, `5.88M` lifted, `PHP 362.0B/yr`; current v2.0.1: `-3.56 pp`, `4.05M` lifted, `PHP 368.69B/yr`).

13. **Crossref DOI Verification (Historical v1.0 `10/10` -> Current v2.0.1 `41/41` HTTP 200):**
    - Fixed regex truncation of parenthesized Elsevier DOI `10.1016/0304-3878(92)90001-P` and replaced unresolvable SSRN DOI with Levy Institute WP PDF URL for Zacharias (2011). Expanded bibliography now verifies `41/41` DOIs HTTP 200 in `data/fetched/verified_dois.csv`.

## v2.0 Audit and Fixes

14. **Stage 01 NOAA IBTrACS Basin Filter (`0 storms` -> `531 storms`):**
    - *Issue:* HDX's `ibtracs_all_list_v04r01.csv` encodes `BASIN` as `'Western North Pacific'` (not `'WP'`) and contains a units header row (`degrees_north`, `kts`).
    - *Fix:* Changed filter in `01_fetch_and_benchmarks.py` to `TRIM(BASIN) IN ('WP', 'Western North Pacific')` with numeric `TRY_CAST` bounds. Result: `531` unique storms (1995-2025), mean `47.26` TC hits/30yr across `122` centroids (highest: Isabela `69.6`, Cagayan `65.5`, Batanes `60.5`).

15. **Stage 02 Mismatched Quotes (`SyntaxError`):**
    - *Issue:* Lines 393-394 of `02_apis_dls_deprivation.py` had `x["ib_tc']` and `x["ib_ty']`.
    - *Fix:* Corrected quotes to `x["ib_tc"]` and `x["ib_ty"]`. Verified exit 0 (`Bicol=2.83%`, `C.Visayas=2.55%`, national `2.36%`).

16. **Stage 04b Atkin/Hamilton Engel Audit Clipping Fix:**
    - *Issue:* Initial specification used `w_home = food_home / food` within truncated quintiles, confounded by post-COVID reopening, clipping all 5 quintiles at `-40.0%`.
    - *Fix:* Switched to total food budget share (`w_food = FOOD / TOTEX`) with a **pooled quadratic WLS** Engel curve, region FEs, and quintile-by-year shifts (reporting both `2021->2025` and clean post-COVID `2023->2025`). Verified monotone slopes (`-0.1243` Q1 to `-0.1468` Q5) and zero clipping (`21->25`: Q1 `+2.60%`, Q2 `+12.68%`, Q3 `+12.29%`, Q4 `+8.91%`, Q5 `+3.92%`).

17. **Stage 06 OWS Roman-Numeral Prefix-Match Bug:**
    - *Issue:* `name_to_rg` checked `gl.startswith(k)` in insertion order, causing `'REGION II'`, `'REGION III'`, `'REGION IV-A'` to match `'REGION I'` (4 duplicate rows for Ilocos, Bicol, N. Mindanao).
    - *Fix:* Sorted keys by descending length before prefix matching. Re-ran Stage 06; all 17 pre-NIR regions + Philippines match 1-to-1 in `d6_ows_anker_validation.csv`.

18. **Stage 06b LPW Children's Clothing Corner Solution:**
    - *Issue:* Omitting `TOTAL_3124` (infants' clothing) lowered positive child-clothing coverage to `38.6%`, and clamping raw necessity-sloped child 2SLS coefficients (`-0.000354`) collapsed Children `<15` share to `0.0003` (`98.4%` poor).
    - *Fix:* Added `TOTAL_3124` (`69.1%` non-zero coverage), switched to SAT-normalized predicted household shares at the weighted mean, and exported `lpw_2sls_slope_lnx` transparently. Verified `100.00%` Vol. 2 join (`163,268/163,268`), Men `0.447`, Women `0.357`, Children `0.196` (sum `1.000`, bootstrap SE `0.0012-0.0013`).

19. **Stage 07 Regional 2025->2026 Weights, Solo-Parent Lever 3 & Lever 8 MVPF Zero-NaN:**
    - Verified regional-weighted `2025->2026` DLS-CPI `+5.78%`, HH-specific microsimulation `+3.75 pp`, Spatial SAR FH SAE (`59/112` SEs cut, `rho=0.450`, `LORO R2=0.370`, `cal_slope=1.009`), and 0 NaNs in `d7_policy_mvpf_ranking.csv` and `d7_wdro_optimal_policy_portfolio.csv`.

20. **Stage 08 Figure 15 Label Truncation:**
    - *Issue:* `"9. Integrated Package (Levers 2-7)"` clipped to `"Levers 2-"` at `n[:32]`.
    - *Fix:* Expanded y-tick slice to `n[:38]` in `08_make_figures.py` and re-rendered all 16 PNGs (`185-796 KB`).

21. **Local Official Agency Data Integration (28 Downloaded Files, `13 live OK + 3 local OK = 16 OK, 0 ERR, 5 MANUAL`):**
    - *MWSS-RO CY 2023-2026 Signed Water Tariffs (8 PDFs):* Replaced ballpark NCR `PHP 55.00/m3` water rate with exact signed 15 m3 all-in average **`PHP 29.98/m3`** (`PHP 449.77/mo`; MWCI `PHP 407.81`, Maynilad `PHP 491.74`; CY 2026 `PHP 476.79`, `+6.01%`). Also calibrated C. Luzon (`34.00/m3`) and CALABARZON (`33.00/m3`). Net impact: National 4-pax DLF `PHP 21,867 -> PHP 21,808/mo`, `P0_DLF 38.73% -> 38.58%`, NCR water allocation `PHP 825 -> PHP 700.03/mo` (`0.90 * Vol. 2 empirical`).
    - *LTFRB Official Fare Guides (8 official PDFs across 8 commuter modes):* Corrected effective date of 2026 fare adjustments from indicative "March 2026" to exact **September 28, 2026** across 8 commuter modes (`10 km` Trad PUJ `PHP 23.75 -> 26.00`, `+9.47%`; Modern PUJ `PHP 28.25 -> 31.50`, `+11.50%`; PUB City Ord `PHP 24.25 -> 27.50`, Aircon `PHP 28.25 -> 33.00`).
    - *BSP RREPI (`rrepi.xls`, 667 rows):* Parsed annual & quarterly 2016-2024 bank-appraised new-home indices (`2021->2024` NCR `+18.8%`, AONCR `+22.6%`) and added external validation rows in `d3_external_benchmark_validation.csv` (7 checks at Entry #21; expanded to 8 checks in Entry #22).
    - *WHO/UNICEF JMP WASH & Nutrition:* Automated live via World Bank WDI API (`14` indicators, `127` rows, `2015-2024`), removed redundant ILOSTAT bulk entry, replaced broken `enutrition` (HTTP 500) with `fnri.dost.gov.ph`, and linked PRESYO-PH (`https://presyo.icsc.ngo/`).

22. **Full Downstream Wiring, Sept 2026 Statutory Shock, Automated Tests & CI (v2.0.1):**
    - Wired all 6 remaining `e1_*` feeds downstream: `d2_jmp_wash_calibration.csv` (APIS 2022 vs JMP 2022/2024), Sakay GTFS NCR in `d3_external_benchmark_validation.csv` (8 checks), `d5_external_housing_disaster_benchmarks.csv` (CMRPI + BSP RREPI + EM-DAT 2000-2026), `d7_cchain_12city_validation.csv` (9 matched cities; VIIRS NTL `r = -0.599`), and live fetch ledger table in `docs/data-policy.html`.
    - Modeled Post-Sept 28, 2026 Statutory Shock (`LTFRB +11.30%` + `MWSS-RO +6.01%`): `P0_DLF` rises to `42.62%` (`+4.04 pp` vs 2025, `+0.29 pp` / `+332.7k` persons beyond CPI projection) and added interactive toggle in `docs/calculator.html`.
    - Caught & fixed `dls_safe_water` / `dls_sanitation_hygiene` key names in Stage 02's JMP calibration helper and `philhealth_ee` / `pagibig_ee` keys in `tests/test_invariants.py`.
    - Added `tests/test_invariants.py` (**9/9 PASS**) and `.github/workflows/ci.yml`.

23. **Audit-Fixes Patch, DR-ATT PWD Severity & Full Refresh (v2.0.2):**
    - Applied modular audit-fixes patch splitting out `ph_tax_2025.py` (exact piecewise centavo inversion across SSS MSC and Pag-IBIG discontinuities), `stage01_external.py`, `stage01_manual.py`, `stage07_policy.py`, and `stage09_calculator.py`, plus `sql_ident`/`sql_path`/`atomic_path`, HTML XSS escaping and safe DOM rendering, and `py_compile` + expanded tests (`14/14 PASS`).
    - Fixed three issues surfaced during verification and refresh: (a) escaped `"\\u00b7"` in `stage09_calculator.py` so `document.createTextNode` renders a middle dot rather than literal `&#183;`; (b) restored dropped `rg` and removed redundant `* 12.0 * ((fs / 4.0) ** 0.73)` after `attach_basket_col(...)` in `06_living_wage_and_archetypes.py`; (c) upgraded treated-only `Moderate PWD` / `Severe PWD` subgroups in `06b_intrahousehold_dml_and_rif_wages.py` from pooled AIPW `phi` to a 5-fold PSU-grouped Doubly-Robust ATT vs. non-PWD controls (`+3.65%`, SE `0.90`; `+2.85%`, SE `0.79`).
    - Re-ran Stages `04`, `04b`, `06`, `06b`, `07`, `08`, and `09` against `<LOCAL_DATA_DIR>`: weighted `q40`/`q60` cutoffs updated Lever 5 (`-0.87 pp`), Lever 6 (`-1.21 pp`), and Lever 9 Package (`-3.91 pp`, `4.45M` lifted, `PHP 391.7B/yr`, `SW-MVPF=1.43`); consistent gross-bill Lever 8b MVPF is `0.871` (`SW-MVPF=0.871`); Theorem 4.2 WDRO LP at `PHP 150B` improves 2026 OOS deficit (`PHP 423.33B` vs. SAA `PHP 423.95B`); weighted DFL/KDE updated synthetic panel (`32.88%` chronic) and informal/formal median RIF gap (`15.8%` unexplained).

- **NDHS 2022 integration:** added `stage01_ndhs.py` (HR/PR/IR weighted regional aggregates + ADM1-bounded PIP spatial aggregation of `PHGE81FL`/`PHGC81FL` into `e1_ndhs_2022_spatial_112dom.csv`), `d2_ndhs_apis_crosscheck.csv`, `d5_ndhs_health_access.csv`, and `d7_ndhs_spatial_sae_validation.csv` (3 zero-error DHS GIS covariates in Stage 07 Spatial SAR FH); fixed Stage 01 `--skip-external-fetch` so local feeds refresh the ledger; raw DHS files (`PH*DT/`, `PH*FL/`, `PHGE*`, `PHGC*`) git-ignored. Note: NDHS 2022 has no anthropometry/anemia variables (all missing).

24. **Meralco (2022-2026), NEA (2024-2025) & PhilHealth (2022-2026 1H) Local Agency Feeds (`13 live OK + 8 OK_LOCAL = 21 OK, 0 ERR, 4 MANUAL`):**
    - Added `stage01_agencies.py` invoked from `stage01_manual.py`, emitting `e1_meralco_rates_2022_2026.csv` (60 mos / 180 PDFs cached in git-ignored `data/external_cache/meralco_rates_2022_2026/`), `e1_nea_ec_2024_2025.csv` (17 off-NCR regions + 121-EC total, verbatim p. 50/pp. 58-61 figures verified against PDF text), and `e1_philhealth_stats_2022_2026.csv` (5 PDFs parsed programmatically with kerning-space normalization and hard 2025 sum/total assertions; `2026_1H` flags Jan-Jun claims vs Jan-Mar FS split).
    - Wired downstream with zero drift to core 2025 DLF thresholds: `d2_nea_electrification_crosscheck.csv` (Stage 02), 4 new Meralco/NEA checks in `d3_external_benchmark_validation.csv` (Stage 03), `d5_philhealth_claims_oop_audit.csv` (Stage 05), Dec 2026 Meralco surge sensitivity in `d7_2026_col_crisis_microsim.csv` (Stage 07), Lever 2 official calibration note in `d7_policy_counterfactuals.csv` (`stage07_policy.py`), and 3 Table 3 diagnostic rows in `09_sync_report.py`.

25. **Independent Verifier & Auditor Fix Pass:**
    - Fixed pre-existing 1,000x unit bug in `stage09_summary.py` (`Takeaway 6`: `extra_persons_statutory_shock_k` rendered as `"333 extra people"` -> `_fmt_people(...)` = `"333k extra people"`).
    - Gitignored `data/fetched/meralco_rates_2022_2026/` (preventing 1.16 MB raw outputs and 180 local Windows paths from entering git); updated `scrape_meralco_rates.py` to use a transparent research User-Agent and repo-relative POSIX manifest paths.
    - Refined Stage 07 annualized Dec 2026 Meralco run-rate stress test to use empirical FIES Vol. 2 stratum electricity share of `HOUSING_WATER`, Meralco core franchise provinces (`NCR`, Bulacan, Cavite, Laguna, Rizal, Lucena City), and Jan-Nov 2026 YTD baseline matching CPI.
    - Typed `d3_external_benchmark_validation.csv` (`check_type`: `ours_vs_external` / `external_trend` / `external_context`), fixed BIR swap/ratio and Sakay GTFS cross-unit ratio, read off-NCR & MIMAROPA tariffs dynamically from `d1_regional_utility_tariffs_2025.csv`; refactored `d5_philhealth_claims_oop_audit.csv` to typed columns (`difference` / `difference_unit`, PNHA 2024 `PHP 615.16B` / `42.7%`, `None` guards); hardened `stage01_agencies.py` (`claims_months`/`fs_months`, `ifm_expense_php_b`, `~11.4%` eff. VAT + `0.37` UC/FiT-All, partial-CSV guards); polished Table 3 (`PHP 5.6M`, `vs 2025 avg`), header kicker, `MANUAL_DATASETS_NEEDED.md` formatting, `d2_nea_electrification_crosscheck.csv` `scope_note`, and expanded `tests/test_invariants.py`.
