# Methodology: Philippine Dignified Living Cost & Living Wage Audit (2021-2026)

## 1. Conceptual Framework

This audit combines three frameworks:
1. **Rao & Min (2018) Decent Living Standards (DLS):** Universal physical capabilities across nutrition, shelter, living space, safe water, sanitation, clean cooking energy, electricity/cold storage, mobility, digital connectivity, education, health care, and shock resilience.
2. **Anker & Anker (2017) Living Wage / Living Income Methodology:** Bottom-up family budget costing anchored to a realistic reference family size, explicit non-food/non-housing (NFNH) verification, a 5% emergency/unforeseen margin, empirical regional FTE earners per family, and exact statutory tax/contribution gross-up.
3. **Econometric Capability & Equity Extensions:** Monotone Pool Adjacent Violators Algorithm (PAVA) deprivation-free curves on APIS 2022, WHO/Wagstaff catastrophic health expenditure (CHE), Zaidi & Burchardt (2005) / Mitra et al. (2017) Standard-of-Living disability extra-cost equivalence, Fay & Herriot (1979) Arcsin-REML small-area estimation, and partial-equilibrium policy counterfactuals.

## 2. Geography, Survey Weights, and Exact PSA Anchor

All survey waves (FIES 2021/2023/2025, FIES-LFS 2025, APIS 2019/2020/2022) are harmonized to the **2025 18-region PSGC topology** under RA 12000:
- Negros Occidental (`wprov=45`), Negros Oriental (`46`), Siquijor (`61`), and Bacolod City (`302`) map to **NIR (`regn_18=18`)**.
- Sulu (`wprov=66`) maps to **Region IX (`regn_18=9`)** in all years.
- BARMM maps to **`regn_18=19`** (consolidating legacy code `15`).
- In PSA OpenSTAT `cpi_all_income.csv`, NIR is constructed as the arithmetic mean of `Negros Occidental`, `Negros Oriental`, and `Siquijor`.

Population statistics use PSA calibrated person weights (`MEM_RFACT`) and domain-level ultimate-cluster Taylor linearization SEs (`RPROV` x `RPSU`). Exact PSA `tab16` replication is a hard regression gate in Stage 04 (`17.88%` in 2021, `15.54%` in 2023, `9.73%` in 2025).

## 3. APIS 2022 Rao-Min 10-Indicator DLS & PAVA Capability Curves (Stage 02) {#apis-dls}

Each household in APIS 2022 (`N = 43,517`, the latest available PSA APIS wave) is scored on 10 binary indicators (`1 = achieved`, `0 = deprived`): durable shelter materials (`I2`, `I3`, `I4`), non-crowded space (`I6 >= max(24, 10 * FSIZE)` sqm), secure tenure (`I5` not in `{5, 7}`), safely managed drinking water (`WS1`, `WS3`, `WS4`, `WS7`), private improved toilet plus water and soap (`WS11A`, `WS15`, `HW2`, `HW3`), electricity + refrigerator (`I8`, `I9J`), smartphone + internet (`I9N`, `K6`/`I9BB`), public transport access (`I10`), PhilHealth + zero OOSC 6-15 (`G13_PHEALTH`, `CHLD`/`EDUC`), and climate shock resilience (no unrecovered disaster `G16B_RECOV==2` and no debt-financed recovery `G16C_HELP_A==1`).

Two headline attainment rates are reported from APIS 2022: the **4 core basics** subset (`dls_core_ok = 61.21%`: durable shelter materials, safely managed drinking water, private improved toilet with water and soap, and electricity) and the **all-10** rate (`dls_all_10_ok = 16.70%`: households meeting all 10 indicators simultaneously).

CPI-adjusted 2025 monthly per-capita income (`K5 / FSIZE * ratio_22_25`) is partitioned into 25 weighted ventiles. Exact weighted **Pool Adjacent Violators Algorithm (PAVA)** (Barlow et al., 1972) enforces monotonicity in expected deprivation count and zero-deprivation attainment. Regional climate-risk surcharges (`0.5%` to `4.5%`) are calibrated directly from APIS 2022 regional disaster exposure, displacement, unrecovered-shock incidence, and debt-financed coping rates.

## 4. 10-Pillar Bottom-Up Dignified Living Cost Basket (Stage 03)

For each of the **35 real strata** (`18 regions x Urban/Rural`; NCR is 100% urban), a 4-person reference family (`1 Adult M + 1 Adult F + Child 6-9 + Child 3-5`) is costed across 10 non-overlapping pillars (excluding alcohol, tobacco, and double-counted cooking fuel):
- **P1. Food:** Regional PhilFCT/PDRI-2018 full-nutrient MILP daily male cost scaled by exact `cosine >= 0.98` palatability ratio (`f3_palatability_pareto.csv`: `1.367x` Male; RA 8976 fortified female `0.937x` Male vs. unfortified `1.893x` Male), biological AME (`3.237` fortified 4-pax), and capped FIES Vol. 2 FAFH convenience markup (`3%-8%`).
- **P2. Adequate Housing:** Regional DLS-reference (`35th-65th` PCEXP percentile) weighted median `RENTVAL` (owner-equivalent) and `ACTRENT` (cash renter, shrunk toward `0.80 * RENTVAL` if stratum `n < 25`), bounded below by normative structural floors (`PHP 4,500` NCR urban, `PHP 2,500` other urban, `PHP 1,500` rural).
- **P3. Clean Utilities:** `max(normative floor, 0.90 * Vol. 2 CPI-updated mean)` for electricity (`150 kWh` urban / `110 kWh` rural x regional-indexed Meralco `PHP 12.75/kWh`), piped water (`15 m3` x regional-indexed `PHP 35/m3`), plus exactly `1.0` 11-kg LPG cylinder/month at live 2025 DOE regional prices (`doe_regional_lpg_2025.csv`).
- **P4. Preventive Health:** DLS-reference non-catastrophic `HEALTH` (`HEALTH / TOTEX <= 0.10`), floor `PHP 150/person/mo`.
- **P5. Public Transport:** `max(0.70 * LTFRB commuter floor, DLS-reference median TRANSPORT)`.
- **P6. Quality Education:** Conditioned on households with positive education expenditure (public-school-ready floor `PHP 800` urban / `PHP 600` rural for 2 children).
- **P7. Digital Connectivity:** `max(broadband floor + 2 mobile + 2 phone amort., DLS-reference median COMMUNICATION)`.
- **P8. Clothing, Footwear & Personal Hygiene:** DLS-reference `CLOTH` + hygiene share of `MISCELLANEOUS` (calibrated from FIES 2023 Vol. 2 COICOP `13.1`).
- **P9. Furnishings & Social Participation:** DLS-reference `FURNISHING` + modest `RECREATION` (excl. alcohol/tobacco).
- **P10. Emergency & Resilience Buffer:** **Dignified Living Floor (DLF)** adds `5%` Anker margin. **Shock-Resilient Line (SRL)** adds `5% + regional_climate_surcharge + 4% health_tail_reserve + 6% asset/savings`, an extra **`+PHP 2,537/mo`** above DLF (`PHP 21,808/mo` DLF -> `PHP 24,345/mo` SRL, covering the `2.36%` IBTrACS/APIS climate surcharge, `4%` health-tail reserve, and `6%` asset/emergency savings).

**Strict Anker Cross-Check:** As an independent check, the Anker formula computes `Anker_DLF = (Food + Housing/Utilities + NFNH_ratio * Food) * 1.05` using 30th-50th percentile NFNH ratios. National divergence is `+6.54%` (`PHP 21,808` bottom-up vs. `PHP 20,469` Anker), within `+/- 25%`.

## 5. Living Standards Ladder, Shapley Decomposition & Multiverse (Stage 04)

Across all **499,213 FIES households (2021-2025)**, household thresholds apply empirical Lanjouw & Ravallion (1995) economies of scale (`theta = 0.73`): `Z_i = Z_4pax * 12 * (FSIZE_i / 4)^0.73`. Households are partitioned into 5 mutually exclusive rungs, decomposed over `2021-2025` via exact Shorrocks (2013) / Datt & Ravallion (1992) Shapley growth-redistribution shares, and stress-tested across a full `2^7 = 128`-fork sensitivity multiverse.

## 6. Housing, Health Shocks & Climate Resilience (Stage 05)

- **Imputed-Rent Illusion:** This check compares full PSA `TOINC` against cash income `TOINC - IMPUTED_RENT - BIMPUTED_RENT`, where `IMPUTED_RENT` is owner-occupied imputed rent and `BIMPUTED_RENT` is rent-free/benefit imputed rent. Excluding both raises official PSA poverty by `+3.42 pp` (`9.73% -> 13.16%`) and the sub-DLF shortfall by **`+6.81 pp`** (`38.58%` full income -> `45.39%` cash income).
- **DHSUD-DEPDev JMC 2025-001 4PH Affordability:** A standard 30-year monthly mortgage formula is evaluated at Pag-IBIG `6.25%` and subsidized 4PH `3.0%` across FIES 2025 household income deciles against the `30%` affordability cap.
- **Catastrophic Health Expenditure (CHE):** Stage 05 computes Wagstaff & van Doorslaer (2003) indicators: `HEALTH/TOTEX > 0.10`, `> 0.25`, and `HEALTH/(TOTEX-FOOD) > 0.40`, plus headcount impoverishment (`>= Z` before OOP, `< Z` after OOP) for both PSA PT and Dignified Living Floor.

### NDHS 2022 cross-validation (Stages 01, 02, 05)

Stage 01 aggregates the DHS Program NDHS 2022 household (HR), person (PR) and women's (IR) recodes into weighted regional indicators (`e1_ndhs_2022_regional_indicators.csv`; aggregates only). Household indicators are weighted by hv005/1e6 times de jure members; PhilHealth (sh20a codes 1-4) uses de jure persons; women's indicators use v005/1e6. SEs are stratified ultimate-cluster Taylor linearization (strata hv022, PSU hv021). Basic water = improved source and on premises or <=30 min; basic sanitation = improved and unshared toilet; basic hygiene = observed handwashing place with water and soap; finished dwelling = floor, wall and roof codes 30-39. NDHS region 15 (BARMM) maps to project region 19; NIR is a pooled Region VI + VII proxy. Cells with n<25 are suppressed. Stage 02 compares seven APIS 2022 DLS pillars with NDHS (gap in pp, z on the combined SE, regional Spearman rank agreement); Stage 05 adds PhilHealth, antenatal care, facility delivery and distance-barrier indicators beside APIS PhilHealth and SDG 3.8.2. The 2022 NDHS round contains no anthropometry or anemia biomarkers, so stunting, wasting and anemia stay on WB/JMP series.

`build_ndhs_2022_spatial()` maps the 1,247 NDHS 2022 GPS clusters (`PHGE81FL.dbf`) and satellite/GIS covariates (`PHGC81FL.csv`) plus HR wealth scores (`hv271`) and deprivations to atomic provinces/HUCs (`e1_ndhs_2022_spatial_112dom.csv`; zero cluster IDs or coordinates exported). Matching enforces the DHS ADM1 non-crossing guarantee: exact ray-casting point-in-polygon against simplified HDX COD-AB boundaries (checking `adm_level=3` HUCs/NCR cities before `adm_level=2` provinces) within the same `DHSREGCO` (allowing Cotabato City to match Region XII or BARMM), falling back to nearest same-region centroid for displaced coastal points. Three zero-error DHS GIS covariates (`Aridity_2020`, `Day_Land_Surface_Temp_2020`, `log1p(Travel_Times)`) enter Stage 07's Spatial SAR Fay-Herriot design matrix, while survey-estimated HR wealth and deprivations (~12 clusters/domain) are reserved for 112-domain external cross-validation (`d7_ndhs_spatial_sae_validation.csv`) to respect Ybarra & Lohr (2008) covariate measurement-error assumptions and DHS 2-10 km GPS displacement.

### Meralco, NEA & PhilHealth validation feeds (Stages 01, 02, 03, 05, 07)

`stage01_agencies.py` ingests three additional local official agency series as `OK_LOCAL` validation feeds without changing baseline 2025 DLF thresholds:

- **Meralco Monthly Rates Archive (2022-2026, 60 mos / 180 PDFs)** (`e1_meralco_rates_2022_2026.csv`): This series checks the NCR `PHP 12.75/kWh` benchmark against the 12-month 2025 150 kWh non-lifeline average (`PHP 12.74/kWh`), records the Apr 2026 0-50 kWh lifeline zero-bill expansion, and feeds an **annualized Dec 2026 Meralco run-rate stress test** (`+22.76%` vs 2025 avg, incremental over Jan-Nov 2026 YTD) across Meralco's core franchise (`NCR`, Bulacan, Cavite, Laguna, Rizal, Lucena City) using empirical FIES Vol. 2 stratum electricity shares of `HOUSING_WATER` in Stage 07.
- **NEA 2024-2025 Annual Reports (121 ECs)** (`e1_nea_ec_2024_2025.csv`): These reports cross-check off-NCR regional electrification against APIS/NDHS (`d2_nea_electrification_crosscheck.csv`) and record verbatim national, island, and extreme pre-VAT rates (`PHP 10.10/kWh` res. implied, `~11.62` incl. ~11.4% eff. VAT + 0.37 UC/FiT-All; MIMAROPA `13.72`, BARMM `8.17`).
- **PhilHealth Stats & Charts (2022-2026 1H, 5 PDFs)** (`e1_philhealth_stats_2022_2026.csv`): This feed reconciles registered coverage, CY 2025 benefit expense (`PHP 323.56B`), IFM expense, private claims share (`61.1%`), govt hospital NBB compliance (`91%`), and GAMOT (`PHP 0.051B` / `0.016%`) against FIES 2023 Vol. 2 OOP medicines (`67.3%`), PNHA 2024 macro OOP (`PHP 615.16B`, `42.7%` of CHE), and zero-subsidy indirect premium stress (`d5_philhealth_claims_oop_audit.csv`, Stage 07 Lever 2 note). Note that `2026_1H` explicitly tags `claims_months=6` (Jan-Jun 2026) vs. `fs_months=3` (Jan-Mar 2026).

## 7. 2025 Statutory Tax Wedge Inversion & Living Wage (Stage 06)

Monthly employee deductions follow enacted 2025 schedules:
- **SSS (RA 11199, Jan 2025):** `MSC = clip(floor((G + 250)/500)*500, 5000, 35000)`; `EE = 0.05 * MSC`, `ER = 0.10 * MSC`, `EC = 10` (`MSC < 15k`) or `30`.
- **PhilHealth (RA 11223):** `base = clip(G, 10000, 100000)`; `EE = ER = 0.025 * base`.
- **Pag-IBIG (HDMF Circ. 460):** `EE = (0.01 if G<=1500 else 0.02) * min(G, 10000)` (max `PHP 200`).
- **TRAIN Tax (RA 10963, 2023+):** Graduated annual tax on `12 * (G - EE_contrib)` (`0%` up to `PHP 250,000`, `15%` to `35%` above).

Exact piecewise centavo search (`PHP 0.01` resolution across SSS MSC step boundaries) inverts net monthly earnings per worker (`DLF_4pax / Empirical_FTE`) into gross monthly & daily living wages (`26.08` workdays/mo NWPC 6-day statutory factor; `21.75` 5-day factor also reported).

### Unpaid Caregiving & LIMTIP Time Poverty {#limtip-time-poverty}

Following Zacharias (2011) and Ilkkaracan et al. (2021), we construct a household production time norm calibrated to the Philippine National Time Transfer Accounts (PH NTTA) and the 2021 Oxfam Pilipinas & Philippine Commission on Women National Household Care Survey (Oxfam Pilipinas & PCW, 2021 NHCS; `06_living_wage_and_archetypes.py`):

`ReqHH_hrs = 14 + 3.5*N_mem + I(N_lt6>=1)*(14 + 7*(N_lt6-1)) + 4*I(N_6_14>=1) + 7*I(N_65p>=1) + 14*I(N_pwd>=1)` hr/wk

where `N_mem` is household size, `N_lt6` counts children under 6, `N_6_14` counts children ages 6-14, `N_65p` counts adults ages 65+, and `N_pwd` counts members meeting Washington Group `WG-SS >= 3`.

For gender-disaggregated individual LIMTIP, mixed-sex adult households assign a `70%` female / `30%` male unpaid care share (`s_f = 0.70`, `s_m = 0.30`; single-sex households assign `1.0` to the present sex), yielding weekly deficits above the `84` hr/wk personal-care/sleep-adjusted threshold per capable adult (incl. `5` hr/wk commuting per employed adult):

- `D_f = max(0, Paid_f + 5*Emp_f + s_f*ReqHH_hrs - 84*N_f)`
- `D_m = max(0, Paid_m + 5*Emp_m + s_m*ReqHH_hrs - 84*N_m)`

Deficits are monetized annually at `52 * w_rep * (D_f + D_m)`, where `w_rep` is the regional informal median hourly replacement wage (fallback `PHP 55/hr`), and deducted from `TOINC`. In `d6_time_overwork_dignity.csv`, **`9.4%` (`9.42%`) of women** are time-poor vs. **`3.7%` (`3.70%`) of men**; pooled LIMTIP raises sub-DLF from `38.58%` to `39.09%` (`+0.51 pp`), while individual gender-disaggregated LIMTIP raises it to **`40.08%` (`40.1%`, `+1.50 pp` hidden gap)**.

## 8. Washington Group Disability Extra Cost (Stage 06)

Using FIES-LFS 2025 Washington Group Short Set items (`C47_SEEING`-`C52_UNDERSTAND`, age `>= 5`; primary cutoff score `>= 3`), we estimate the Zaidi & Burchardt (2005) / Mitra et al. (2017) Standard-of-Living (SoL) equivalence model via WLS with PSU-clustered CR1 sandwich SEs:

`SoL_i = alpha + beta_y * ln(PCINC_i) + beta_d * PWD_i + gamma' X_i + FE_region + eps_i`

where `SoL_i` excludes `HEALTH` spending (3 proxies: composite non-health index, inverse non-health food share, discretionary non-health share) and `X_i` controls for `ln(FSIZE)`, child shares (`<6`, `6-17`), elderly 65+ share, head age/sex/years of schooling, and urbanicity. Extra cost is `(exp(-beta_d / beta_y) - 1) * 100%` with delta-method SEs.

Because observed expenditure equivalence (Track 1 SoL) only captures what cash-constrained households actually spend (a lower bound), Stage 06 pairs it with Track 2 normative adequacy based on **GSR (Goods and Services Required)** (`+25%` moderate adult, `+45%` severe adult, `+55%` child with disability; Carraro et al., 2023; Mont, 2023; UNICEF & DSWD, 2022), covering assistive devices, personal assistance, therapy, and accessible shelter/mobility.

## 9. Fay-Herriot Arcsin-REML SAE, DLS-CPI & Policy Counterfactuals (Stage 07)

- **SAE v2.0 (Spatial SAR + External Covariates + Bootstrap MSE):** The small-area model draws on external covariates across 112 atomic domains: `PO_2024` Census urbanization/density/HH-size, Meta `Relative Wealth Index` mean & SD, log BIR residential zonal values, and 3 zero-error NDHS 2022 GIS covariates (`ndhs_aridity_2020`, `ndhs_lst_day_2020`, `ln_ndhs_travel`). Estimation combines Corral (2022) GVF variance smoothing, Pratesi & Salvati (2008) Spatial SAR Fay-Herriot REML (`kNN-4 W`, `rho = 0.455`, LRT `p = 0.00117`, `sigma_u2 = 0.014058`), and Harmening et al. (2023) 25-node Gauss-Hermite exact arcsin back-transformation. Uncertainty and spatial validity come from Gonzalez-Manteiga et al. (2008) `B = 250` parametric bootstrap probability-scale MSE and Yeh et al. (2020) leave-one-region-out (LORO) spatial CV (`LORO R2 = 0.532`, calibration slope `1.0086`, `65/112` SEs reduced, median CV `5.86% -> 5.52%`).
- **DLS-CPI & Prais Democratic/Plutocratic Indices:** This fixed-weight Laspeyres index pairs the 10-pillar dignified basket shares with monthly PSA OpenSTAT COICOP CPI (`Jan 2021 - Nov 2026`, `71` months), reporting regional-weighted `2025->2026` inflation (`+5.78%`), HH-specific CoL microsimulation (`+3.75 pp` `P0_DLF` vs. uniform `+4.15 pp`), and TRAIN `PHP 250,000` bracket-creep exposure (`3.46%` of HHs). The **constant-income 2026 nowcast** holds 2025 FIES-LFS nominal household incomes flat (ignoring 2026 wage growth and consumer substitution because 2026 FIES is unreleased), applying COICOP-specific 2025->2026 inflation plus the Sept 28, 2026 **LTFRB fare hike (`+11.3%` weighted 10-km mix)** and **CY 2026 MWSS-RO water hike (`+6.0%` / `6.01%` 15 m3 bill in NCR/R3/R4)**, raising sub-DLF to `42.62%` (`+4.04 pp`, adding `+333k` / `332.7k` extra persons beyond CPI).
- **Unified MVPF & WDRO Optimal Policy Portfolio:** Policy levers are microsimulated on FIES-LFS 2025 (`N = 170,916`), adding Hendren & Sprung-Keyser (2020) Marginal Value of Public Funds (CRRA insurance WTP + 12% VAT & payroll fiscal externalities) and Mohajerin Esfahani & Kuhn (2018) Wasserstein Distributionally Robust Optimization (`eps = 0.05`) with Theorem 4.2 dual-norm coupling via HiGHS LP across `180` region x decile cells. Formally:
  - `MVPF = (WTP_direct + WTP_insurance) / (Direct_Cost + Fiscal_Externalities)` with `Fiscal_Externalities = -(0.09 * Net_Gain + Payroll_FE)` (where `0.09 = 0.12 VAT * 0.75 MPC`).
  - Normalized CRRA welfare weights: `eta_h = (TOINC_h / DLF_h)^(-gamma)` (clipped to `[0.15, 10.0]` and mean-1 normalized), benefit-weighted mean `eta_bar = sum(w_h * max(0, gain_h) * eta_h) / sum(w_h * max(0, gain_h))`, and `SW-MVPF(gamma=1) = eta_bar * MVPF`.
  - For Lever 8b (`+PHP 100/day` minimum wage, zero direct Treasury outlay), avoiding `NaN` via private-incidence valuation gives `WTP / Gross_Payroll_Bill = 297.41 / 341.56 = 0.871` (below `1` due to Kaitz-indexed disemployment losses); because the benefit-weighted mean welfare weight across recipients equals `eta_bar_gamma1 = 1.000`, both the unweighted and `gamma=1` ratios equal **`0.871`** (whereas `gamma=2` yields `0.811`).

## 10. Extended Econometric Modules (Stages 02-06b)

- **Alkire-Foster `M0` & 30-Year IBTrACS Climate Surcharge (Stage 02):** Stage 02 supplements Rao-Min DLS with censored headcount/intensity `M0` (`k=2`: `20.17%`, `k=3`: `16.08%`) and blends 65% 30-year NOAA IBTrACS wind-energy exposure (`531` Western North Pacific storms, 1995-2025, 150 km buffer) with 35% APIS 2022 coping fragility (national mean surcharge `2.36%`).
- **Diewert Superlative Indices, 128-Fork Spec Curve & RSD (Stage 04):** Stage 04 computes chained Tornqvist/Fisher vs. Laspeyres across 35 strata (`+0.193 pp` 2021->2025 Laspeyres-Tornqvist bias), 2021-PPP `$3.00/$4.20/$8.30`, WB SPL (`PHP 41,407/pc/yr`), Prosperity Gap (`3.87`), a full `2^7 = 128`-fork Simonsohn (2020) Spec Curve with PSU-cluster bootstrap (`B=200`, joint `p=0.0050`) and orthogonal ANOVA variance decomposition, and Davidson & Duclos (2013) Restricted Stochastic Dominance tests.
- **Spatial PPPs, WARP, Engel Audit, Cross-Survey Fusion & Dynamics (Stage 04b):**
  - *Spatial Parities:* Weighted CPD (`[0.876, 1.189]`), GEKS-Fisher, Deaton & Dupriez (2011), and Amendola et al. (2024) SPI (nominal Gini `0.4043` -> real `0.3906`).
  - *Arndt & Simler (2010) WARP:* This test checks all `1,190` ordered stratum pairs (`24` strict violations; rank stability `rho = 1.0000`).
  - *Atkin et al. (2024 QJE) / Hamilton (2001) Pooled Quadratic Engel Audit:* This audit uses total food share (`w_food = FOOD/TOTEX`) with region FEs and quintile-by-year shifts (monotone slopes `-0.1243` Q1 to `-0.1468` Q5; implied unobserved CoL gap `2021->2025`: Q1 `+2.60%`, Q5 `+3.92%`).
  - *Brunckhorst et al. (2026) HiGHS LP Fusion:* Frechet-Hoeffding bounds fusing `APIS 2022` (`>=2` DLS dep) and `FIES-LFS 2025` (sub-DLF) over 36 covariate cells (Joint `[9.77%, 38.58%]`, Union `[59.39%, 88.20%]`).
  - *Dang & Lanjouw (2023) Synthetic Panels (`2023->2025`, `rho=0.680`):* Chronic `32.88%`, upward escape `16.50%`, downward slippage `5.74%`, persistently dignified `44.89%`.
  - *Firpo, Fortin & Lemieux (2018) RIF-OLS Decomposition (`2023->2025`):* `P0_DLF` `-10.13 pp` (`-0.43 pp` composition, `-9.70 pp` structure).
- **Housing RIM, Revised 2025 SDG 3.8.2 & Vol. 2 Health OOP (Stage 05):** Stage 05 adds Stone/Ballesteros Residual Income Shelter Poverty (`22.01%` renters / `29.02%` all HHs), Kutty housing-induced poverty (`0.04%`), Balcazar hedonic imputed-rent ratio (`2.316`), JMC 2025-001 4PH + `PHP 1,750/mo` HOA fees, Cylus normative CTP (`25.36%`), revised 2025 SDG 3.8.2 (`28.65%`), and FIES 2023 Vol. 2 OOP decomposition (`TOTAL_61*-64*`: CHE>10% `43.9%` medicines / `34.7%` inpatient).
- **Dual-Track PWD, Intrahousehold Resource Shares & DML/DR-Learner (Stages 06 & 06b):**
  - *Dual-Track PWD:* Track 1 asset/housing SoL (`+8.13%`), moderate (`+8.51%`), severe (`+5.83%`), elderly (`+9.78%`), and Track 2 GSR adequacy (`+25%` mod, `+45%` sev, `+55%` child).
  - *Lechene, Pendakur & Wolf (2022, JPE; LPW) / Calvi (2020) Intrahousehold Shares:* `100.00%` Vol. 2 join (`163,268/163,268` HHs) using assignable clothing incl. `TOTAL_3124` (infants). SAT-normalized predicted shares: Men `0.447`, Women `0.357`, Children `0.196` (Calvi `50+` women HHs: `-2.80 pp` female gap). Raw 2SLS children's slope (`-0.000354`) is reported as well.
  - *Chernozhukov (2018) DML & Kennedy (2023) DR-Learner / DR-ATT (5-fold PSU-grouped):* PWD Asset/Housing SoL `+7.76%` (`SE=1.79`, Q1 `+3.93%` to Q5 `+14.17%`); cross-fitted DR-ATT vs. non-PWD controls: moderate `+3.65%` (`SE=0.90`), severe `+2.85%` (`SE=0.79`); ECCD child `<6y` 2nd-earner effect `-1.26 pp` (`SE=0.34`).
  - *FFL (2018) RIF-OLS Wage Gaps:* Informal vs. formal median pay `-0.249` log pts (`15.8%` unexplained).

## References

Alkire, S., & Foster, J. (2011). Counting and multidimensional poverty measurement. *Journal of Public Economics*, *95*(7-8), 476-487. https://doi.org/10.1016/j.jpubeco.2010.11.006

Amendola, N., Belotti, F., Edo, M., Ranzani, M., & Vecchi, G. (2024). *Poverty lines and spatial differences in the cost of living* (Policy Research Working Paper No. 10978). World Bank.

Anker, R., & Anker, M. (2017). *Living wages around the world: Manual for measurement*. Edward Elgar Publishing. https://doi.org/10.4337/9781786431462

Arndt, C., & Simler, K. R. (2010). Estimating utility-consistent poverty lines with applications to Egypt and Mozambique. *Economic Development and Cultural Change*, *58*(3), 449-474. https://doi.org/10.1086/650413

Atkin, D., Faber, B., Fally, T., & Gonzalez-Navarro, M. (2024). Measuring welfare and inequality with incomplete price information. *The Quarterly Journal of Economics*, *139*(2), 835-893. https://doi.org/10.1093/qje/qjad037

Balcazar, C. F., Ceriani, L., Olivieri, S., & Ranzani, M. (2017). Rent-imputation for welfare measurement: A review of methodologies and empirical findings. *Review of Income and Wealth*, *63*(4), 881-898. https://doi.org/10.1111/roiw.12312

Ballesteros, M. M. (2002). *Rethinking institutional delivery mechanisms for housing the poor in the Philippines* (Discussion Paper Series No. 2002-19). Philippine Institute for Development Studies.

Barlow, R. E., Bartholomew, D. J., Bremner, J. M., & Brunk, H. D. (1972). *Statistical inference under order restrictions: The theory and application of isotonic regression*. John Wiley & Sons.

Brunckhorst, B., Dang, H.-A. H., & Lanjouw, P. F. (2026). *Cross-survey imputation and partial-identification bounds for multidimensional welfare* (Policy Research Working Paper). World Bank.

Calvi, R. (2020). Why are older women missing in India? The age profile of bargaining power and poverty. *Journal of Political Economy*, *128*(7), 2453-2501. https://doi.org/10.1086/706983

Carraro, L., Robinson, A., Hakeem, B., Manlapaz, A., & Agcaoili, R. (2023). Disability-related costs of children with disabilities in the Philippines. *International Journal of Environmental Research and Public Health*, *20*(13), 6304.

Chernozhukov, V., Chetverikov, D., Demirer, M., Duflo, E., Hansen, C., Newey, W., & Robins, J. (2018). Double/debiased machine learning for treatment and structural parameters. *The Econometrics Journal*, *21*(1), C1-C68. https://doi.org/10.1111/ectj.12097

Corral, P., Molina, I., Cojocaru, A., & Segovia, S. (2022). *Guidelines to small area estimation for poverty mapping*. World Bank.

Cylus, J., Thomson, S., & Evetovits, T. (2018). Catastrophic health spending in Europe: Equity and policy implications of different calculation methods. *Bulletin of the World Health Organization*, *96*(9), 599-609. https://doi.org/10.2471/blt.18.209031

Dang, H.-A. H., & Lanjouw, P. F. (2023). Measuring poverty dynamics with synthetic panels based on repeated cross sections. *Oxford Bulletin of Economics and Statistics*, *85*(4), 860-883. https://doi.org/10.1111/obes.12539

Datt, G., & Ravallion, M. (1992). Growth and redistribution components of changes in poverty measures: A decomposition with applications to Brazil and India in the 1980s. *Journal of Development Economics*, *38*(2), 275-295. https://doi.org/10.1016/0304-3878(92)90001-P

Davidson, R., & Duclos, J.-Y. (2013). Testing for restricted stochastic dominance. *Econometric Reviews*, *32*(1), 84-125. https://doi.org/10.1080/07474938.2012.690332

Deaton, A., & Dupriez, O. (2011). Purchasing power parity exchange rates for the global poor. *American Economic Journal: Applied Economics*, *3*(2), 137-166.

Diewert, W. E. (1976). Exact and superlative index numbers. *Journal of Econometrics*, *4*(2), 115-145. https://doi.org/10.1016/0304-4076(76)90009-9

Dimalanta, R., et al. (2025). *Pambansang Pabahay para sa Pilipino (4PH) vertical housing affordability and condominium/HOA fee assessment*. University of the Philippines Center for Integrative and Development Studies (UP-CIDS).

Fay, R. E., III, & Herriot, R. A. (1979). Estimates of income for small places: An application of James-Stein procedures to census data. *Journal of the American Statistical Association*, *74*(366a), 269-277. https://doi.org/10.1080/01621459.1979.10482505

Firpo, S. P., Fortin, N. M., & Lemieux, T. (2018). Decomposing wage distributions using recentered influence function regressions. *Econometrics*, *6*(2), 28. https://doi.org/10.3390/econometrics6020028

Foster, J., Greer, J., & Thorbecke, E. (1984). A class of decomposable poverty measures. *Econometrica*, *52*(3), 761-766. https://doi.org/10.2307/1913475

Foster, J., Kraay, A., & World Bank Poverty and Inequality Platform Team. (2025). *Updated international poverty lines ($3.00/$4.20/$8.30 in 2021 PPP) and societal poverty line methodology*. World Bank.

Gonzalez-Manteiga, W., Lombardia, M. J., Molina, I., Morales, D., & Santamaria, L. (2008). Bootstrap mean squared error of a small-area EBLUP. *Journal of Statistical Computation and Simulation*, *78*(5), 443-462. https://doi.org/10.1080/00949650601141811

Hamilton, B. W. (2001). Using Engel's law to estimate CPI bias. *American Economic Review*, *91*(3), 619-630. https://doi.org/10.1257/aer.91.3.619

Harmening, S., Kreutzmann, A.-K., Schmidt, S., Salvati, N., & Schmid, T. (2023). A framework for producing small area estimates based on area-level models in R. *The R Journal*, *15*(1), 316-341. https://doi.org/10.32614/rj-2023-039

Hendren, N., & Sprung-Keyser, B. (2020). A unified welfare analysis of government policies. *The Quarterly Journal of Economics*, *135*(3), 1209-1318. https://doi.org/10.1093/qje/qjaa006

Ilkkaracan, I., Kim, K., Masterson, T., Memis, E., & Zacharias, A. (2021). The impact of investing in social care on employment generation, time-, income-poverty by gender: A macro-micro policy simulation for Turkey. *World Development*, *144*, 105476. https://doi.org/10.1016/j.worlddev.2021.105476

Jaravel, X. (2019). The unequal gains from product innovations: Evidence from the U.S. retail sector. *The Quarterly Journal of Economics*, *134*(2), 715-783. https://doi.org/10.1093/qje/qjy031

Kennedy, E. H. (2023). Towards optimal doubly robust estimation of heterogeneous causal effects. *Electronic Journal of Statistics*, *17*(2), 3008-3049. https://doi.org/10.1214/23-ejs2157

Kraay, A., Decerf, B., Lakner, C., Mahler, D. G., & Yonzan, N. (2023). *A new measure of global prosperity: The Prosperity Gap* (Policy Research Working Paper No. 10396). World Bank.

Kutty, N. K. (2005). A new measure of housing affordability: Estimates and analytical results. *Housing Policy Debate*, *16*(1), 113-142. https://doi.org/10.1080/10511482.2005.9521536

Lanjouw, P., & Ravallion, M. (1995). Poverty and household size. *The Economic Journal*, *105*(433), 1415-1434. https://doi.org/10.2307/2235108

Laureti, T., & Rao, D. S. P. (2019). Measuring spatial price level differences within a country: Current status and future developments. *Estudios de Economia Aplicada*, *36*(1), 119-148. https://doi.org/10.25115/eea.v36i1.2520

Lechene, V., Pendakur, K., & Wolf, A. (2022). Ordinary least squares estimation of the intrahousehold distribution of expenditure. *Journal of Political Economy*, *130*(3), 681-731. https://doi.org/10.1086/717892

Mastrucci, A., van Ruijven, B., Byers, E., Poblete-Cazenave, M., & Pachauri, S. (2021). Global scenarios of residential heating and cooling energy demand and CO2 emissions. *Climatic Change*, *168*(3-4), 14. https://doi.org/10.1007/s10584-021-03229-3

Millward-Hopkins, J., Steinberger, J. K., Rao, N. D., & Oswald, Y. (2020). Providing decent living with minimum energy: A global scenario. *Global Environmental Change*, *65*, 102168. https://doi.org/10.1016/j.gloenvcha.2020.102168

Mitra, S., Palmer, M., Kim, H., Mont, D., & Groce, N. (2017). Extra costs of living with a disability: A review and agenda for research. *Disability and Health Journal*, *10*(4), 475-484. https://doi.org/10.1016/j.dhjo.2017.04.007

Mohajerin Esfahani, P., & Kuhn, D. (2018). Data-driven distributionally robust optimization using the Wasserstein metric: Performance guarantees and tractable reformulations. *Mathematical Programming*, *171*(1-2), 115-166. https://doi.org/10.1007/s10107-017-1172-1

Mont, D. (2023). Estimating the extra disability expenditures for the design of inclusive social protection policies. *Frontiers in Rehabilitation Science*, *4*, 1179213.

Oxfam Pilipinas, & Philippine Commission on Women. (2021). *2021 National Household Care Survey: Unpaid care and domestic work in the Philippines*. Oxfam Pilipinas.

Prais, S. J. (1959). Whose cost of living? *The Review of Economic Studies*, *26*(2), 126-134. https://doi.org/10.2307/2296170

Pratesi, M., & Salvati, N. (2008). Small area estimation: The EBLUP estimator based on spatially correlated random area effects. *Statistical Methods & Applications*, *17*(1), 113-141. https://doi.org/10.1007/s10260-007-0061-9

Rao, D. S. P. (2005). On the equivalence of weighted country-product-dummy (CPD) method and the Rao-system for multilateral price comparisons. *Review of Income and Wealth*, *51*(4), 571-580. https://doi.org/10.1111/j.1475-4991.2005.00169.x

Rao, N. D., & Min, J. (2018). Decent living standards: Material prerequisites for human wellbeing. *Social Indicators Research*, *138*(1), 225-244. https://doi.org/10.1007/s11205-017-1650-0

Sen, A. (1985). *Commodities and capabilities*. North-Holland.

Shorrocks, A. F. (2013). Decomposition procedures for distributional analysis: A unified framework based on the Shapley value. *The Journal of Economic Inequality*, *11*(1), 99-126. https://doi.org/10.1007/s10888-011-9214-z

Simonsohn, U., Simmons, J. P., & Nelson, L. D. (2020). Specification curve analysis. *Nature Human Behaviour*, *4*(11), 1208-1214. https://doi.org/10.1038/s41562-020-0912-z

Stone, M. E. (2006). What is housing affordability? The case for the residual income approach. *Housing Policy Debate*, *17*(1), 151-184. https://doi.org/10.1080/10511482.2006.9521564

UNICEF Philippines, & Department of Social Welfare and Development. (2022). *The cost of raising children with disabilities in the Philippines*. UNICEF Philippines.

Wagstaff, A., & van Doorslaer, E. (2003). Catastrophe and impoverishment in paying for health care: With applications to Vietnam 1993-1998. *Health Economics*, *12*(11), 921-933. https://doi.org/10.1002/hec.776

Walsh, B., & Hallegatte, S. (2020). Measuring natural risks in the Philippines: Socioeconomic resilience and wellbeing losses. *Economics of Disasters and Climate Change*, *4*(2), 249-293. https://doi.org/10.1007/s41885-019-00047-x

World Health Organization, & World Bank. (2025). *Tracking universal health coverage: 2025 global monitoring report (revised SDG 3.8.2 financial hardship methodology)*. World Health Organization.

Ybarra, L. M. R., & Lohr, S. L. (2008). Small area estimation when auxiliary information is measured with error. *Biometrika*, *95*(4), 919-931.

Yeh, C., Perez, A., Driscoll, A., Azzari, G., Tang, Z., Lobell, D., Ermon, S., & Burke, M. (2020). Using publicly available satellite imagery and deep learning to understand economic well-being in Africa. *Nature Communications*, *11*(1), 2583. https://doi.org/10.1038/s41467-020-16185-w

Zacharias, A. (2011). *The measurement of time and income poverty* (Working Paper No. 690). Levy Economics Institute of Bard College. https://www.levyinstitute.org/pubs/wp_690.pdf

Zaidi, A., & Burchardt, T. (2005). Comparing incomes when needs differ: Equivalization for the extra costs of disability in the U.K. *Review of Income and Wealth*, *51*(1), 89-114. https://doi.org/10.1111/j.1475-4991.2005.00146.x
