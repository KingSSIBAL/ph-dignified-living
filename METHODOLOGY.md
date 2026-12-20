# Methodology: Philippine Dignified Living Cost & Living Wage Audit (2021-2026)

## 1. Conceptual Framework

This project operationalizes a **Hybrid Normative-Empirical Decent Living Framework** combining three peer-reviewed pillars:
1. **Rao & Min (2018) Decent Living Standards (DLS):** Universal physical capabilities across nutrition, shelter, living space, safe water, sanitation, clean cooking energy, electricity/cold storage, mobility, digital connectivity, education, health care, and shock resilience.
2. **Anker & Anker (2017) Living Wage / Living Income Methodology:** Bottom-up family budget costing anchored to a realistic reference family size, explicit non-food/non-housing (NFNH) verification, a 5% emergency/unforeseen margin, empirical regional FTE earners per family, and exact statutory tax/contribution gross-up.
3. **Econometric Capability & Equity Extensions:** Monotone Pool Adjacent Violators Algorithm (PAVA) deprivation-free curves on APIS 2022, WHO/Wagstaff catastrophic health expenditure (CHE), Zaidi & Burchardt (2005) / Mitra et al. (2017) Standard-of-Living disability extra-cost equivalence, Fay & Herriot (1979) Arcsin-REML small-area estimation, and partial-equilibrium policy counterfactuals.

## 2. Geography, Survey Weights, and Exact PSA Anchor

All survey waves (FIES 2021/2023/2025, FIES-LFS 2025, APIS 2019/2020/2022) are harmonized to the **2025 18-region PSGC topology** under RA 12000:
- Negros Occidental (`wprov=45`), Negros Oriental (`46`), Siquijor (`61`), and Bacolod City (`302`) map to **NIR (`regn_18=18`)**.
- Sulu (`wprov=66`) maps to **Region IX (`regn_18=9`)** in all years.
- BARMM maps to **`regn_18=19`** (consolidating legacy code `15`).
- In PSA OpenSTAT `cpi_all_income.csv`, NIR is constructed as the arithmetic mean of `Negros Occidental`, `Negros Oriental`, and `Siquijor`.

Population statistics use PSA calibrated person weights (`MEM_RFACT`) and domain-level ultimate-cluster Taylor linearization SEs (`RPROV` x `RPSU`). Exact PSA `tab16` replication serves as a hard regression gate in Stage 04 (`17.88%` in 2021, `15.54%` in 2023, `9.73%` in 2025).

## 3. APIS 2022 Rao-Min 10-Indicator DLS & PAVA Capability Curves (Stage 02)

Each household in APIS 2022 (`N = 43,517`) is scored on 10 binary indicators (`1 = achieved`, `0 = deprived`): durable shelter materials (`I2`, `I3`, `I4`), non-crowded space (`I6 >= max(24, 10 * FSIZE)` sqm), secure tenure (`I5` not in `{5, 7}`), safely managed drinking water (`WS1`, `WS3`, `WS4`, `WS7`), private improved toilet plus water and soap (`WS11A`, `WS15`, `HW2`, `HW3`), electricity + refrigerator (`I8`, `I9J`), smartphone + internet (`I9N`, `K6`/`I9BB`), public transport access (`I10`), PhilHealth + zero OOSC 6-15 (`G13_PHEALTH`, `CHLD`/`EDUC`), and climate shock resilience (no unrecovered disaster `G16B_RECOV==2` and no debt-financed recovery `G16C_HELP_A==1`).

CPI-adjusted 2025 monthly per-capita income (`K5 / FSIZE * ratio_22_25`) is partitioned into 25 weighted ventiles. Exact weighted **Pool Adjacent Violators Algorithm (PAVA)** (Barlow et al., 1972) enforces monotonicity in expected deprivation count and zero-deprivation attainment. Regional climate-risk surcharges (`0.5%` to `4.5%`) are calibrated directly from APIS 2022 regional disaster exposure, displacement, unrecovered-shock incidence, and debt-financed coping rates.

## 4. 10-Pillar Bottom-Up Dignified Living Cost Basket (Stage 03)

For each of the **35 real strata** (`18 regions x Urban/Rural`; NCR is 100% urban), a 4-person reference family (`1 Adult M + 1 Adult F + Child 6-9 + Child 3-5`) is costed across 10 non-overlapping pillars (excluding alcohol, tobacco, and double-counted cooking fuel):
- **P1. Food:** Regional PhilFCT/PDRI-2018 full-nutrient MILP daily male cost scaled by exact `cosine >= 0.98` palatability ratio (`f3_palatability_pareto.csv`: `1.367x` Male; RA 8976 fortified female `0.937x` Male vs. unfortified `1.893x` Male), biological AME (`3.237` fortified 4-pax), and capped FIES Vol. 2 FAFH convenience markup (`3%-8%`).
- **P2. Adequate Housing:** Regional DLS-reference (`35th-65th` PCEXP percentile) weighted median `RENTVAL` (owner-equivalent) and `ACTRENT` (cash renter, shrunk toward `0.80 * RENTVAL` if stratum `n < 25`), bounded below by normative structural floors (`PHP 4,500` NCR urban, `PHP 2,500` other urban, `PHP 1,500` rural).
- **P3. Clean Utilities:** `max(normative floor, 0.90 * Vol. 2 CPI-updated mean)` for electricity (`150 kWh` urban / `110 kWh` rural x regional-indexed Meralco `PHP 12.75/kWh`), piped water (`15 m3` x regional-indexed `PHP 35/m3`), plus exactly `1.0` 11-kg LPG cylinder/month at live 2025 DOE regional prices (`doe_regional_lpg_2025.csv`).
- **P4. Preventive Health:** DLS-reference non-catastrophic `HEALTH` (`HEALTH / TOTEX <= 0.10`), floor `PHP 150/person/mo`.
- **P5. Public Transport:** `max(0.70 * LTFRB commuter floor, DLS-reference median TRANSPORT)`.
- **P6. Quality Education:** Conditioned strictly on households with positive education expenditure (public-school-ready floor `PHP 800` urban / `PHP 600` rural for 2 children).
- **P7. Digital Connectivity:** `max(broadband floor + 2 mobile + 2 phone amort., DLS-reference median COMMUNICATION)`.
- **P8. Clothing, Footwear & Personal Hygiene:** DLS-reference `CLOTH` + hygiene share of `MISCELLANEOUS` (calibrated from FIES 2023 Vol. 2 COICOP `13.1`).
- **P9. Furnishings & Social Participation:** DLS-reference `FURNISHING` + modest `RECREATION` (excl. alcohol/tobacco).
- **P10. Emergency & Resilience Buffer:** **Dignified Living Floor (DLF)** adds `5%` Anker margin. **Shock-Resilient Line (SRL)** adds `5% + regional_climate_surcharge + 4% health_tail_reserve + 6% asset/savings`.

**Strict Anker Cross-Check:** Independently computes `Anker_DLF = (Food + Housing/Utilities + NFNH_ratio * Food) * 1.05` using 30th-50th percentile NFNH ratios. National divergence is `+6.49%` (`PHP 21,553` bottom-up vs. `PHP 20,240` Anker), confirming internal consistency well within `+/- 25%`.

## 5. Living Standards Ladder, Shapley Decomposition & Multiverse (Stage 04)

Across all **499,213 FIES households (2021-2025)**, household thresholds apply empirical Lanjouw & Ravallion (1995) economies of scale (`theta = 0.73`): `Z_i = Z_4pax * 12 * (FSIZE_i / 4)^0.73`. Households are partitioned into 5 mutually exclusive rungs, decomposed over `2021-2025` via exact Shorrocks (2013) / Datt & Ravallion (1992) Shapley growth-redistribution shares, and stress-tested across a full `2^5 = 32`-fork sensitivity multiverse.

## 6. Housing, Health Shocks & Climate Resilience (Stage 05)

- **Imputed-Rent Illusion:** Compares full PSA `TOINC` vs. cash income `TOINC - IMPUTED_RENT - BIMPUTED_RENT`.
- **DHSUD-DEPDev JMC 2025-001 4PH Affordability:** Standard 30-year monthly mortgage formula evaluated at Pag-IBIG `6.25%` and subsidized 4PH `3.0%` across FIES 2025 household income deciles against the `30%` affordability cap.
- **Catastrophic Health Expenditure (CHE):** Exact Wagstaff & van Doorslaer (2003) indicators: `HEALTH/TOTEX > 0.10`, `> 0.25`, and `HEALTH/(TOTEX-FOOD) > 0.40`, plus headcount impoverishment (`>= Z` before OOP, `< Z` after OOP) for both PSA PT and Dignified Living Floor.

## 7. 2025 Statutory Tax Wedge Inversion & Living Wage (Stage 06)

Monthly employee deductions follow enacted 2025 schedules:
- **SSS (RA 11199, Jan 2025):** `MSC = clip(floor((G + 250)/500)*500, 5000, 35000)`; `EE = 0.05 * MSC`, `ER = 0.10 * MSC`, `EC = 10` (`MSC < 15k`) or `30`.
- **PhilHealth (RA 11223):** `base = clip(G, 10000, 100000)`; `EE = ER = 0.025 * base`.
- **Pag-IBIG (HDMF Circ. 460):** `EE = (0.01 if G<=1500 else 0.02) * min(G, 10000)` (max `PHP 200`).
- **TRAIN Tax (RA 10963, 2023+):** Graduated annual tax on `12 * (G - EE_contrib)` (`0%` up to `PHP 250,000`, `15%` to `35%` above).

Exact bisection (`tol = 1e-4 PHP`) inverts net monthly earnings per worker (`DLF_4pax / Empirical_FTE`) into gross monthly & daily living wages (`26.08` workdays/mo NWPC 6-day statutory factor; `21.75` 5-day factor also reported).

## 8. Washington Group Disability Extra Cost (Stage 06)

Using FIES-LFS 2025 Washington Group Short Set items (`C47_SEEING`-`C52_UNDERSTAND`, age `>= 5`; primary cutoff score `>= 3`), we estimate the Zaidi & Burchardt (2005) / Mitra et al. (2017) Standard-of-Living (SoL) equivalence model via WLS with PSU-clustered CR1 sandwich SEs:

`SoL_i = alpha + beta_y * ln(PCINC_i) + beta_d * PWD_i + gamma' X_i + FE_region + eps_i`

where `SoL_i` **strictly excludes `HEALTH` spending** (3 proxies: composite non-health index, inverse non-health food share, discretionary non-health share) and `X_i` controls for `ln(FSIZE)`, child shares (`<6`, `6-17`), **elderly 65+ share**, head age/sex/years of schooling, and urbanicity. Extra cost is `(exp(-beta_d / beta_y) - 1) * 100%` with delta-method SEs.

## 9. Fay-Herriot Arcsin-REML SAE, DLS-CPI & Policy Counterfactuals (Stage 07)

- **SAE v2.0 (Spatial SAR + External Covariates + Bootstrap MSE):** Uses **zero-error external covariates** (`PO_2024` Census urbanization/density/HH-size, Meta `Relative Wealth Index` mean & SD, and log BIR residential zonal values across 116 atomic domains), Corral (2022) GVF variance smoothing, Pratesi & Salvati (2008) Spatial SAR Fay-Herriot REML (`kNN-4 W`, `rho = 0.449`, LRT `p = 0.00057`), Harmening et al. (2023) 25-node Gauss-Hermite exact arcsin back-transformation, Gonzalez-Manteiga et al. (2008) `B = 250` parametric bootstrap probability-scale MSE, and Yeh et al. (2020) leave-one-region-out (LORO) spatial CV (`LORO R2 = 0.372`, calibration slope `1.010`, `60/112` SEs reduced).
- **DLS-CPI & Prais Democratic/Plutocratic Indices:** Fixed-weight Laspeyres index combining the 10-pillar dignified basket shares with monthly PSA OpenSTAT COICOP CPI (`Jan 2021 - Nov 2026`, `71` months), reporting regional-weighted `2025->2026` inflation (`+5.78%`), HH-specific CoL microsimulation (`+3.78 pp` `P0_DLF` vs. uniform `+4.16 pp`), and TRAIN `PHP 250,000` bracket-creep exposure (`3.46%` of HHs).
- **Unified MVPF & WDRO Optimal Policy Portfolio:** Microsimulated on FIES-LFS 2025 (`N = 170,916`), adding Hendren & Sprung-Keyser (2020) Marginal Value of Public Funds (CRRA insurance WTP + 12% VAT & payroll fiscal externalities, zero `NaN`s on minimum wage via private-incidence welfare ratio `0.872` unweighted / `1.341` SW `gamma=1`) and Mohajerin Esfahani & Kuhn (2018) Wasserstein Distributionally Robust Optimization (`eps = 0.05`) via HiGHS LP across `180` region x decile cells.

## 10. v2.0 Frontier Econometric Extensions (Stages 02-06b)

- **Alkire-Foster `M0` & 30-Year IBTrACS Climate Surcharge (Stage 02):** Supplements Rao-Min DLS with censored headcount/intensity `M0` (`k=2`: `20.17%`, `k=3`: `16.08%`) and blends 65% 30-year NOAA IBTrACS wind-energy exposure (`531` Western North Pacific storms, 1995-2025, 150 km buffer) with 35% APIS 2022 coping fragility (national mean surcharge `2.36%`).
- **Diewert Superlative Indices, 128-Fork Spec Curve & RSD (Stage 04):** Computes chained Tornqvist/Fisher vs. Laspeyres across 35 strata (`+0.193 pp` 2021->2025 Laspeyres-Tornqvist bias), 2021-PPP `$3.00/$4.20/$8.30`, WB SPL (`PHP 41,407/pc/yr`), Prosperity Gap (`3.87`), full `2^7 = 128`-fork Simonsohn (2020) Spec Curve with PSU-cluster bootstrap (`B=200`, joint `p=0.0050`) and orthogonal ANOVA variance decomposition, and Davidson & Duclos (2013) Restricted Stochastic Dominance tests.
- **Spatial PPPs, WARP, Engel Audit, Cross-Survey Fusion & Dynamics (Stage 04b):**
  - *Spatial Parities:* Weighted CPD (`[0.873, 1.202]`), GEKS-Fisher, Deaton-Dupriez, and Amendola SPI (nominal Gini `0.4043` -> real `0.3900`).
  - *Arndt & Simler (2010) WARP:* Checks all `1,190` ordered stratum pairs (`26` strict violations; rank stability `rho = 1.0000`).
  - *Atkin et al. (2024 QJE) / Hamilton (2001) Pooled Quadratic Engel Audit:* Uses total food share (`w_food = FOOD/TOTEX`) with region FEs and quintile-by-year shifts (monotone slopes `-0.1243` Q1 to `-0.1468` Q5; implied unobserved CoL gap `2021->2025`: Q1 `+2.60%`, Q5 `+3.92%`).
  - *Brunckhorst et al. (2026) HiGHS LP Fusion:* Exact Frechet-Hoeffding bounds fusing `APIS 2022` (`>=2` DLS dep) and `FIES-LFS 2025` (sub-DLF) over 36 covariate cells (Joint `[9.85%, 38.73%]`, Union `[59.39%, 88.26%]`).
  - *Dang & Lanjouw (2023) Synthetic Panels (`2023->2025`, `rho=0.679`):* Chronic `32.98%`, upward escape `16.50%`, downward slippage `5.76%`, persistently dignified `44.76%`.
  - *Firpo, Fortin & Lemieux (2018) RIF-OLS Decomposition (`2023->2025`):* `P0_DLF` `-10.17 pp` (`-0.26 pp` composition, `-9.91 pp` structure).
- **Housing RIM, Revised 2025 SDG 3.8.2 & Vol. 2 Health OOP (Stage 05):** Adds Stone/Ballesteros Residual Income Shelter Poverty (`22.0%` renters / `29.0%` all HHs), Kutty housing-induced poverty (`0.04%`), Balcazar hedonic imputed-rent ratio (`2.316`), JMC 2025-001 4PH + `PHP 1,750/mo` HOA fees, Cylus normative CTP (`25.52%`), revised 2025 SDG 3.8.2 (`28.65%`), and FIES 2023 Vol. 2 OOP decomposition (`TOTAL_61*–64*`: CHE>10% `43.9%` medicines / `34.7%` inpatient).
- **Dual-Track PWD, LPW/Calvi Intrahousehold Shares & DML/DR-Learner (Stages 06 & 06b):**
  - *Dual-Track PWD:* Track 1 asset/housing SoL (`+8.13%`), moderate (`+8.51%`), severe (`+5.83%`), elderly (`+9.78%`), and Track 2 GSR adequacy (`+25%` mod, `+45%` sev, `+55%` child).
  - *LPW (2022 JPE) / Calvi (2020) Intrahousehold Shares:* Exact `100.00%` Vol. 2 join (`163,268/163,268` HHs) using assignable clothing incl. `TOTAL_3124` (infants). SAT-normalized predicted shares: Men `0.447`, Women `0.357`, Children `0.196` (Calvi `50+` women HHs: `-2.80 pp` female gap). Raw 2SLS children's slope (`-0.000354`) is reported transparently.
  - *Chernozhukov (2018) DML & Kennedy (2023) DR-Learner (5-fold PSU-grouped):* PWD Asset/Housing SoL `+7.76%` (`SE=1.78`, Q1 `+4.05%` to Q5 `+14.36%`); ECCD child `<6y` 2nd-earner effect `-1.29 pp` (`SE=0.24`).
  - *FFL (2018) RIF-OLS Wage Gaps:* Informal vs. formal median pay `-0.249` log pts (`-1.7%` unexplained).

## References

Anker, R., & Anker, M. (2017). *Living wages around the world: Manual for measurement*. Edward Elgar Publishing. https://doi.org/10.4337/9781786431462

Barlow, R. E., Bartholomew, D. J., Bremner, J. M., & Brunk, H. D. (1972). *Statistical inference under order restrictions: The theory and application of isotonic regression*. John Wiley & Sons.

Datt, G., & Ravallion, M. (1992). Growth and redistribution components of changes in poverty measures: A decomposition with applications to Brazil and India in the 1980s. *Journal of Development Economics*, *38*(2), 275-295. https://doi.org/10.1016/0304-3878(92)90001-P

Fay, R. E., III, & Herriot, R. A. (1979). Estimates of income for small places: An application of James-Stein procedures to census data. *Journal of the American Statistical Association*, *74*(366a), 269-277. https://doi.org/10.1080/01621459.1979.10482505

Foster, J., Greer, J., & Thorbecke, E. (1984). A class of decomposable poverty measures. *Econometrica*, *52*(3), 761-766. https://doi.org/10.2307/1913475

Lanjouw, P., & Ravallion, M. (1995). Poverty and household size. *The Economic Journal*, *105*(433), 1415-1434. https://doi.org/10.2307/2235108

Mitra, S., Palmer, M., Kim, H., Mont, D., & Groce, N. (2017). Extra costs of living with a disability: A review and agenda for research. *Disability and Health Journal*, *10*(4), 475-484. https://doi.org/10.1016/j.dhjo.2017.04.007

Rao, N. D., & Min, J. (2018). Decent living standards: Material prerequisites for human wellbeing. *Social Indicators Research*, *138*(1), 225-244. https://doi.org/10.1007/s11205-017-1650-0

Shorrocks, A. F. (2013). Decomposition procedures for distributional analysis: A unified framework based on the Shapley value. *The Journal of Economic Inequality*, *11*(1), 99-126. https://doi.org/10.1007/s10888-011-9214-z

Wagstaff, A., & van Doorslaer, E. (2003). Catastrophe and impoverishment in paying for health care: With applications to Vietnam 1993-1998. *Health Economics*, *12*(11), 921-933. https://doi.org/10.1002/hec.776

Zacharias, A. (2011). *The measurement of time and income poverty* (Working Paper No. 690). Levy Economics Institute of Bard College. https://www.levyinstitute.org/pubs/wp_690.pdf

Zaidi, A., & Burchardt, T. (2005). Comparing incomes when needs differ: Equivalization for the extra costs of disability in the U.K. *Review of Income and Wealth*, *51*(1), 89-114. https://doi.org/10.1111/j.1475-4991.2005.00146.x
