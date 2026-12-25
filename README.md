# Philippine Dignified Living Cost & Living Wage Audit (2021-2026, v2.0)

A reproducible analysis estimating the cost of a dignified life in the Philippines (2021-2026), built on the data and replication structure of [KingSSIBAL/ph-poverty-audit](https://github.com/KingSSIBAL/ph-poverty-audit).

The pipeline combines PSA household surveys: 499,213 FIES households (2021, 2023, 2025), 163,268 FIES 2023 Vol. 2 / FIES-LFS 2023 households (100.00% join), 170,916 merged FIES-LFS 2025 households (685,830 individuals), and 124,671 APIS households (2019, 2020, 2022). Beyond surveys, the build pulls 13 live external open data feeds: PSA OpenSTAT (`PO_2024`, `OWS`, `PNHA`, `CMRPI`), HDX `cod-ab-phl`, Meta `RWI`, `Project CCHAIN`, NOAA `IBTrACS` (531 storms), `EM-DAT`, HuggingFace `BIR Zonal Values`, WB `PIP` + `CoHD`, WB/JMP WASH & Nutrition, and Sakay `GTFS`. Seven local official agency sources supply 8 `OK_LOCAL` feeds (NDHS 2022 produces both regional and spatial-domain outputs): MWSS-RO CY 2023-2026 tariffs, 8 official LTFRB fare guide PDFs, BSP RREPI, DHS Program NDHS 2022 aggregates, Meralco 2022-2026 monthly rates archive (60 mos / 180 PDFs), NEA 2024-2025 Annual Reports (121 ECs), and PhilHealth Stats & Charts 2022-2026 1H (5 PDFs). Pricing and take-home pay use 2025 DOE regional LPG prices, DOLE-NWPC 2021-2025 minimum wage orders, and enacted 2025 Philippine statutory tax schedules. All academic DOIs returned HTTP 200 via Crossref (`data/fetched/verified_dois.csv`).

**Published Report & Interactive Calculator:**
- **Plain-English Summary (1-Page Takeaways):** [https://kingssibal.github.io/ph-dignified-living/summary.html](https://kingssibal.github.io/ph-dignified-living/summary.html)
- **Main Report (16 figures):** [https://kingssibal.github.io/ph-dignified-living/](https://kingssibal.github.io/ph-dignified-living/)
- **Interactive Calculator:** [https://kingssibal.github.io/ph-dignified-living/calculator.html](https://kingssibal.github.io/ph-dignified-living/calculator.html) (Dual-Track PWD, cooling, childcare, and Sept 2026 statutory hike toggles; zero server calls)
- Served from `docs/` via GitHub Pages alongside `summary.html`, `roadmap.html`, `manual-datasets.html`, `methodology.html`, `data-policy.html`, `bugs.html`, and `license.html`.

**Documentation & Companion Guides:**
- **Literature & Open Data Roadmap:** [LITERATURE_AND_DATA_ROADMAP.md](LITERATURE_AND_DATA_ROADMAP.md) (1959-2026 literature matrix & open data inventory)
- **NDHS 2022 (DHS Program):** `stage01_ndhs.py` aggregates local `PH*82DT`, `PHGE81FL`, and `PHGC81FL` files in `<LOCAL_DATA_DIR>` into domain and regional summaries only (raw files git-ignored). Outputs cross-check against APIS (`d2_ndhs_apis_crosscheck.csv`, `d5_ndhs_health_access.csv`) and feed Stage 07 Spatial SAR SAE (`e1_ndhs_2022_spatial_112dom.csv`, `d7_ndhs_spatial_sae_validation.csv`).
- **Manual Datasets Needed (Blocked/Restricted Portals):** [MANUAL_DATASETS_NEEDED.md](MANUAL_DATASETS_NEEDED.md) (clickable links for all WAF/403 & PSADA/registration datasets)

## Headline Results (v2.0 Build, 2025-2026)

| Metric | v2.0 Value | Benchmark / Notes |
| :--- | ---: | :--- |
| **Exact PSA `tab16` Pop. Poverty (`MEM_RFACT`)** | **9.73%** | Exact match (`2021`: `17.88%`, `2023`: `15.54%`, `2025` subs.: `2.02%`; diff `0.00 pp`) |
| **4-Pax Dignified Living Floor (Owner/RENTVAL)** | **PHP 21,808/mo** | Urban `PHP 23,515`, Rural `PHP 19,705` \| Renter `PHP 21,660`; Anker check `PHP 20,469` (`+6.54%`) |
| **4-Pax Shock-Resilient Line (SRL)** | **PHP 24,345/mo** | Includes 5% Anker + 30-yr IBTrACS/APIS climate surcharge (`2.36%`) + health tail + 6% savings |
| **Below Dignified Living Floor (`PCINC`, `theta=0.73`)** | **38.58%** | Deficit `PHP 686.9B/yr`; SRL `46.59%`; WB SPL `16.70%`; Prosperity Gap (`$28/d`) `3.87` |
| **128-Fork Spec Curve (Simonsohn 2020)** | **44.17% median** | Range `25.43%-61.89%` (`124/128` distinct, joint `p=0.0050`); ANOVA: `45.8%` metric, `33.5%` food, `17.7%` buffer |
| **APIS 2022 Material DLS & AF `M0`** | **61.21% core / 16.70% all-10** | Alkire-Foster `M0` (`k=2`): `20.17%` (`k=3`: `16.08%`); `531` WP storms (1995-2025) |
| **Cross-Survey LP Fusion (`APIS 22 <-> FIES 25`)** | **Joint `[9.77%, 38.58%]`** | Brunckhorst (2026) HiGHS LP bounds (CI point `24.4%`); Union `[59.39%, 88.20%]` |
| **Synthetic Panel Mobility (`2023 -> 2025`)** | **32.88% chronic** | Dang & Lanjouw (2023, `rho=0.680`): `16.50%` escape, `5.74%` slippage, `44.89%` secure |
| **National Gross Living Wage (`Emp. FTE = 1.57`)** | **PHP 15,172/mo** | `PHP 582/d` (@26.08d) vs. NWPC `PHP 13,344/mo` (`1.14x`); NCR `PHP 17,369/mo` (`0.997x`); `53.8%` earners below |
| **Time-Adjusted `LIMTIP-DLF` (Individual)** | **40.08%** | Pooled `39.09%` (`+1.50 pp` hidden gap; female time poverty `9.4%` vs. male `3.7%`) |
| **LPW/Calvi Intrahousehold Shares (Vol. 2)** | **M `0.447` / W `0.357` / C `0.196`** | `100.00%` Vol. 2 join (`163,268` HHs); HHs w/ `50+` women: `-2.80 pp` female share gap |
| **Housing RIM & Imputed-Rent Illusion** | **22.0% renter RIM** | All HH RIM `29.0%`; imputed-rent illusion `PSA +3.42 pp / DLF +6.81 pp`; Kutty `0.04%` |
| **Health Shocks (2025 Revised SDG 3.8.2)** | **28.65% / CHE10 4.90%** | Cylus `CTP40` `25.36%`; OOP pushes `2.07 pp` below DLF; Vol. 2 CHE>10% `43.9%` meds / `34.7%` inpatient |
| **PWD Extra Cost (Dual-Track + DML/DR-Learner)** | **`+2.19%` / `+7.76%` DML** | Asset/Housing SoL `+8.13%` (DML `+7.76%`, Q1 `+3.93%` to Q5 `+14.17%`); DR-ATT mod `+3.65%`, sev `+2.85%`; Track 2 GSR `+25%/+45%/+55%` |
| **Spatial SAR Fay-Herriot SAE (`112` domains)** | **65/112 SEs cut** | `rho=0.455` (`p=0.00117`), `LORO R2=0.532`, med CV `5.86% -> 5.52%`, external PO_2024+RWI+BIR+NDHS GIS |
| **DLS-CPI 2025->2026 & Crisis Microsim** | **`+5.78%` / `+3.75 pp` P0** | Regional-weighted `71` months; HH-specific `P0_DLF` shock `+3.75 pp` (vs. uniform `+4.15 pp`). Post-Sept-2026 statutory-shock constant-income stress test (holding 2025 nominal incomes flat): **`42.62%` (`42.6%`, `+4.04 pp` / `+4.0 pp`, `+333k` extra persons beyond CPI** from LTFRB `+11.3%` & MWSS `+6.0%`) |
| **Top MVPF Lever & Dignity Package** | **Fortif. `MVPF = inf`** | Fortif. already built into `38.58%` baseline (averted `-8.95 pp` / `10.2M` counterfactual gap); Levers 2-7 package: `-3.91 pp` (`4.45M` lifted, `PHP 391.7B/yr`, `SW-MVPF=1.43`); Lever 8b MW: `SW-MVPF=0.87` |

## Repository Structure (11-Stage v2.0 Pipeline)

```text
.
|-- dls_io.py                                # Loaders (incl. FIES-LFS 2023), Taylor SE, PAVA, path/SQL helpers
|-- ph_tax_2025.py                           # Exact 2025 SSS/PhilHealth/Pag-IBIG/TRAIN piecewise centavo tax engine
|-- scrape_meralco_rates.py                  # Public Meralco 2022-2026 rates archive PDF downloader (git-ignored raw cache)
|-- 01_fetch_and_benchmarks.py               # Stage 01 orchestrator: 13 live + 7 local sources (8 OK_LOCAL feeds) & ledger
|-- stage01_external.py                      # Stage 01 live Tier-1 API/HDX/NOAA/HuggingFace/WB/GTFS fetchers
|-- stage01_manual.py                        # Stage 01 local agency parser (MWSS-RO, LTFRB, BSP RREPI) & dispatcher
|-- stage01_ndhs.py                          # Stage 01 DHS NDHS 2022 HR/PR/IR & spatial GPS/GIS aggregate builder
|-- stage01_agencies.py                      # Stage 01 local agency parsers (Meralco, NEA 121 ECs, PhilHealth)
|-- 02_apis_dls_deprivation.py               # APIS 2019-2022 DLS, Alkire-Foster M0, PAVA curves & 30-yr IBTrACS climate
|-- 03_bottom_up_dignified_basket.py         # 10-pillar basket (35 strata), Vol. 2 items, cooling add-on, Anker/GLWC check
|-- 04_living_standards_ladder.py            # 5-rung ladder, Diewert superlative indices, 128-fork Spec Curve, RSD
|-- 04b_spatial_fusion_and_dynamics.py       # CPD/GEKS/Amendola PPPs, WARP, Atkin Engel, LP fusion, synth panel, RIF
|-- 05_housing_health_climate_shocks.py      # Stone/Ballesteros RIM, Kutty, 4PH+HOA, SDG 3.8.2 CHE, Vol. 2 OOP, resilience
|-- 06_living_wage_and_archetypes.py         # 18-reg LW & tax wedge, OWS check, indiv LIMTIP, 7 archetypes, Dual-Track PWD
|-- 06b_intrahousehold_dml_and_rif_wages.py  # LPW/Calvi resource shares, DML/DR-Learner PWD & ECCD, RIF-OLS wage gaps
|-- 07_sae_inflation_and_policy.py           # Spatial SAR FH SAE (GH-25, boot MSE) & DLS-CPI/2026 nowcast
|-- stage07_policy.py                        # Policy counterfactuals, unified MVPF & WDRO HiGHS LP module
|-- 08_make_figures.py                       # Renders 16 300-DPI PNGs (incl. PH 112-domain choropleth)
|-- 09_sync_report.py                        # Verifies Crossref DOIs & builds pure-ASCII docs/*.html
|-- stage09_calculator.py                    # Builds client-side interactive docs/calculator.html
|-- stage09_summary.py                       # Builds plain-English docs/summary.html
|-- run_all.py                               # End-to-end orchestrator (Stages 01-09 incl. 04b & 06b)
|-- requirements.txt                         # Python package dependencies
|-- tests/test_invariants.py                 # Automated invariance, tax-parity, security & publication-gate tests
|-- .github/workflows/ci.yml                 # GitHub Actions CI workflow
|-- data/fetched/                            # Frozen summary CSVs (d1..d7_*, d4b_*, d6b_*, e1_*, verified_dois.csv)
|-- data/external_cache/                     # Gitignored raw external downloads (>1 MB)
|-- data/manual/                             # Gitignored drop-in folder for WAF/403 & PSADA manual downloads
|-- docs/                                    # GitHub Pages report, calculator.html, roadmap/manual pages, 16 figures
|-- LITERATURE_AND_DATA_ROADMAP.md           # Literature & 3-tier open data matrix
|-- MANUAL_DATASETS_NEEDED.md                # Clickable links for every blocked/restricted dataset
|-- METHODOLOGY.md                           # Full v2.0 equations, statutory schedules & references
|-- DATA_POLICY.md                           # PSA PSADA compliance, non-bypass policy & Tier-1 provenance
|-- bugs.md                                  # Multi-pass code, schema, statistical & DOI audit log
`-- LICENSE                                  # MIT (code) / CC-BY-4.0 (docs/ report, figures & data/fetched/ derived CSVs)
```

## Quickstart

```powershell
# 1. Regenerate all 16 figures + docs/*.html from frozen CSVs (no microdata needed)
uv run "./08_make_figures.py"
python "./09_sync_report.py" --skip-doi-network

# 2. Run the full v2.0 pipeline from local PSA PUFs in <LOCAL_DATA_DIR>
python "./run_all.py" --depdev-dir "<LOCAL_DATA_DIR>" --skip-external-fetch
```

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
