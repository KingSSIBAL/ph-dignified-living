# /// script
# requires-python = ">=3.11"
# dependencies = []
# ///
"""End-to-end orchestrator for the Philippine Dignified Living Cost & Living Wage v2.0 pipeline (Stages 01-09)."""
from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent


def _run(script: str, extra_args: list[str], use_uv: bool = False) -> None:
    cmd = (["uv", "run"] if use_uv else [sys.executable]) + [str(SCRIPT_DIR / script), *extra_args]
    print(f"\n>>> {' '.join(cmd)}")
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        raise SystemExit(f"Stage {script} failed with exit code {res.returncode}")


def _preview(path: Path) -> None:
    if not path.exists():
        print(f"  [MISSING] {path.name}")
        return
    with path.open(newline="", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    print(f"  [OK] {path.name} ({max(len(rows) - 1, 0)} rows)")


def main() -> None:
    p = argparse.ArgumentParser(description="Run Philippine Dignified Living Cost v2.0 pipeline (Stages 01-09).")
    p.add_argument("--depdev-dir", default=str(SCRIPT_DIR.parent), help="Root folder containing PSA PUF CSVs")
    p.add_argument("--out-dir", default=str(SCRIPT_DIR / "data" / "fetched"), help="Output directory")
    p.add_argument("--seed-from", default=None, help="Optional pre-fetched public cache directory")
    p.add_argument("--use-uv", dest="use_uv", action="store_true", default=None, help="Run all stages via uv run (default: auto-detect)")
    p.add_argument("--no-uv", dest="use_uv", action="store_false", help="Run all stages via current Python interpreter")
    p.add_argument("--skip-fetch", action="store_true", help="Skip seeding copy in Stage 01 (re-extract CPI/benchmarks only)")
    p.add_argument("--skip-external-fetch", action="store_true", help="Skip live HTTP downloads of Tier-1 external datasets in Stage 01")
    p.add_argument("--skip-figs", action="store_true", help="Skip Stage 08 figures and Stage 09 HTML sync")
    p.add_argument("--skip-doi-network", action="store_true", help="Reuse cached verified_dois.csv in Stage 09")
    p.add_argument("--site-url", default="", help="Optional GitHub Pages URL for og:image")
    args = p.parse_args()

    common = ["--depdev-dir", args.depdev_dir, "--out-dir", args.out_dir]
    s1 = ["--depdev-dir", args.depdev_dir, "--out-dir", args.out_dir]
    if args.skip_fetch:
        s1.append("--parse-only")
    elif args.seed_from:
        s1 += ["--seed-from", args.seed_from]
    if args.skip_external_fetch:
        s1.append("--skip-external-fetch")

    use_uv = (shutil.which("uv") is not None) if args.use_uv is None else args.use_uv
    _run("01_fetch_and_benchmarks.py", s1, use_uv=use_uv)
    _run("02_apis_dls_deprivation.py", common, use_uv=use_uv)
    _run("03_bottom_up_dignified_basket.py", common, use_uv=use_uv)
    _run("04_living_standards_ladder.py", common, use_uv=use_uv)
    _run("04b_spatial_fusion_and_dynamics.py", common, use_uv=use_uv)
    _run("05_housing_health_climate_shocks.py", common, use_uv=use_uv)
    _run("06_living_wage_and_archetypes.py", common, use_uv=use_uv)
    _run("06b_intrahousehold_dml_and_rif_wages.py", common, use_uv=use_uv)
    _run("07_sae_inflation_and_policy.py", common, use_uv=use_uv)

    if not args.skip_figs:
        _run("08_make_figures.py", ["--out-dir", args.out_dir], use_uv=use_uv)
        s9 = ["--out-dir", args.out_dir]
        if args.site_url:
            s9 += ["--site-url", args.site_url]
        if args.skip_doi_network:
            s9.append("--skip-doi-network")
        _run("09_sync_report.py", s9, use_uv=use_uv)

    out = Path(args.out_dir)
    print("\n=== v2.0 PIPELINE OUTPUT VERIFICATION ===")
    for fname in [
        "d1_cpi_coicop_regions.csv",
        "d1_regional_utility_tariffs_2025.csv",
        "d1_official_benchmarks_2025.csv",
        "e1_external_fetch_status.csv",
        "e1_openstat_census2024_112dom.csv",
        "e1_openstat_ows_2024.csv",
        "e1_openstat_pnha.csv",
        "e1_openstat_cmrpi.csv",
        "e1_phl_adm2_centroids_W.csv",
        "e1_meta_rwi_112dom.csv",
        "e1_cchain_geospatial_112dom.csv",
        "e1_ibtracs_30yr_hazard_112dom.csv",
        "e1_emdat_phl_summary.csv",
        "e1_bir_zonal_values_prov.csv",
        "e1_wb_pip_cohd_phl.csv",
        "e1_wb_jmp_wash_nutrition_phl.csv",
        "e1_bsp_rrepi_2016_2024.csv",
        "e1_mwss_ro_water_tariffs_2023_2026.csv",
        "e1_ltfrb_fare_matrices_2025_2026.csv",
        "e1_sakay_gtfs_summary.csv",
        "e1_ndhs_2022_regional_indicators.csv",
        "e1_ndhs_2022_spatial_112dom.csv",
        "e1_meralco_rates_2022_2026.csv",
        "e1_nea_ec_2024_2025.csv",
        "e1_philhealth_stats_2022_2026.csv",
        "d2_apis_dls_national.csv",
        "d2_apis_dls_regional.csv",
        "d2_apis_capability_curve.csv",
        "d2_apis_disaster_coping.csv",
        "d2_apis_dls_trends_19_22.csv",
        "d2_jmp_wash_calibration.csv",
        "d2_ndhs_apis_crosscheck.csv",
        "d2_nea_electrification_crosscheck.csv",
        "d3_vol2_granular_nonfood.csv",
        "d3_regional_dignified_basket.csv",
        "d3_national_pillar_summary.csv",
        "d3_anker_vs_bottomup_crosscheck.csv",
        "d3_external_benchmark_validation.csv",
        "d4_living_standards_ladder.csv",
        "d4_regional_dignity_shortfall.csv",
        "d4_dignity_shapley_decomp.csv",
        "d4_superlative_indices.csv",
        "d4_multiverse_sensitivity.csv",
        "d4_spec_curve_joint_inference.csv",
        "d4_spec_curve_variance_decomp.csv",
        "d4_stochastic_dominance_tests.csv",
        "d4b_spatial_price_parities.csv",
        "d4b_warp_utility_consistent_dlf.csv",
        "d4b_atkin_engel_welfare_audit.csv",
        "d4b_fused_apis_fies_dignity_bounds.csv",
        "d4b_synthetic_panel_mobility.csv",
        "d4b_rif_dignity_decomp_23_25.csv",
        "d5_housing_burden_and_4ph.csv",
        "d5_catastrophic_health_che.csv",
        "d5_che_vol2_decomposition.csv",
        "d5_philhealth_claims_oop_audit.csv",
        "d5_health_impoverishment_regions.csv",
        "d5_disaster_and_savings_resilience.csv",
        "d5_external_housing_disaster_benchmarks.csv",
        "d5_ndhs_health_access.csv",
        "d6_regional_living_wage.csv",
        "d6_wage_audit_by_sector_occ.csv",
        "d6_ows_anker_validation.csv",
        "d6_wage_benchmark_reconciliation.csv",
        "d6_time_overwork_dignity.csv",
        "d6_household_archetypes_18reg.csv",
        "d6_disability_extra_cost.csv",
        "d6b_intrahousehold_resource_shares.csv",
        "d6b_pwd_dml_dr_cate.csv",
        "d6b_eccd_care_elasticity_dr.csv",
        "d6b_rif_wage_gap_decomp.csv",
        "d7_sae_112_provinces.csv",
        "d7_cchain_12city_validation.csv",
        "d7_ndhs_spatial_sae_validation.csv",
        "d7_sae_diagnostics.csv",
        "d7_sae_summary.csv",
        "d7_dls_inflation_monthly.csv",
        "d7_inflation_inequality_by_rung.csv",
        "d7_dls_2026_projection.csv",
        "d7_2026_col_crisis_microsim.csv",
        "d7_policy_counterfactuals.csv",
        "d7_policy_mvpf_ranking.csv",
        "d7_wdro_optimal_policy_portfolio.csv",
        "verified_dois.csv",
    ]:
        _preview(out / fname)


if __name__ == "__main__":
    main()
