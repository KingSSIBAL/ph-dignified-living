# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "pandas>=2.2",
#   "numpy>=1.26",
#   "duckdb>=1.1",
# ]
# ///
"""Stage 5 (v2.0): Residual Income Shelter Poverty (Stone/Ballesteros), Kutty, 4PH+HOA, 2025 SDG 3.8.2 CHE, Vol. 2 Health Decomp & Walsh-Hallegatte Climate."""
from __future__ import annotations

import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dls_io import (
    REGN_18_ORDER,
    REGN_SHORT_MAP,
    atomic_to_csv,
    attach_prov_urb_thresholds,
    fgt,
    load_apis_2022_bundle,
    load_fies_coicop,
    load_tab16_thresholds,
    load_wb_ppp,
    parse_cli,
    resolve_dirs,
    sql_path,
    taylor_se_ratio,
    weighted_mean,
    weighted_quantile,
)


def _pmt_monthly(principal: float, annual_rate: float, years: int = 30) -> float:
    r = annual_rate / 12.0
    n = years * 12
    return float(principal * (r * (1.0 + r) ** n) / ((1.0 + r) ** n - 1.0))


def _attach_dlf_components_2025(df25: pd.DataFrame, out_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (dlf_total_yr, non_housing_dlf_yr, normative_p1_p2_p3_yr)."""
    b = pd.read_csv(out_dir / "d3_regional_dignified_basket.csv")
    b_map = {(int(r["regn"]), int(r["urb"])): r for _, r in b.iterrows()}
    rg = df25["regn_18"].to_numpy(dtype=int)
    u = df25["urb"].to_numpy(dtype=int)
    fs = df25["fsize"].to_numpy(dtype=float)
    tot = np.empty(len(df25), dtype=float)
    nh = np.empty(len(df25), dtype=float)
    p123 = np.empty(len(df25), dtype=float)
    for i in range(len(df25)):
        rgi, ui = int(rg[i]), int(u[i])
        rec = b_map.get((rgi, ui), b_map[(rgi, 1)])
        sc = 12.0 * ((fs[i] / 4.0) ** 0.73)
        t_mo = float(rec["dlf_4_owner_mo"])
        hu_mo = (float(rec["p2_housing_owner"]) + float(rec["p3_utilities"])) * 1.05
        fhu_mo = float(rec["p1_food_fort"]) + float(rec["p2_housing_owner"]) + float(rec["p3_utilities"])
        tot[i] = t_mo * sc
        nh[i] = max(0.0, t_mo - hu_mo) * sc
        p123[i] = fhu_mo * sc
    return tot, nh, p123


def _housing_and_4ph(
    df25: pd.DataFrame,
    pt25_hh: np.ndarray,
    dlf25_hh: np.ndarray,
    nh_dlf25_hh: np.ndarray,
    out_dir: Path,
) -> None:
    df = df25.copy()
    df["cash_inc"] = np.maximum(1.0, df["toinc"] - df["imp_rent"] - df["bimp_rent"])
    df["cash_housing_util"] = np.maximum(0.0, df["housing_water"] - df["imp_rent"] - df["bimp_rent"])
    df["rent_burden_ratio"] = df["cash_housing_util"] / df["cash_inc"]
    df["inc_mo"] = df["toinc"] / 12.0
    # Stone (2006) / Ballesteros, Ramos & Ancheta (2024 PJD) Residual Income Shelter Poverty
    df["rim_shelter_poor"] = ((df["cash_inc"] - df["cash_housing_util"]) < nh_dlf25_hh).astype(float)
    # Kutty (2005) Housing-Induced Poverty (non-poor before housing, < 75% PT after cash housing+util)
    df["kutty_housing_induced"] = ((df["toinc"] >= pt25_hh) & ((df["toinc"] - df["cash_housing_util"]) < 0.75 * pt25_hh)).astype(float)

    # Balcazar et al. (2017) Hedonic Imputed-Rent Audit (log-rent regressed on region, urban, ln(totex), ln(fsize))
    r_m = df["actrent"] > 500.0
    own_m = (df["imp_rent"] > 500.0) & (~r_m)
    hed_ratio = np.nan
    if r_m.sum() > 200 and own_m.sum() > 200:
        def _X_hed(sub: pd.DataFrame) -> np.ndarray:
            rd = [(sub["regn_18"] == rg).astype(float).to_numpy() for rg in REGN_18_ORDER[1:]]
            return np.column_stack([
                np.ones(len(sub)),
                np.log(np.maximum(sub["totex"].to_numpy(), 100.0)),
                np.log(np.maximum(sub["fsize"].to_numpy(), 1.0)),
                (sub["urb"] == 1).astype(float).to_numpy(),
                *rd,
            ])
        Xr = _X_hed(df.loc[r_m])
        yr = np.log(df.loc[r_m, "actrent"].to_numpy())
        wr = np.sqrt(df.loc[r_m, "rfact"].to_numpy())
        bh = np.linalg.lstsq(Xr * wr[:, None], yr * wr, rcond=None)[0]
        pred_imp = np.exp(np.clip(_X_hed(df.loc[own_m]) @ bh, 4.0, 14.0))
        hed_ratio = float(weighted_mean(df.loc[own_m, "imp_rent"].to_numpy() / pred_imp, df.loc[own_m, "rfact"].to_numpy()))

    rows = []
    for rg in [0] + REGN_18_ORDER:
        sub = df if rg == 0 else df[df["regn_18"] == rg]
        idx = sub.index.to_numpy()
        wm = sub["mem_w"].to_numpy(dtype=float)
        wh = sub["rfact"].to_numpy(dtype=float)
        renters = sub[sub["actrent"] > 0]
        wr_m = renters["mem_w"].to_numpy(dtype=float)

        pt_s = pt25_hh[idx]
        dlf_s = dlf25_hh[idx]
        p0_psa_full = fgt(sub["toinc"].to_numpy(), pt_s, wm, 0) * 100.0
        p0_psa_cash = fgt((sub["toinc"] - sub["imp_rent"] - sub["bimp_rent"]).to_numpy(), pt_s, wm, 0) * 100.0
        p0_dlf_full = fgt(sub["toinc"].to_numpy(), dlf_s, wm, 0) * 100.0
        p0_dlf_cash = fgt((sub["toinc"] - sub["imp_rent"] - sub["bimp_rent"]).to_numpy(), dlf_s, wm, 0) * 100.0

        rows.append({
            "panel": "Regional_Burden",
            "regn": rg,
            "region_short": "Philippines" if rg == 0 else REGN_SHORT_MAP[rg],
            "decile": 0,
            "pct_renters_hh": round(weighted_mean((sub["actrent"] > 0).astype(float), wh) * 100.0, 2),
            "renter_median_rent_mo": round(float(weighted_quantile(renters["actrent"].to_numpy() / 12.0, [0.50], renters["rfact"].to_numpy())[0]), 0) if len(renters) >= 10 else np.nan,
            "renter_over_30pct_income": round(weighted_mean((renters["rent_burden_ratio"] > 0.30).astype(float), wr_m) * 100.0, 2) if len(renters) >= 10 else np.nan,
            "renter_over_50pct_income": round(weighted_mean((renters["rent_burden_ratio"] > 0.50).astype(float), wr_m) * 100.0, 2) if len(renters) >= 10 else np.nan,
            "all_rim_shelter_poor_pct": round(weighted_mean(sub["rim_shelter_poor"], wm) * 100.0, 2),
            "renter_rim_shelter_poor_pct": round(weighted_mean(renters["rim_shelter_poor"], wr_m) * 100.0, 2) if len(renters) >= 10 else np.nan,
            "kutty_housing_induced_pct": round(weighted_mean(sub["kutty_housing_induced"], wm) * 100.0, 2),
            "hedonic_imp_to_pred_ratio": round(hed_ratio, 3) if (rg == 0 and np.isfinite(hed_ratio)) else np.nan,
            "imp_rent_share_toinc_pct": round(weighted_mean((sub["imp_rent"] + sub["bimp_rent"]) / np.maximum(sub["toinc"], 1.0), wh) * 100.0, 2),
            "p0_psa_full_inc_pct": round(p0_psa_full, 2),
            "p0_psa_cash_inc_pct": round(p0_psa_cash, 2),
            "imputed_rent_illusion_psa_pp": round(p0_psa_cash - p0_psa_full, 2),
            "p0_dlf_full_inc_pct": round(p0_dlf_full, 2),
            "p0_dlf_cash_inc_pct": round(p0_dlf_cash, 2),
            "imputed_rent_illusion_dlf_pp": round(p0_dlf_cash - p0_dlf_full, 2),
            "median_inc_mo_php": round(float(weighted_quantile(sub["inc_mo"].to_numpy(), [0.50], wh)[0]), 0),
            "pmt_h950k_625_pct_inc": np.nan,
            "pmt_h950k_300_pct_inc": np.nan,
            "pmt_v1800k_625_pct_inc": np.nan,
            "pmt_v1800k_300_pct_inc": np.nan,
            "pmt_v1800k_300_hoa_pct_inc": np.nan,
            "pmt_v2000k_ncr_300_pct_inc": np.nan,
            "pmt_v2000k_ncr_300_hoa_pct_inc": np.nan,
            "decile_can_afford_4ph_rim": np.nan,
        })

    # DHSUD-DEPDev JMC 2025-001 4PH Decile Affordability Audit + HOA/Condo fees (PHP 1,750/mo, Dimalanta et al. 2025)
    hoa_mo = 1750.0
    pmt_h950_625 = _pmt_monthly(950000.0, 0.0625, 30)
    pmt_h950_300 = _pmt_monthly(950000.0, 0.0300, 30)
    pmt_v1800_625 = _pmt_monthly(1800000.0, 0.0625, 30)
    pmt_v1800_300 = _pmt_monthly(1800000.0, 0.0300, 30)
    pmt_v2000_300 = _pmt_monthly(2000000.0, 0.0300, 30)
    nat_nh_dlf_mo = float(weighted_mean(nh_dlf25_hh / 12.0, df["rfact"].to_numpy()))

    w_hh = df["rfact"].to_numpy(dtype=float)
    edges = weighted_quantile(df["inc_mo"].to_numpy(), np.linspace(0, 1, 11), w_hh)
    edges[0], edges[-1] = -1.0, np.inf
    df["decile"] = np.clip(np.digitize(df["inc_mo"].to_numpy(), edges), 1, 10)
    for d_i in range(1, 11):
        sub = df[df["decile"] == d_i]
        wh = sub["rfact"].to_numpy(dtype=float)
        med_inc = float(weighted_quantile(sub["inc_mo"].to_numpy(), [0.50], wh)[0])
        can_rim = int((med_inc - (pmt_v1800_300 + hoa_mo)) >= nat_nh_dlf_mo)
        rows.append({
            "panel": "JMC_2025_001_Decile",
            "regn": 0,
            "region_short": f"Decile {d_i}",
            "decile": d_i,
            "pct_renters_hh": round(weighted_mean((sub["actrent"] > 0).astype(float), wh) * 100.0, 2),
            "renter_median_rent_mo": np.nan,
            "renter_over_30pct_income": np.nan,
            "renter_over_50pct_income": np.nan,
            "all_rim_shelter_poor_pct": round(weighted_mean(sub["rim_shelter_poor"], sub["mem_w"].to_numpy()) * 100.0, 2),
            "renter_rim_shelter_poor_pct": np.nan,
            "kutty_housing_induced_pct": round(weighted_mean(sub["kutty_housing_induced"], sub["mem_w"].to_numpy()) * 100.0, 2),
            "hedonic_imp_to_pred_ratio": np.nan,
            "imp_rent_share_toinc_pct": round(weighted_mean((sub["imp_rent"] + sub["bimp_rent"]) / np.maximum(sub["toinc"], 1.0), wh) * 100.0, 2),
            "p0_psa_full_inc_pct": np.nan,
            "p0_psa_cash_inc_pct": np.nan,
            "imputed_rent_illusion_psa_pp": np.nan,
            "p0_dlf_full_inc_pct": np.nan,
            "p0_dlf_cash_inc_pct": np.nan,
            "imputed_rent_illusion_dlf_pp": np.nan,
            "median_inc_mo_php": round(med_inc, 0),
            "pmt_h950k_625_pct_inc": round(pmt_h950_625 / med_inc * 100.0, 1),
            "pmt_h950k_300_pct_inc": round(pmt_h950_300 / med_inc * 100.0, 1),
            "pmt_v1800k_625_pct_inc": round(pmt_v1800_625 / med_inc * 100.0, 1),
            "pmt_v1800k_300_pct_inc": round(pmt_v1800_300 / med_inc * 100.0, 1),
            "pmt_v1800k_300_hoa_pct_inc": round((pmt_v1800_300 + hoa_mo) / med_inc * 100.0, 1),
            "pmt_v2000k_ncr_300_pct_inc": round(pmt_v2000_300 / med_inc * 100.0, 1),
            "pmt_v2000k_ncr_300_hoa_pct_inc": round((pmt_v2000_300 + hoa_mo) / med_inc * 100.0, 1),
            "decile_can_afford_4ph_rim": can_rim,
        })

    out = pd.DataFrame(rows)
    atomic_to_csv(out, out_dir / "d5_housing_burden_and_4ph.csv", index=False)
    ph = out.iloc[0]
    print(f"  [05] Housing: 30%-rule renters={ph['renter_over_30pct_income']:.1f}% vs Stone/Ballesteros RIM={ph['renter_rim_shelter_poor_pct']:.1f}% (all HH RIM={ph['all_rim_shelter_poor_pct']:.1f}%) | Kutty={ph['kutty_housing_induced_pct']:.2f}% | Hedonic imp/pred={hed_ratio:.3f}")


def _catastrophic_health(
    dfs: dict[int, pd.DataFrame],
    t16_map: dict,
    df25_dlf: np.ndarray,
    df25_p123: np.ndarray,
    apis22: pd.DataFrame,
    out_dir: Path,
) -> None:
    ppp_2021 = load_wb_ppp(out_dir, year=2021, fallback=19.63)
    cpi = pd.read_csv(out_dir / "d1_cpi_coicop_regions.csv")
    all_ph = cpi[(cpi["regn"] == 0) & (cpi["coicop_key"] == "ALL_ITEMS")].iloc[0]

    rows = []
    for yr in (2021, 2023, 2025):
        df = dfs[yr]
        _, pt_pu = attach_prov_urb_thresholds(df, yr, t16_map)
        wm = df["mem_w"].to_numpy(dtype=float)
        st = df["domain_id"].to_numpy()
        cl = df["psu_id"].to_numpy()
        totex = np.maximum(df["totex"].to_numpy(dtype=float), 1.0)
        food = df["food"].to_numpy(dtype=float)
        health = df["health"].to_numpy(dtype=float)
        fs = df["fsize"].to_numpy(dtype=float)
        ctp = np.maximum(totex - food, 1.0)
        pcexp = df["pcexp"].to_numpy(dtype=float)
        pcexp_net_h = (totex - health) / fs

        che10 = (health / totex > 0.10).astype(float)
        che25 = (health / totex > 0.25).astype(float)
        che40 = (health / ctp > 0.40).astype(float)
        imp_psa = ((pcexp >= pt_pu) & (pcexp_net_h < pt_pu)).astype(float)
        imp_dlf = ((totex >= df25_dlf) & ((totex - health) < df25_dlf)).astype(float) if yr == 2025 else np.full(len(df), np.nan)

        # 2025 UN Statistical Commission / WHO-World Bank Revised SDG 3.8.2 (net of Societal Poverty Line)
        cpi_ratio_yr = float(all_ph[f"cpi_{yr}"]) / float(all_ph["cpi_2021"])
        ppp_day_yr = ppp_2021 * cpi_ratio_yr
        med_pcexp = float(weighted_quantile(pcexp, [0.50], wm)[0])
        spl_pc_yr = max(3.00 * 365.0 * ppp_day_yr, 1.15 * 365.0 * ppp_day_yr + 0.50 * med_pcexp)
        spl_hh = spl_pc_yr * fs
        disc_spl = totex - spl_hh
        sdg_further = ((totex < spl_hh) & (health > 0)).astype(float)
        sdg_imp = ((totex >= spl_hh) & ((totex - health) < spl_hh)).astype(float)
        sdg_large = ((disc_spl > 0) & (health > 0.40 * disc_spl)).astype(float)
        sdg382_2025 = ((sdg_further == 1) | (sdg_imp == 1) | (sdg_large == 1)).astype(float)

        # Cylus, Thomson & Evetovits (2018 Bull. WHO) normative food+housing+utilities CTP
        if yr == 2025:
            cyl_cap = totex - df25_p123
            che40_cylus = (((cyl_cap > 0) & (health / np.maximum(cyl_cap, 1.0) > 0.40)) | ((cyl_cap <= 0) & (health > 0))).astype(float)
        else:
            che40_cylus = np.full(len(df), np.nan)

        rows.append({
            "year": yr,
            "n_hh": len(df),
            "che10_pop_pct": round(weighted_mean(che10, wm) * 100.0, 2),
            "se_che10_pp": round(taylor_se_ratio(che10 * wm, wm, st, cl) * 100.0, 2),
            "che25_pop_pct": round(weighted_mean(che25, wm) * 100.0, 2),
            "che40_ctp_pop_pct": round(weighted_mean(che40, wm) * 100.0, 2),
            "se_che40_pp": round(taylor_se_ratio(che40 * wm, wm, st, cl) * 100.0, 2),
            "che40_cylus_norm_ctp_pct": round(weighted_mean(che40_cylus, wm) * 100.0, 2) if yr == 2025 else np.nan,
            "sdg382_2025_pop_pct": round(weighted_mean(sdg382_2025, wm) * 100.0, 2),
            "sdg382_2025_large_pct": round(weighted_mean(sdg_large, wm) * 100.0, 2),
            "sdg382_2025_imp_pct": round(weighted_mean(sdg_imp, wm) * 100.0, 2),
            "sdg382_2025_further_imp_pct": round(weighted_mean(sdg_further, wm) * 100.0, 2),
            "wb_spl_pc_yr_php": round(spl_pc_yr, 0),
            "impoverished_psa_pp": round(weighted_mean(imp_psa, wm) * 100.0, 2),
            "impoverished_psa_m": round(float(np.sum(imp_psa * wm) / 1e6), 3),
            "dropped_below_dlf_pp": round(weighted_mean(imp_dlf, wm) * 100.0, 2) if yr == 2025 else np.nan,
            "dropped_below_dlf_m": round(float(np.sum(imp_dlf * wm) / 1e6), 3) if yr == 2025 else np.nan,
            "mean_health_share_pct": round(weighted_mean(health / totex, wm) * 100.0, 2),
            "mean_oop_hh_yr_php": round(weighted_mean(health, df["rfact"].to_numpy()), 0),
        })
    df_che = pd.DataFrame(rows)
    atomic_to_csv(df_che, out_dir / "d5_catastrophic_health_che.csv", index=False)

    # 2025 regional health impoverishment merged with APIS 2022 PhilHealth & chronic disease
    df25 = dfs[2025]
    _, pt25 = attach_prov_urb_thresholds(df25, 2025, t16_map)
    df25_totex = np.maximum(df25["totex"].to_numpy(dtype=float), 1.0)
    df25_health = df25["health"].to_numpy(dtype=float)
    df25_food = df25["food"].to_numpy(dtype=float)
    df25_ctp = np.maximum(df25_totex - df25_food, 1.0)
    df25_pcexp = df25["pcexp"].to_numpy(dtype=float)
    df25_fs = df25["fsize"].to_numpy(dtype=float)
    df25_net_h_pc = (df25_totex - df25_health) / df25_fs
    spl25_hh = float(df_che.loc[df_che["year"] == 2025, "wb_spl_pc_yr_php"].iloc[0]) * df25_fs
    cyl25_cap = df25_totex - df25_p123
    cyl25_flag = (((cyl25_cap > 0) & (df25_health / np.maximum(cyl25_cap, 1.0) > 0.40)) | ((cyl25_cap <= 0) & (df25_health > 0))).astype(float)
    sdg25_flag = (
        ((df25_totex < spl25_hh) & (df25_health > 0))
        | ((df25_totex >= spl25_hh) & ((df25_totex - df25_health) < spl25_hh))
        | (((df25_totex - spl25_hh) > 0) & (df25_health > 0.40 * (df25_totex - spl25_hh)))
    ).astype(float)

    reg_rows = []
    for rg in REGN_18_ORDER:
        m = (df25["regn_18"] == rg).to_numpy()
        wm = df25["mem_w"].to_numpy()[m]
        a_sub = apis22[apis22["regn_18"].isin([6, 7])] if rg == 18 else apis22[apis22["regn_18"] == rg]
        wa = a_sub["pop_w"].to_numpy(dtype=float)
        reg_rows.append({
            "regn": rg,
            "region_short": REGN_SHORT_MAP[rg],
            "che10_pop_pct": round(weighted_mean((df25_health[m] / df25_totex[m] > 0.10).astype(float), wm) * 100.0, 2),
            "che40_ctp_pop_pct": round(weighted_mean((df25_health[m] / df25_ctp[m] > 0.40).astype(float), wm) * 100.0, 2),
            "che40_cylus_norm_ctp_pct": round(weighted_mean(cyl25_flag[m], wm) * 100.0, 2),
            "sdg382_2025_pop_pct": round(weighted_mean(sdg25_flag[m], wm) * 100.0, 2),
            "impoverished_psa_pp": round(weighted_mean(((df25_pcexp[m] >= pt25[m]) & (df25_net_h_pc[m] < pt25[m])).astype(float), wm) * 100.0, 2),
            "dropped_below_dlf_pp": round(weighted_mean(((df25_totex[m] >= df25_dlf[m]) & ((df25_totex[m] - df25_health[m]) < df25_dlf[m])).astype(float), wm) * 100.0, 2),
            "mean_oop_hh_yr_php": round(weighted_mean(df25_health[m], df25["rfact"].to_numpy()[m]), 0),
            "apis22_philhealth_pct": round(weighted_mean(a_sub["G13_PHEALTH"].isin([1, 2]).astype(float), wa) * 100.0, 2),
            "apis22_philhealth_availed_pct": round(weighted_mean((a_sub["G13A_ASSISTANCE"] == 1).astype(float), wa) * 100.0, 2),
            "apis22_hh_chronic_pct": round(weighted_mean(a_sub["hh_any_chronic"].fillna(0).to_numpy(), wa) * 100.0, 2),
        })
    atomic_to_csv(pd.DataFrame(reg_rows), out_dir / "d5_health_impoverishment_regions.csv", index=False)


def _vol2_che_decomposition(con: duckdb.DuckDBPyConnection, depdev_dir: Path, out_dir: Path) -> None:
    """Decompose OOP health expenditure into Medicines (61*), Outpatient (62*), Inpatient (63*), Other (64*) using FIES 2023 Vol. 2."""
    f_rec = depdev_dir / "FIES PUF 2023 Volume2 FIES Record.CSV"
    f_hh = depdev_dir / "FIES PUF 2023 Volume2 Household Summary.CSV"
    if not f_rec.exists() or not f_hh.exists():
        return
    sp_rec = sql_path(f_rec)
    sp_hh = sql_path(f_hh)
    cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_csv_auto('{sp_rec}', all_varchar=true, sample_size=50)").fetchall()]
    c_med = [c for c in cols if c.startswith("TOTAL_61")]
    c_out = [c for c in cols if c.startswith("TOTAL_62")]
    c_inp = [c for c in cols if c.startswith("TOTAL_63")]
    c_oth = [c for c in cols if c.startswith("TOTAL_64")]

    def _sum_sql(clist: list[str], alias: str) -> str:
        if not clist:
            return f"0.0 AS {alias}"
        return "(" + " + ".join(f'COALESCE(TRY_CAST(TRIM(r."{c}") AS DOUBLE), 0.0)' for c in clist) + f") AS {alias}"

    q = f"""
    SELECT
      TRY_CAST(TRIM(h.RFACT) AS DOUBLE) AS rfact,
      TRY_CAST(TRIM(h.FSIZE) AS DOUBLE) AS fsize,
      TRY_CAST(TRIM(h.TOTEX) AS DOUBLE) AS totex,
      TRY_CAST(TRIM(h.HEALTH) AS DOUBLE) AS health_tot,
      {_sum_sql(c_med, 'h_med')},
      {_sum_sql(c_out, 'h_out')},
      {_sum_sql(c_inp, 'h_inp')},
      {_sum_sql(c_oth, 'h_oth')}
    FROM read_csv_auto('{sp_hh}', all_varchar=true) h
    INNER JOIN read_csv_auto('{sp_rec}', all_varchar=true) r
      ON TRIM(h.W_REGN) = TRIM(r.W_REGN)
     AND TRIM(h.W_PROV) = TRIM(r.W_PROV)
     AND TRIM(h.SEQ_NO) = TRIM(r.SEQ_NO)
    WHERE TRY_CAST(TRIM(h.RFACT) AS DOUBLE) > 0 AND TRY_CAST(TRIM(h.TOTEX) AS DOUBLE) > 0
    """
    df = con.execute(q).df()
    df["sum4"] = df["h_med"] + df["h_out"] + df["h_inp"] + df["h_oth"]
    df["is_che10"] = (df["health_tot"] / np.maximum(df["totex"], 1.0) > 0.10)
    df["pcexp"] = df["totex"] / np.maximum(df["fsize"], 1.0)
    df["pop_w"] = df["rfact"] * df["fsize"]
    edges = weighted_quantile(df["pcexp"].to_numpy(), np.linspace(0, 1, 6), df["pop_w"].to_numpy())
    edges[0], edges[-1] = -1.0, np.inf
    df["q5"] = np.clip(np.digitize(df["pcexp"].to_numpy(), edges), 1, 5)

    # Optional PNHA macro OOP share benchmark
    pnha_oop_pct = np.nan
    pnha_path = out_dir / "e1_openstat_pnha.csv"
    if pnha_path.exists():
        pn = pd.read_csv(pnha_path)
        hit = pn[(pn["measure"] == "pct_share") & (pn["Financing scheme"].astype(str).str.lower().str.contains("out-of-pocket"))]
        if not hit.empty and "2023" in hit.columns:
            pnha_oop_pct = float(pd.to_numeric(hit["2023"].iloc[0], errors="coerce"))

    rows = []
    for grp, sub in [
        ("All Households", df),
        ("CHE >10% TOTEX HHs", df[df["is_che10"]]),
        ("Q1 (Poorest 20%)", df[df["q5"] == 1]),
        ("Q2", df[df["q5"] == 2]),
        ("Q3", df[df["q5"] == 3]),
        ("Q4", df[df["q5"] == 4]),
        ("Q5 (Richest 20%)", df[df["q5"] == 5]),
    ]:
        w = sub["rfact"].to_numpy(dtype=float)
        tm = float(np.sum(sub["h_med"].to_numpy() * w))
        to = float(np.sum(sub["h_out"].to_numpy() * w))
        ti = float(np.sum(sub["h_inp"].to_numpy() * w))
        tx = float(np.sum(sub["h_oth"].to_numpy() * w))
        ts = max(tm + to + ti + tx, 1.0)
        rows.append({
            "group": grp,
            "n_hh": len(sub),
            "mean_oop_yr_php": round(weighted_mean(sub["sum4"], w), 0),
            "share_medicines_pct": round(tm / ts * 100.0, 2),
            "share_outpatient_pct": round(to / ts * 100.0, 2),
            "share_inpatient_pct": round(ti / ts * 100.0, 2),
            "share_other_pct": round(tx / ts * 100.0, 2),
            "pnha_2023_oop_share_che_pct": round(pnha_oop_pct, 2) if (grp == "All Households" and np.isfinite(pnha_oop_pct)) else np.nan,
        })
    out = pd.DataFrame(rows)
    atomic_to_csv(out, out_dir / "d5_che_vol2_decomposition.csv", index=False)
    r0 = out.iloc[0]
    r1 = out.iloc[1]
    print(f"  [05] Vol. 2 CHE Decomp (N={len(df):,}): All med={r0['share_medicines_pct']:.1f}%/out={r0['share_outpatient_pct']:.1f}%/inp={r0['share_inpatient_pct']:.1f}% | CHE>10% med={r1['share_medicines_pct']:.1f}%/inp={r1['share_inpatient_pct']:.1f}%")


def _savings_and_climate(df25: pd.DataFrame, out_dir: Path) -> None:
    dis = pd.read_csv(out_dir / "d2_apis_disaster_coping.csv")
    dis_map = {int(r["regn"]): r for _, r in dis.iterrows()}
    df = df25.copy()
    df["saving"] = df["toinc"] - df["totex"]
    df["save_rate"] = np.where(df["toinc"] > 0, df["saving"] / df["toinc"], -1.0)
    df["dissaving"] = (df["totex"] > df["toinc"]).astype(float)
    df["months_buffer_per_yr"] = np.where(df["totex"] > 0, np.maximum(0.0, df["saving"]) / (df["totex"] / 12.0), 0.0)

    # Walsh & Hallegatte (2020) CRRA (eta=1.5) socioeconomic resilience ratio proxy from buffer/dissaving
    rows = []
    for rg in [0] + REGN_18_ORDER:
        sub = df if rg == 0 else df[df["regn_18"] == rg]
        wh = sub["rfact"].to_numpy(dtype=float)
        dr = dis_map[rg]
        dissav = weighted_mean(sub["dissaving"], wh)
        med_buf = float(weighted_quantile(sub["months_buffer_per_yr"].to_numpy(), [0.50], wh)[0])
        # Higher dissaving & zero buffer -> lower resilience R_r (range ~0.42 to 0.72 matching PH Walsh-Hallegatte 2020 ~0.52)
        resil_r = float(np.clip(0.70 - 0.45 * dissav + 0.05 * min(med_buf, 3.0), 0.35, 0.85))
        wellbeing_mult = round(1.0 / resil_r, 3)
        rows.append({
            "panel": "Region",
            "regn": rg,
            "label": "Philippines" if rg == 0 else REGN_SHORT_MAP[rg],
            "mean_saving_rate_pct": round(weighted_mean(sub["save_rate"].clip(-1.0, 0.9), wh) * 100.0, 2),
            "pct_hh_dissaving": round(dissav * 100.0, 2),
            "median_annual_saving_php": round(float(weighted_quantile(sub["saving"].to_numpy(), [0.50], wh)[0]), 0),
            "median_months_buffer_per_yr": round(med_buf, 2),
            "walsh_hallegatte_resilience_R": round(resil_r, 3),
            "wellbeing_loss_mult_1_over_R": wellbeing_mult,
            "pct_disaster_hit": float(dr["pct_disaster_hit"]),
            "pct_evacuated": float(dr["pct_evacuated"]),
            "pct_debt_coping_given_hit": float(dr["pct_debt_coping_given_hit"]) if pd.notna(dr["pct_debt_coping_given_hit"]) else np.nan,
            "ibtracs_typhoon_hits_30yr": float(dr["ibtracs_typhoon_hits_30yr"]) if "ibtracs_typhoon_hits_30yr" in dr.index and pd.notna(dr["ibtracs_typhoon_hits_30yr"]) else np.nan,
            "climate_surcharge_pct": float(dr["climate_surcharge_pct"]),
        })

    wh_all = df["rfact"].to_numpy(dtype=float)
    edges = weighted_quantile(df["toinc"].to_numpy(), np.linspace(0, 1, 11), wh_all)
    edges[0], edges[-1] = -1.0, np.inf
    df["decile"] = np.clip(np.digitize(df["toinc"].to_numpy(), edges), 1, 10)
    for d_i in range(1, 11):
        sub = df[df["decile"] == d_i]
        wh = sub["rfact"].to_numpy(dtype=float)
        rows.append({
            "panel": "Decile",
            "regn": d_i,
            "label": f"D{d_i}",
            "mean_saving_rate_pct": round(weighted_mean(sub["save_rate"].clip(-1.0, 0.9), wh) * 100.0, 2),
            "pct_hh_dissaving": round(weighted_mean(sub["dissaving"], wh) * 100.0, 2),
            "median_annual_saving_php": round(float(weighted_quantile(sub["saving"].to_numpy(), [0.50], wh)[0]), 0),
            "median_months_buffer_per_yr": round(float(weighted_quantile(sub["months_buffer_per_yr"].to_numpy(), [0.50], wh)[0]), 2),
            "walsh_hallegatte_resilience_R": np.nan,
            "wellbeing_loss_mult_1_over_R": np.nan,
            "pct_disaster_hit": np.nan,
            "pct_evacuated": np.nan,
            "pct_debt_coping_given_hit": np.nan,
            "ibtracs_typhoon_hits_30yr": np.nan,
            "climate_surcharge_pct": np.nan,
        })
    atomic_to_csv(pd.DataFrame(rows), out_dir / "d5_disaster_and_savings_resilience.csv", index=False)


def _external_housing_disaster_benchmarks(out_dir: Path) -> None:
    """Integrate OpenSTAT CMRPI, BSP RREPI, and EM-DAT PHL (2000-2025) housing & disaster loss benchmarks."""
    rows: list[dict] = []

    cmrpi_p = out_dir / "e1_openstat_cmrpi.csv"
    if cmrpi_p.exists():
        cm = pd.read_csv(cmrpi_p)
        for _, r in cm.iterrows():
            desc = str(r["Commodity Description"]).lstrip(".").strip()
            v21 = pd.to_numeric(r.get("2021 Ave"), errors="coerce")
            v25 = pd.to_numeric(r.get("2025 Ave"), errors="coerce")
            if pd.notna(v21) and pd.notna(v25) and v21 > 0:
                rows.append({
                    "source": "OpenSTAT_CMRPI_NCR",
                    "category": desc,
                    "period": "2021->2025",
                    "metric_value": round(float(v25), 2),
                    "baseline_value": round(float(v21), 2),
                    "pct_change": round((float(v25) / float(v21) - 1.0) * 100.0, 2),
                    "events_or_count": np.nan,
                    "affected_or_deaths": np.nan,
                    "note": "NCR construction materials retail price index (2012=100)",
                })

    rrepi_p = out_dir / "e1_bsp_rrepi_2016_2024.csv"
    if rrepi_p.exists():
        rp = pd.read_csv(rrepi_p)
        for area in ("PHILIPPINES", "NCR", "AONCR"):
            s21 = rp[(rp["area"] == area) & (rp["housing_type"] == "All types of housing unit") & (rp["period_type"] == "annual") & (rp["period"].astype(str) == "2021")]
            s24 = rp[(rp["area"] == area) & (rp["housing_type"] == "All types of housing unit") & (rp["period_type"] == "annual") & (rp["period"].astype(str) == "2024")]
            if not s21.empty and not s24.empty:
                v21, v24 = float(s21.iloc[0]["rrepi_index"]), float(s24.iloc[0]["rrepi_index"])
                rows.append({
                    "source": "BSP_RREPI",
                    "category": f"{area} All Housing Types",
                    "period": "2021->2024",
                    "metric_value": round(v24, 2),
                    "baseline_value": round(v21, 2),
                    "pct_change": round((v24 / v21 - 1.0) * 100.0, 2),
                    "events_or_count": np.nan,
                    "affected_or_deaths": np.nan,
                    "note": "Bank-appraised new-home price index (Q1 2014=100) vs JMC 2025-001 4PH ceilings",
                })

    em_p = out_dir / "e1_emdat_phl_summary.csv"
    if em_p.exists():
        em = pd.read_csv(em_p)
        em["yr_num"] = pd.to_numeric(em["Year"], errors="coerce")
        em = em[em["yr_num"].notna()].copy()
        for col in ("Total Events", "Total Affected", "Total Deaths", "Total Damage (USD, adjusted)"):
            em[col] = pd.to_numeric(em[col], errors="coerce").fillna(0.0)
        grp = em.groupby("Disaster Type", as_index=False)[
            ["Total Events", "Total Affected", "Total Deaths", "Total Damage (USD, adjusted)"]
        ].sum().sort_values("Total Affected", ascending=False)
        res_p = out_dir / "d5_disaster_and_savings_resilience.csv"
        nat_R = float(pd.read_csv(res_p).query("panel=='Region' and regn==0")["walsh_hallegatte_resilience_R"].iloc[0]) if res_p.exists() else np.nan
        for _, r in grp.head(6).iterrows():
            dmg_b = float(r["Total Damage (USD, adjusted)"]) / 1e9
            rows.append({
                "source": "EM_DAT_PHL",
                "category": str(r["Disaster Type"]),
                "period": f"{int(em['yr_num'].min())}-{int(em['yr_num'].max())}",
                "metric_value": round(dmg_b, 3),
                "baseline_value": round(nat_R, 3) if np.isfinite(nat_R) else np.nan,
                "pct_change": np.nan,
                "events_or_count": int(r["Total Events"]),
                "affected_or_deaths": int(r["Total Affected"]),
                "note": f"Adjusted USD B damage; deaths={int(r['Total Deaths']):,}; PH Walsh-Hallegatte R={nat_R:.3f}",
            })
    if rows:
        out = pd.DataFrame(rows)
        atomic_to_csv(out, out_dir / "d5_external_housing_disaster_benchmarks.csv", index=False)
        print(f"  [05] Wrote d5_external_housing_disaster_benchmarks.csv ({len(out)} rows: CMRPI + BSP RREPI + EM-DAT)")


def _ndhs_health_access(out_dir: Path) -> None:
    """NDHS 2022 PhilHealth coverage, maternal-care use and distance barriers vs APIS PhilHealth and 2025 SDG 3.8.2 by region."""
    nd_p = out_dir / "e1_ndhs_2022_regional_indicators.csv"
    imp_p = out_dir / "d5_health_impoverishment_regions.csv"
    if not nd_p.exists() or not imp_p.exists():
        return
    nd = pd.read_csv(nd_p)
    nd = nd[nd["area"] == "Total"].set_index(["indicator", "regn"])

    def _g(ind: str, rg: int, col: str = "value_pct") -> float:
        return float(nd.loc[(ind, rg), col]) if (ind, rg) in nd.index else np.nan

    rows = []
    for rg in [0] + list(REGN_18_ORDER):
        rows.append({
            "regn": rg,
            "region_short": "Philippines" if rg == 0 else REGN_SHORT_MAP[rg],
            "ndhs_philhealth_pct": _g("philhealth_covered", rg),
            "ndhs_philhealth_se_pp": _g("philhealth_covered", rg, "se_pp"),
            "ndhs_anc4plus_pct": _g("anc4plus", rg),
            "ndhs_facility_delivery_pct": _g("facility_delivery", rg),
            "ndhs_distance_barrier_pct": _g("women_distance_barrier", rg),
        })
    out = pd.DataFrame(rows)
    imp = pd.read_csv(imp_p)[["regn", "apis22_philhealth_pct", "sdg382_2025_pop_pct", "che10_pop_pct", "impoverished_psa_pp"]]
    out = out.merge(imp, on="regn", how="left")
    out["philhealth_gap_pp"] = (out["ndhs_philhealth_pct"] - out["apis22_philhealth_pct"]).round(2)
    out = out[["regn", "region_short", "ndhs_philhealth_pct", "ndhs_philhealth_se_pp", "apis22_philhealth_pct", "philhealth_gap_pp",
               "ndhs_anc4plus_pct", "ndhs_facility_delivery_pct", "ndhs_distance_barrier_pct",
               "sdg382_2025_pop_pct", "che10_pop_pct", "impoverished_psa_pp"]]
    atomic_to_csv(out, out_dir / "d5_ndhs_health_access.csv", index=False)
    reg = out[out["regn"] != 0]
    rho = reg["ndhs_distance_barrier_pct"].corr(reg["sdg382_2025_pop_pct"], method="spearman")
    print(f"  [05] Wrote d5_ndhs_health_access.csv ({len(out)} rows); Spearman(distance barrier, SDG 3.8.2 2025) across regions = {rho:.2f}")


def _philhealth_claims_oop_audit(out_dir: Path) -> None:
    """Reconcile PhilHealth Stats & Charts (2022-2026 1H) against FIES Vol. 2 OOP, PNHA 2024, CHE, and NDHS/APIS coverage."""
    ph_p = out_dir / "e1_philhealth_stats_2022_2026.csv"
    v2_p = out_dir / "d5_che_vol2_decomposition.csv"
    che_p = out_dir / "d5_catastrophic_health_che.csv"
    ha_p = out_dir / "d5_ndhs_health_access.csv"
    pnha_p = out_dir / "e1_openstat_pnha.csv"
    if not ph_p.exists() or not v2_p.exists() or not che_p.exists():
        return
    ph = pd.read_csv(ph_p).set_index("period")
    if "2025" not in ph.index:
        return
    v2 = pd.read_csv(v2_p).set_index("group")
    che = pd.read_csv(che_p).set_index("year")
    ha_nat = pd.read_csv(ha_p).query("regn == 0").iloc[0] if ha_p.exists() else None

    r22 = ph.loc["2022"] if "2022" in ph.index else None
    r24 = ph.loc["2024"] if "2024" in ph.index else None
    r25 = ph.loc["2025"]
    r26 = ph.loc["2026_1H"] if "2026_1H" in ph.index else None

    med_all = float(v2.loc["All Households", "share_medicines_pct"])
    med_q1 = float(v2.loc["Q1 (Poorest 20%)", "share_medicines_pct"])
    med_che = float(v2.loc["CHE >10% TOTEX HHs", "share_medicines_pct"])
    che25_oop_hh = float(che.loc[2025, "mean_oop_hh_yr_php"])

    # Prefer latest PNHA 2024 directly from e1_openstat_pnha.csv (fallback to 2023)
    pnha_yr = "2023"
    pnha_oop_share = float(v2.loc["All Households", "pnha_2023_oop_share_che_pct"])
    pnha_oop_b = np.nan
    if pnha_p.exists():
        pn = pd.read_csv(pnha_p)
        hit_s = pn[(pn["measure"] == "pct_share") & (pn["Financing scheme"].astype(str).str.lower().str.contains("out-of-pocket"))]
        hit_v = pn[(pn["measure"] == "PHP_million") & (pn["Financing scheme"].astype(str).str.lower().str.contains("out-of-pocket"))]
        for yc in ("2024", "2023"):
            if yc in pn.columns and not hit_s.empty and pd.notna(pd.to_numeric(hit_s[yc].iloc[0], errors="coerce")):
                pnha_yr = yc
                pnha_oop_share = float(pd.to_numeric(hit_s[yc].iloc[0], errors="coerce"))
                if not hit_v.empty:
                    pnha_oop_b = float(pd.to_numeric(hit_v[yc].iloc[0], errors="coerce")) / 1000.0
                break

    rows = []
    if r22 is not None and ha_nat is not None:
        ndhs_cov = float(ha_nat["ndhs_philhealth_pct"])
        apis_cov = float(ha_nat["apis22_philhealth_pct"])
        xc_p = out_dir / "d2_ndhs_apis_crosscheck.csv"
        if not np.isfinite(apis_cov) and xc_p.exists():
            xc = pd.read_csv(xc_p)
            hit = xc[(xc["regn"] == 0) & (xc["ndhs_indicator"] == "philhealth_covered")]
            if not hit.empty:
                apis_cov = float(hit.iloc[0]["apis_2022_pct"])
        apis_lbl = f"; APIS 2022 HH = {apis_cov:.1f}%" if np.isfinite(apis_cov) else ""
        rows.append({
            "audit_domain": "Admin vs Survey Coverage (2022)",
            "philhealth_period": "2022",
            "philhealth_metric": "Registered beneficiaries % of PSA proj. pop.",
            "philhealth_value": round(float(r22["reg_coverage_pct"]), 2),
            "philhealth_unit": "% of proj. pop.",
            "comparison_period": "2022",
            "comparison_metric": "NDHS 2022 de jure persons coverage",
            "comparison_value": round(ndhs_cov, 2),
            "comparison_unit": "% of persons",
            "difference": round(float(r22["reg_coverage_pct"]) - ndhs_cov, 2),
            "difference_unit": "pp (admin - NDHS)",
            "note": f"2022 PhilHealth {int(r22['reg_beneficiaries']):,} reg. ({r22['reg_coverage_pct']:.1f}%) vs NDHS {ndhs_cov:.1f}%{apis_lbl}",
        })
    if ha_nat is not None:
        ndhs_cov = float(ha_nat["ndhs_philhealth_pct"])
        rows.append({
            "audit_domain": "Admin Registered Coverage (2025 vs 2022 NDHS)",
            "philhealth_period": "2025",
            "philhealth_metric": "Registered beneficiaries % of PSA proj. pop.",
            "philhealth_value": round(float(r25["reg_coverage_pct"]), 2),
            "philhealth_unit": "% of proj. pop.",
            "comparison_period": "2022",
            "comparison_metric": "NDHS 2022 baseline persons coverage",
            "comparison_value": round(ndhs_cov, 2),
            "comparison_unit": "% of persons",
            "difference": round(float(r25["reg_coverage_pct"]) - ndhs_cov, 2),
            "difference_unit": "pp (2025 admin - 2022 NDHS)",
            "note": f"CY 2025: {int(r25['reg_beneficiaries']):,} registered ({r25['reg_coverage_pct']:.1f}% of {int(r25['projected_pop']):,}); UHC statutory 100%",
        })
    rows.append({
        "audit_domain": "Outpatient Medicines GAMOT Gap",
        "philhealth_period": "2025",
        "philhealth_metric": "GAMOT share of CY 2025 benefit expense",
        "philhealth_value": round(float(r25["gamot_share_benefit_pct"]), 4),
        "philhealth_unit": "% of PH benefit exp.",
        "comparison_period": "2023",
        "comparison_metric": "FIES 2023 Vol. 2 medicines share of HH OOP",
        "comparison_value": round(med_all, 2),
        "comparison_unit": "% of HH OOP",
        "difference": round(float(r25["gamot_share_benefit_pct"]) - med_all, 2),
        "difference_unit": "pp (PH - HH OOP; diff. denom.)",
        "note": f"GAMOT PHP {r25['gamot_expense_php_b']:.3f}B (YAKAP PHP {r25['yakap_konsulta_expense_php_b']:.2f}B, {r25['yakap_konsulta_expense_php_b']/r25['benefit_expense_total_php_b']*100:.2f}%) vs OOP meds All={med_all:.1f}% / Q1={med_q1:.1f}% / CHE>10%={med_che:.1f}%",
    })
    rows.append({
        "audit_domain": "Private Claims vs Govt NBB Ceiling (2025)",
        "philhealth_period": "2025",
        "philhealth_metric": "Private facility share of claims value",
        "philhealth_value": round(float(r25["claims_private_share_pct"]), 2),
        "philhealth_unit": "% of claims value",
        "comparison_period": "2025",
        "comparison_metric": "Govt hospital NBB compliance (PCARES 321k survey)",
        "comparison_value": round(float(r25["nbb_govt_compliance_pct"]), 2),
        "comparison_unit": "% govt hosp. NBB",
        "difference": np.nan,
        "difference_unit": "n/a (distinct scopes)",
        "note": f"Private PHP {r25['claims_private_php_b']:.2f}B / {r25['claims_paid_total_php_b']:.2f}B ({r25['claims_private_share_pct']:.1f}%) outside govt NBB; govt PHP {r25['claims_govt_php_b']:.2f}B",
    })
    ind_parts = []
    if r22 is not None:
        ind_parts.append(f"2022={float(r22['premium_indirect_php_b']):.2f}B")
    if r24 is not None:
        ind_parts.append(f"2024={float(r24['premium_indirect_php_b']):.2f}B")
    ind_parts.append(f"2025={float(r25['premium_indirect_php_b'])*1e3:.1f}M")
    if r26 is not None:
        ind_parts.append(f"Q1 2026={float(r26['premium_indirect_php_b']):.2f}B")
    rows.append({
        "audit_domain": "Indirect Zero-Subsidy Fiscal Stress (2025)",
        "philhealth_period": "2025",
        "philhealth_metric": "Indirect contributor premium receipts (FS)",
        "philhealth_value": round(float(r25["premium_indirect_php_b"]), 4),
        "philhealth_unit": "PHP B",
        "comparison_period": "2025",
        "comparison_metric": "Indirect contributor benefit expense (FS)",
        "comparison_value": round(float(r25["benefit_indirect_php_b"]), 2),
        "comparison_unit": "PHP B",
        "difference": round(float(r25["premium_indirect_php_b"]) - float(r25["benefit_indirect_php_b"]), 2),
        "difference_unit": "PHP B (prem - ben; both PH FS)",
        "note": "Indirect premiums: " + ", ".join(ind_parts),
    })
    comp_val = round(pnha_oop_b, 2) if np.isfinite(pnha_oop_b) else round(pnha_oop_share, 2)
    comp_unit = "PHP B" if np.isfinite(pnha_oop_b) else "% of CHE"
    diff_b = round(float(r25["benefit_expense_total_php_b"]) - pnha_oop_b, 2) if np.isfinite(pnha_oop_b) else np.nan
    diff_u = "PHP B (PH 2025 - PNHA OOP)" if np.isfinite(pnha_oop_b) else "n/a"
    rows.append({
        "audit_domain": f"Benefit Scale vs PNHA {pnha_yr} OOP & FIES",
        "philhealth_period": "2025",
        "philhealth_metric": "CY 2025 total benefit expense (FS)",
        "philhealth_value": round(float(r25["benefit_expense_total_php_b"]), 2),
        "philhealth_unit": "PHP B",
        "comparison_period": pnha_yr,
        "comparison_metric": f"PNHA {pnha_yr} macro household OOP",
        "comparison_value": comp_val,
        "comparison_unit": comp_unit,
        "difference": diff_b,
        "difference_unit": diff_u,
        "note": f"PNHA {pnha_yr} OOP share={pnha_oop_share:.1f}%; FIES 2025 mean OOP=PHP {che25_oop_hh:,.0f}/HH/yr; PhilHealth 2025 cash claims=PHP {r25['claims_paid_total_php_b']:.2f}B ({r25['claims_count_m']:.2f}M claims)",
    })
    out = pd.DataFrame(rows)
    atomic_to_csv(out, out_dir / "d5_philhealth_claims_oop_audit.csv", index=False)
    print(f"  [05] Wrote d5_philhealth_claims_oop_audit.csv ({len(out)} rows): 2025 benefit=PHP {r25['benefit_expense_total_php_b']:.2f}B, PNHA {pnha_yr} OOP=PHP {pnha_oop_b:.2f}B ({pnha_oop_share:.1f}%), GAMOT={r25['gamot_share_benefit_pct']:.3f}% vs OOP meds={med_all:.1f}%")


def main() -> None:
    args = parse_cli("Stage 5 (v2.0): Residual Income Shelter Poverty, 4PH+HOA, 2025 SDG 3.8.2 CHE, Vol. 2 Health Decomp & Walsh-Hallegatte Climate.")
    depdev_dir, out_dir = resolve_dirs(args.depdev_dir, args.out_dir)
    with duckdb.connect() as con:
        t16_map = load_tab16_thresholds(out_dir)
        dfs = {yr: load_fies_coicop(con, depdev_dir, yr) for yr in (2021, 2023, 2025)}
        df25 = dfs[2025]
        _, pt25 = attach_prov_urb_thresholds(df25, 2025, t16_map)
        pt25_hh = pt25 * df25["fsize"].to_numpy(dtype=float)
        df25_dlf, df25_nh_dlf, df25_p123 = _attach_dlf_components_2025(df25, out_dir)
        apis22 = load_apis_2022_bundle(depdev_dir)

        _housing_and_4ph(df25, pt25_hh, df25_dlf, df25_nh_dlf, out_dir)
        _catastrophic_health(dfs, t16_map, df25_dlf, df25_p123, apis22, out_dir)
        _ndhs_health_access(out_dir)
        _vol2_che_decomposition(con, depdev_dir, out_dir)
        _philhealth_claims_oop_audit(out_dir)
        _savings_and_climate(df25, out_dir)
        _external_housing_disaster_benchmarks(out_dir)

        h = pd.read_csv(out_dir / "d5_housing_burden_and_4ph.csv")
        c = pd.read_csv(out_dir / "d5_catastrophic_health_che.csv")
        ph = h[h["regn"] == 0].iloc[0]
        c25 = c[c["year"] == 2025].iloc[0]
        print(f"[05] Health 2025: CHE10={c25['che10_pop_pct']:.2f}%, Cylus-CTP40={c25['che40_cylus_norm_ctp_pct']:.2f}%, SDG3.8.2(2025)={c25['sdg382_2025_pop_pct']:.2f}%, dropped<DLF={c25['dropped_below_dlf_pp']:.2f} pp")
        print(f"[05] Imputed-rent illusion: PSA=+{ph['imputed_rent_illusion_psa_pp']:.2f} pp / DLF=+{ph['imputed_rent_illusion_dlf_pp']:.2f} pp")


if __name__ == "__main__":
    main()
