# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "pandas>=2.2",
#   "numpy>=1.26",
#   "scipy>=1.13",
#   "duckdb>=1.1",
# ]
# ///
"""Stage 4 (v2.0): 5-Rung Living Standards Ladder, 2021-PPP/SPL/Prosperity Gap, Superlative CPI, Shapley, 128-Fork SCA & RSD."""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dls_io import (
    REGN_18_ORDER,
    REGN_SHORT_MAP,
    atomic_to_csv,
    attach_prov_urb_thresholds,
    fgt,
    load_fies_coicop,
    load_tab16_thresholds,
    load_wb_ppp,
    parse_cli,
    resolve_dirs,
    taylor_se_ratio,
    weighted_mean,
    weighted_quantile,
)

CPI_WEIGHT_KEYS = [
    ("p1_food_fort", "FOOD"),
    ("p2_housing_owner", "ACTUAL_RENT"),
    ("p3_elec", "ELECTRICITY"),
    ("p3_water", "WATER_SUPPLY"),
    ("p3_lpg", "GAS_LPG"),
    ("p4_health", "HEALTH"),
    ("p5_transport", "PASSENGER_TRANS"),
    ("p6_education", "EDUCATION"),
    ("p7_digital", "MOBILE_COMM"),
    ("p8_cloth_hygiene", "CLOTHING"),
    ("p9_furn_social", "FURNISHING"),
]

# Mapping from FIES Vol. 1 COICOP expenditure columns to CPI keys for superlative Tornqvist/Fisher indices
FIES_SHARE_CPI_KEYS = [
    ("food", "FOOD"),
    ("cloth", "CLOTHING"),
    ("housing_water", "HOUSING_UTIL"),
    ("furnishing", "FURNISHING"),
    ("health", "HEALTH"),
    ("transport", "PASSENGER_TRANS"),
    ("communication", "MOBILE_COMM"),
    ("recreation", "RECREATION"),
    ("education", "EDUCATION"),
]


def _load_dls_cpi_ratios(out_dir: Path, basket: pd.DataFrame) -> dict[tuple[int, int, int], float]:
    cpi = pd.read_csv(out_dir / "d1_cpi_coicop_regions.csv")
    c_map: dict[tuple[int, str], pd.Series] = {(int(r["regn"]), str(r["coicop_key"])): r for _, r in cpi.iterrows()}

    def _ratio_y_to_25(rg: int, ck: str, yr: int) -> float:
        if yr == 2025:
            return 1.0
        rec = c_map.get((rg, ck))
        if rec is None or pd.isna(rec.get(f"cpi_{yr}")) or pd.isna(rec.get("cpi_2025")):
            rec = c_map.get((0, ck))
        if rec is None or pd.isna(rec.get(f"cpi_{yr}")) or pd.isna(rec.get("cpi_2025")):
            rec = c_map.get((0, "ALL_ITEMS"))
        v_y = float(rec[f"cpi_{yr}"])
        v_25 = float(rec["cpi_2025"])
        return v_y / v_25 if v_25 > 0 else 1.0

    out: dict[tuple[int, int, int], float] = {}
    for _, b in basket.iterrows():
        rg, u = int(b["regn"]), int(b["urb"])
        tot = sum(float(b[col]) for col, _ in CPI_WEIGHT_KEYS)
        for yr in (2021, 2023, 2025):
            r_sum = sum((float(b[col]) / tot) * _ratio_y_to_25(rg, ck, yr) for col, ck in CPI_WEIGHT_KEYS)
            out[(rg, u, yr)] = float(r_sum)
    return out


def _compute_superlative_indices(dfs: dict[int, pd.DataFrame], out_dir: Path) -> tuple[pd.DataFrame, dict[tuple[int, int, int], float]]:
    """Diewert (1976) chained bilateral Tornqvist and Fisher ideal indices across FIES 2021 -> 2023 -> 2025."""
    cpi = pd.read_csv(out_dir / "d1_cpi_coicop_regions.csv")
    c_map = {(int(r["regn"]), str(r["coicop_key"])): r for _, r in cpi.iterrows()}

    def _p(rg: int, ck: str, yr: int) -> float:
        rec = c_map.get((rg, ck))
        if rec is None or pd.isna(rec.get(f"cpi_{yr}")):
            rec = c_map.get((0, ck))
        if rec is None or pd.isna(rec.get(f"cpi_{yr}")):
            rec = c_map.get((0, "ALL_ITEMS"))
        return float(rec[f"cpi_{yr}"])

    # Compute empirical expenditure shares by (regn, urb, year)
    shares: dict[tuple[int, int, int], np.ndarray] = {}
    pop_w_25: dict[tuple[int, int], float] = {}
    for yr in (2021, 2023, 2025):
        d = dfs[yr]
        for (rg, u), g in d.groupby(["regn_18", "urb"]):
            w = g["rfact"].to_numpy(dtype=float)
            vals = np.array([weighted_mean(g[col].to_numpy(dtype=float), w) for col, _ in FIES_SHARE_CPI_KEYS], dtype=float)
            vals = np.maximum(vals, 0.0)
            s = vals / max(float(vals.sum()), 1e-9)
            shares[(int(rg), int(u), yr)] = s
            if yr == 2025:
                pop_w_25[(int(rg), int(u))] = float(g["mem_w"].sum())

    def _link(rg: int, u: int, y0: int, y1: int) -> tuple[float, float, float, float]:
        s0 = shares[(rg, u, y0)]
        s1 = shares[(rg, u, y1)]
        pr = np.array([_p(rg, ck, y1) / max(_p(rg, ck, y0), 1e-9) for _, ck in FIES_SHARE_CPI_KEYS], dtype=float)
        p_lasp = float(np.sum(s0 * pr))
        p_paas = float(1.0 / np.sum(s1 / np.maximum(pr, 1e-9)))
        p_fish = float(np.sqrt(p_lasp * p_paas))
        p_torn = float(np.exp(np.sum(0.5 * (s0 + s1) * np.log(np.maximum(pr, 1e-9)))))
        return p_lasp, p_paas, p_fish, p_torn

    rows = []
    torn_to_25: dict[tuple[int, int, int], float] = {}
    for (rg, u) in sorted(pop_w_25.keys()):
        if (rg, u, 2021) not in shares or (rg, u, 2023) not in shares or (rg, u, 2025) not in shares:
            continue
        l21_23, pa21_23, f21_23, t21_23 = _link(rg, u, 2021, 2023)
        l23_25, pa23_25, f23_25, t23_25 = _link(rg, u, 2023, 2025)
        l21_25 = l21_23 * l23_25
        f21_25 = f21_23 * f23_25
        t21_25 = t21_23 * t23_25
        pa21_25 = pa21_23 * pa23_25
        # Deflator ratios (year / 2025)
        torn_to_25[(rg, u, 2025)] = 1.0
        torn_to_25[(rg, u, 2023)] = 1.0 / t23_25
        torn_to_25[(rg, u, 2021)] = 1.0 / t21_25
        rows.append({
            "regn": rg,
            "region_short": REGN_SHORT_MAP[rg],
            "urb": u,
            "urb_label": "Urban" if u == 1 else "Rural",
            "pop_w_m": round(pop_w_25[(rg, u)] / 1e6, 4),
            "laspeyres_21_25": round(l21_25, 5),
            "paasche_21_25": round(pa21_25, 5),
            "fisher_21_25": round(f21_25, 5),
            "tornqvist_21_25": round(t21_25, 5),
            "lasp_minus_torn_pp": round((l21_25 - t21_25) * 100.0, 3),
            "torn_21_23": round(t21_23, 5),
            "torn_23_25": round(t23_25, 5),
        })
    df_s = pd.DataFrame(rows)
    atomic_to_csv(df_s, out_dir / "d4_superlative_indices.csv", index=False)
    bias_nat = weighted_mean(df_s["lasp_minus_torn_pp"], df_s["pop_w_m"])
    print(f"[04] Diewert (1976) chained superlative indices ({len(df_s)} strata): Laspeyres-Tornqvist bias={bias_nat:+.3f} pp (2021->2025)")
    return df_s, torn_to_25


def _attach_thresholds(
    df: pd.DataFrame,
    year: int,
    basket: pd.DataFrame,
    ratios: dict,
    theta: float = 0.73,
    use_renter: bool = False,
    use_raw_food: bool = False,
    use_srl: bool = False,
    use_cooling: bool = False,
) -> np.ndarray:
    b_map = {(int(r["regn"]), int(r["urb"])): r for _, r in basket.iterrows()}
    col = "srl_4_owner_mo" if (use_srl and not use_renter) else (
        "srl_4_renter_mo" if (use_srl and use_renter) else (
            "dlf_4_renter_mo" if use_renter else (
                "dlf_4_raw_food_mo" if use_raw_food else "dlf_4_owner_mo"
            )
        )
    )
    rg_arr = df["regn_18"].to_numpy(dtype=int)
    u_arr = df["urb"].to_numpy(dtype=int)
    fs_arr = df["fsize"].to_numpy(dtype=float)
    z_out = np.empty(len(df), dtype=float)
    for i in range(len(df)):
        rg, u = int(rg_arr[i]), int(u_arr[i])
        rec = b_map.get((rg, u))
        if rec is None:
            rec = b_map[(rg, 1)]
        base = float(rec[col])
        if use_cooling and "p3_cooling_addon_mo" in rec.index:
            mult = float(rec["srl_mult"]) if use_srl else 1.05
            base += float(rec["p3_cooling_addon_mo"]) * mult
        base_mo_4 = base * ratios.get((rg, u, year), 1.0)
        z_out[i] = base_mo_4 * 12.0 * ((fs_arr[i] / 4.0) ** theta)
    return z_out


def _run_ladder(dfs: dict[int, pd.DataFrame], basket: pd.DataFrame, ratios: dict, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    t16_map = load_tab16_thresholds(out_dir)
    ppp_2021 = load_wb_ppp(out_dir, year=2021, fallback=19.63)
    cpi = pd.read_csv(out_dir / "d1_cpi_coicop_regions.csv")
    all_ph = cpi[(cpi["regn"] == 0) & (cpi["coicop_key"] == "ALL_ITEMS")].iloc[0]

    rows = []
    reg_rows = []
    expected_psa = {2021: 17.88, 2023: 15.54, 2025: 9.73}

    for yr in (2021, 2023, 2025):
        df = dfs[yr].copy()
        ft_pu, pt_pu = attach_prov_urb_thresholds(df, yr, t16_map)
        df["ft_yr_hh"] = ft_pu * df["fsize"].to_numpy()
        df["pt_yr_hh"] = pt_pu * df["fsize"].to_numpy()
        df["dlf_yr_hh"] = _attach_thresholds(df, yr, basket, ratios, theta=0.73)
        df["srl_yr_hh"] = _attach_thresholds(df, yr, basket, ratios, theta=0.73, use_srl=True)
        df["dlf_pc_yr"] = _attach_thresholds(df, yr, basket, ratios, theta=1.00) / df["fsize"].to_numpy()
        df["srl_pc_yr"] = _attach_thresholds(df, yr, basket, ratios, theta=1.00, use_srl=True) / df["fsize"].to_numpy()

        # Exact PSA tab16 replication gate (MEM_RFACT)
        w_mem = df["mem_w"].to_numpy(dtype=float)
        psa_p0 = fgt(df["pcinc"].to_numpy(), pt_pu, w_mem, alpha=0) * 100.0
        psa_subs = fgt(df["pcinc"].to_numpy(), ft_pu, w_mem, alpha=0) * 100.0
        err_psa = abs(psa_p0 - expected_psa[yr])
        print(f"  [04] PSA tab16 anchor check {yr}: {psa_p0:.2f}% (expected {expected_psa[yr]:.2f}%, diff={psa_p0 - expected_psa[yr]:+.2f} pp) | Subs={psa_subs:.2f}%")
        assert err_psa <= 0.05, f"PSA tab16 anchor failed for {yr}: got {psa_p0:.2f}%, expected {expected_psa[yr]:.2f}%"

        # 2021-PPP lines (Foster et al. 2025 WB PRWP 11137), SPL (Jolliffe & Prydz 2021), Prosperity Gap (Kraay et al. 2023)
        cpi_ratio_yr = float(all_ph[f"cpi_{yr}"]) / float(all_ph["cpi_2021"])
        ppp_day_yr = ppp_2021 * cpi_ratio_yr
        wb_ext_300 = 3.00 * 365.0 * ppp_day_yr
        wb_lmic_420 = 4.20 * 365.0 * ppp_day_yr
        wb_umic_830 = 8.30 * 365.0 * ppp_day_yr
        wb_prosp_28 = 28.00 * 365.0 * ppp_day_yr
        depdev_pc_yr = (20000.0 * 12.0 / 5.0) * (float(all_ph[f"cpi_{yr}"]) / float(all_ph["cpi_2025"]))

        med_pcexp = float(weighted_quantile(df["pcexp"].to_numpy(dtype=float), [0.50], w_mem)[0])
        spl_pc_yr = max(wb_ext_300, 1.15 * 365.0 * ppp_day_yr + 0.50 * med_pcexp)
        vuln_150_hh = 1.50 * df["pt_yr_hh"].to_numpy(dtype=float)

        st = df["domain_id"].to_numpy()
        cl = df["psu_id"].to_numpy()
        w_hh = df["rfact"].to_numpy(dtype=float)

        for metric_nm, y_hh_col, y_pc_col in [("PCINC", "toinc", "pcinc"), ("PCEXP", "totex", "pcexp")]:
            y_hh = df[y_hh_col].to_numpy(dtype=float)
            y_pc = df[y_pc_col].to_numpy(dtype=float)
            ft_hh = df["ft_yr_hh"].to_numpy(dtype=float)
            pt_hh = df["pt_yr_hh"].to_numpy(dtype=float)
            dlf_hh = df["dlf_yr_hh"].to_numpy(dtype=float)
            srl_hh = df["srl_yr_hh"].to_numpy(dtype=float)

            r1 = (y_hh < ft_hh).astype(float)
            r2 = ((y_hh >= ft_hh) & (y_hh < pt_hh)).astype(float)
            r3 = ((y_hh >= pt_hh) & (y_hh < dlf_hh)).astype(float)
            r4 = ((y_hh >= dlf_hh) & (y_hh < srl_hh)).astype(float)
            r5 = (y_hh >= srl_hh).astype(float)
            assert np.allclose(r1 + r2 + r3 + r4 + r5, 1.0), "5-rung partition does not sum to 1"

            p0_dlf = fgt(y_hh, dlf_hh, w_mem, 0) * 100.0
            p1_dlf = fgt(y_hh, dlf_hh, w_mem, 1) * 100.0
            p2_dlf = fgt(y_hh, dlf_hh, w_mem, 2) * 100.0
            p0_dlf_pc = fgt(y_pc, df["dlf_pc_yr"].to_numpy(), w_mem, 0) * 100.0
            p0_srl = fgt(y_hh, srl_hh, w_mem, 0) * 100.0
            p0_ext300 = fgt(y_pc, wb_ext_300, w_mem, 0) * 100.0
            p0_lmic420 = fgt(y_pc, wb_lmic_420, w_mem, 0) * 100.0
            p0_umic = fgt(y_pc, wb_umic_830, w_mem, 0) * 100.0
            p0_spl = fgt(y_pc, spl_pc_yr, w_mem, 0) * 100.0
            p0_vuln150 = fgt(y_hh, vuln_150_hh, w_mem, 0) * 100.0
            # Kraay et al. (2023) Prosperity Gap: mean(z / max(y, floor)) with WB 0.25-PPP floor guard
            prosp_floor = 0.25 * 365.0 * ppp_day_yr
            pg_val = weighted_mean(wb_prosp_28 / np.maximum(y_pc, prosp_floor), w_mem)
            p0_dep = fgt(y_pc, depdev_pc_yr, w_mem, 0) * 100.0
            se_dlf = taylor_se_ratio((y_hh < dlf_hh).astype(float) * w_mem, w_mem, st, cl) * 100.0
            se_psa = taylor_se_ratio((y_hh < pt_hh).astype(float) * w_mem, w_mem, st, cl) * 100.0
            deficit_b = float(np.sum(np.maximum(0.0, dlf_hh - y_hh) * w_hh) / 1e9)
            pop_m = float(w_mem.sum() / 1e6)

            for rung_id, rung_lbl, arr in [
                ("R1_Subsistence", "Below PSA Food Threshold", r1),
                ("R2_Official_Poor", "PSA FT to Poverty Threshold", r2),
                ("R3_Sub_Dignity", "PSA PT to Dignified Floor (Working Vulnerable)", r3),
                ("R4_Dignified_Exposed", "Dignified Floor to Shock-Resilient Line", r4),
                ("R5_Shock_Resilient", "At/Above Shock-Resilient Line (Secure Middle+)", r5),
            ]:
                pct_v = weighted_mean(arr, w_mem) * 100.0
                se_v = taylor_se_ratio(arr * w_mem, w_mem, st, cl) * 100.0
                rows.append({
                    "year": yr,
                    "metric": metric_nm,
                    "rung": rung_id,
                    "rung_label": rung_lbl,
                    "n_hh": len(df),
                    "pop_m_total": round(pop_m, 3),
                    "pop_m_in_rung": round(pop_m * pct_v / 100.0, 3),
                    "share_pop_pct": round(pct_v, 2),
                    "se_pop_pp": round(se_v, 2),
                    "share_hh_pct": round(weighted_mean(arr, w_hh) * 100.0, 2),
                    "cum_p0_psa_pct": round((r1 + r2).dot(w_mem) / w_mem.sum() * 100.0, 2),
                    "se_psa_pp": round(se_psa, 2),
                    "p0_dlf_eoscale_pct": round(p0_dlf, 2),
                    "se_dlf_pp": round(se_dlf, 2),
                    "p0_dlf_percapita_pct": round(p0_dlf_pc, 2),
                    "p1_dlf_gap_pct": round(p1_dlf, 2),
                    "p2_dlf_sev_pct": round(p2_dlf, 2),
                    "p0_srl_pct": round(p0_srl, 2),
                    "p0_wb_ext_300_pct": round(p0_ext300, 2),
                    "p0_wb_lmic_420_pct": round(p0_lmic420, 2),
                    "p0_wb_umic_830_pct": round(p0_umic, 2),
                    "p0_wb_spl_pct": round(p0_spl, 2),
                    "wb_spl_pc_yr_php": round(spl_pc_yr, 0),
                    "wb_prosperity_gap_28": round(pg_val, 3),
                    "p0_vuln_150_psa_pct": round(p0_vuln150, 2),
                    "p0_depdev_20k_pct": round(p0_dep, 2),
                    "national_dignity_deficit_php_b": round(deficit_b, 2),
                    "median_dlf_4pax_mo": round(float(weighted_quantile((df["dlf_yr_hh"] / (df["fsize"] / 4.0) ** 0.73 / 12.0).to_numpy(dtype=float), [0.50], df["rfact"].to_numpy(dtype=float))[0]), 2),
                })

        if yr == 2025:
            for rg in REGN_18_ORDER:
                sub = df[df["regn_18"] == rg]
                wm = sub["mem_w"].to_numpy(dtype=float)
                wh = sub["rfact"].to_numpy(dtype=float)
                y_inc = sub["toinc"].to_numpy(dtype=float)
                y_exp = sub["totex"].to_numpy(dtype=float)
                z_pt = sub["pt_yr_hh"].to_numpy(dtype=float)
                z_dlf = sub["dlf_yr_hh"].to_numpy(dtype=float)
                z_srl = sub["srl_yr_hh"].to_numpy(dtype=float)
                b_reg = basket[basket["regn"] == rg]
                reg_dlf_4_mo = weighted_mean(b_reg["dlf_4_owner_mo"], b_reg["pop_w_m"])
                reg_srl_4_mo = weighted_mean(b_reg["srl_4_owner_mo"], b_reg["pop_w_m"])
                reg_rows.append({
                    "regn": rg,
                    "region_short": REGN_SHORT_MAP[rg],
                    "n_hh": len(sub),
                    "pop_m": round(wm.sum() / 1e6, 3),
                    "dlf_4pax_mo_php": round(reg_dlf_4_mo, 2),
                    "srl_4pax_mo_php": round(reg_srl_4_mo, 2),
                    "p0_psa_inc_pct": round(fgt(y_inc, z_pt, wm, 0) * 100.0, 2),
                    "p0_dlf_inc_pct": round(fgt(y_inc, z_dlf, wm, 0) * 100.0, 2),
                    "p1_dlf_inc_pct": round(fgt(y_inc, z_dlf, wm, 1) * 100.0, 2),
                    "p0_srl_inc_pct": round(fgt(y_inc, z_srl, wm, 0) * 100.0, 2),
                    "p0_dlf_exp_pct": round(fgt(y_exp, z_dlf, wm, 0) * 100.0, 2),
                    "p0_srl_exp_pct": round(fgt(y_exp, z_srl, wm, 0) * 100.0, 2),
                    "dignity_deficit_inc_php_b": round(float(np.sum(np.maximum(0.0, z_dlf - y_inc) * wh) / 1e9), 2),
                    "sub_dignity_gap_inc_pp": round((fgt(y_inc, z_dlf, wm, 0) - fgt(y_inc, z_pt, wm, 0)) * 100.0, 2),
                })

    df_l = pd.DataFrame(rows)
    df_r = pd.DataFrame(reg_rows)
    atomic_to_csv(df_l, out_dir / "d4_living_standards_ladder.csv", index=False)
    atomic_to_csv(df_r, out_dir / "d4_regional_dignity_shortfall.csv", index=False)
    return df_l, df_r


def _run_shapley(dfs: dict[int, pd.DataFrame], basket: pd.DataFrame, ratios: dict, out_dir: Path) -> pd.DataFrame:
    rows = []
    for y0, y1 in [(2021, 2023), (2023, 2025), (2021, 2025)]:
        d0, d1 = dfs[y0], dfs[y1]
        z0 = _attach_thresholds(d0, y0, basket, ratios, theta=0.73)
        z1 = _attach_thresholds(d1, y1, basket, ratios, theta=0.73)
        w0 = d0["mem_w"].to_numpy(dtype=float)
        w1 = d1["mem_w"].to_numpy(dtype=float)
        for metric_nm, col in [("PCINC", "toinc"), ("PCEXP", "totex")]:
            r0 = d0[col].to_numpy(dtype=float) / z0
            r1 = d1[col].to_numpy(dtype=float) / z1
            mu0 = weighted_mean(r0, w0)
            mu1 = weighted_mean(r1, w1)
            for alpha, a_lbl in [(0, "P0_DLF_pp"), (1, "P1_DLF_pp")]:
                p_00 = fgt(r0, 1.0, w0, alpha) * 100.0
                p_11 = fgt(r1, 1.0, w1, alpha) * 100.0
                p_10 = fgt(r0 * (mu1 / mu0), 1.0, w0, alpha) * 100.0
                p_01 = fgt(r1 * (mu0 / mu1), 1.0, w1, alpha) * 100.0
                growth = 0.5 * ((p_10 - p_00) + (p_11 - p_01))
                redist = 0.5 * ((p_01 - p_00) + (p_11 - p_10))
                rows.append({
                    "period": f"{y0}-{y1}",
                    "metric": metric_nm,
                    "measure": a_lbl,
                    "val_start": round(p_00, 2),
                    "val_end": round(p_11, 2),
                    "total_change_pp": round(p_11 - p_00, 2),
                    "growth_component_pp": round(growth, 2),
                    "redistribution_component_pp": round(redist, 2),
                    "real_dlf_mean_ratio_change_pct": round((mu1 / mu0 - 1.0) * 100.0, 2),
                })
    out = pd.DataFrame(rows)
    atomic_to_csv(out, out_dir / "d4_dignity_shapley_decomp.csv", index=False)
    return out


def _run_spec_curve_128(df25: pd.DataFrame, df21: pd.DataFrame, basket: pd.DataFrame, ratios: dict, torn_to_25: dict, out_dir: Path) -> pd.DataFrame:
    """128-fork Simonsohn, Simmons & Nelson (2020) Specification Curve w/ fast PSU-cluster bootstrap joint inference & ANOVA."""
    st = df25["domain_id"].to_numpy()
    cl = df25["psu_id"].to_numpy()
    wm = df25["mem_w"].to_numpy(dtype=float)
    wh = df25["rfact"].to_numpy(dtype=float)
    b_map = {(int(r["regn"]), int(r["urb"])): r for _, r in basket.iterrows()}

    pop_s = df25.groupby(["regn_18", "urb"])["mem_w"].sum()
    tot_pop = float(pop_s.sum())

    grid = list(itertools.product(
        ["PCINC", "PCEXP"],                  # 2 welfare
        ["Palatable_RA8976", "Raw_MILP"],    # 2 food
        ["Owner_RENTVAL", "Cash_Renter"],    # 2 housing
        [0.50, 0.73, 0.85, 1.00],            # 4 equivalence theta
        ["Anker_5pct", "Shock_Resilient"],   # 2 buffer tier
        ["Standard", "Mastrucci_Cooling"],   # 2 thermal cooling add-on
    ))  # 2*2*2*4*2*2 = 128 forks

    rg_arr = df25["regn_18"].to_numpy(dtype=int)
    u_arr = df25["urb"].to_numpy(dtype=int)
    fs_arr = df25["fsize"].to_numpy(dtype=float)
    y_inc = df25["toinc"].to_numpy(dtype=float)
    y_exp = df25["totex"].to_numpy(dtype=float)

    # Pre-group PSUs for fast vectorized B=200 cluster bootstrap
    psu_key = pd.Series(st).astype(str) + "||" + pd.Series(cl).astype(str)
    psu_codes, psu_uniques = pd.factorize(psu_key, sort=False)
    n_psu = len(psu_uniques)
    psu_w = np.bincount(psu_codes, weights=wm, minlength=n_psu)
    psu_st_id = pd.factorize(pd.Series(st).groupby(psu_codes).first().to_numpy())[0]
    strata_psu_idx = [np.where(psu_st_id == s)[0] for s in np.unique(psu_st_id)]

    # Precompute 2021 comparable rate (Laspeyres vs Tornqvist) for 128 forks delta_21_25
    rg21 = df21["regn_18"].to_numpy(dtype=int)
    u21 = df21["urb"].to_numpy(dtype=int)
    fs21 = df21["fsize"].to_numpy(dtype=float)
    wm21 = df21["mem_w"].to_numpy(dtype=float)
    y21_inc = df21["toinc"].to_numpy(dtype=float)
    y21_exp = df21["totex"].to_numpy(dtype=float)

    # Index lookup array for speed
    strata_keys = sorted(b_map.keys())
    sk_idx = {k: i for i, k in enumerate(strata_keys)}
    s_idx_25 = np.array([sk_idx.get((int(rg_arr[i]), int(u_arr[i])), sk_idx[(int(rg_arr[i]), 1)]) for i in range(len(df25))], dtype=int)
    s_idx_21 = np.array([sk_idx.get((int(rg21[i]), int(u21[i])), sk_idx[(int(rg21[i]), 1)]) for i in range(len(df21))], dtype=int)
    fs_pow_25 = {th: 12.0 * ((fs_arr / 4.0) ** th) for th in (0.50, 0.73, 0.85, 1.00)}
    fs_pow_21 = {th: 12.0 * ((fs21 / 4.0) ** th) for th in (0.50, 0.73, 0.85, 1.00)}
    r21_lasp_arr = np.array([ratios.get((k[0], k[1], 2021), 0.82) for k in strata_keys], dtype=float)
    r21_torn_arr = np.array([torn_to_25.get((k[0], k[1], 2021), ratios.get((k[0], k[1], 2021), 0.82)) for k in strata_keys], dtype=float)

    # Matrix of PSU poor weighted counts (n_psu x 128)
    psu_num_mat = np.zeros((n_psu, len(grid)), dtype=float)
    rows = []
    for f_idx, (welfare, food_s, hous_s, theta, buf_s, cool_s) in enumerate(grid):
        y25 = y_inc if welfare == "PCINC" else y_exp
        y21 = y21_inc if welfare == "PCINC" else y21_exp
        z_vec = np.empty(len(strata_keys), dtype=float)
        nat_z4_num = 0.0
        for si, (rg, u) in enumerate(strata_keys):
            r = b_map[(rg, u)]
            food_c = float(r["p1_food_fort"] if food_s == "Palatable_RA8976" else r["p1_food_raw_milp"])
            hous_c = float(r["p2_housing_owner"] if hous_s == "Owner_RENTVAL" else r["p2_housing_renter"])
            other_c = (
                float(r["p3_utilities"]) + float(r["p4_health"]) + float(r["p5_transport"])
                + float(r["p6_education"]) + float(r["p7_digital"]) + float(r["p8_cloth_hygiene"]) + float(r["p9_furn_social"])
            )
            if cool_s == "Mastrucci_Cooling" and "p3_cooling_addon_mo" in r.index:
                other_c += float(r["p3_cooling_addon_mo"])
            mult = 1.05 if buf_s == "Anker_5pct" else float(r["srl_mult"])
            z4_mo = (food_c + hous_c + other_c) * mult
            z_vec[si] = z4_mo
            nat_z4_num += z4_mo * float(pop_s.get((rg, u), 0.0))
        nat_z4_mo = nat_z4_num / tot_pop

        z_hh = z_vec[s_idx_25] * fs_pow_25[theta]
        ind = (y25 < z_hh).astype(float)
        w_ind = ind * wm
        psu_num_mat[:, f_idx] = np.bincount(psu_codes, weights=w_ind, minlength=n_psu)
        p0 = float(w_ind.sum() / wm.sum()) * 100.0
        se = taylor_se_ratio(w_ind, wm, st, cl) * 100.0
        def_b = float(np.sum(np.maximum(0.0, z_hh - y25) * wh) / 1e9)

        # 2021 comparable (use Tornqvist for Mastrucci_Cooling? No, pair independently: report both!)
        z21_l = (z_vec * r21_lasp_arr)[s_idx_21] * fs_pow_21[theta]
        z21_t = (z_vec * r21_torn_arr)[s_idx_21] * fs_pow_21[theta]
        p0_21_l = float(np.sum((y21 < z21_l) * wm21) / wm21.sum()) * 100.0
        p0_21_t = float(np.sum((y21 < z21_t) * wm21) / wm21.sum()) * 100.0

        is_baseline = (
            welfare == "PCINC" and food_s == "Palatable_RA8976" and hous_s == "Owner_RENTVAL"
            and theta == 0.73 and buf_s == "Anker_5pct" and cool_s == "Standard"
        )
        is_core_32 = (theta in (0.73, 1.00) and cool_s == "Standard")
        # z-stat for H0: P0_DLF <= 9.73 + 10 pp = 19.73%
        z_stat = (p0 - 19.73) / max(se, 0.05)
        rows.append({
            "fork_id": f_idx + 1,
            "welfare": welfare,
            "food_standard": food_s,
            "housing": hous_s,
            "scale_theta": theta,
            "buffer_tier": buf_s,
            "cooling_adj": cool_s,
            "is_core_32": int(is_core_32),
            "is_headline_baseline": int(is_baseline),
            "nat_dlf_4pax_mo_php": round(nat_z4_mo, 2),
            "p0_pct": round(p0, 2),
            "se_pp": round(se, 2),
            "z_vs_psa_plus10": round(z_stat, 2),
            "deficit_php_b": round(def_b, 2),
            "p0_2021_lasp_pct": round(p0_21_l, 2),
            "p0_2021_torn_pct": round(p0_21_t, 2),
            "delta_21_25_lasp_pp": round(p0 - p0_21_l, 2),
            "delta_21_25_torn_pp": round(p0 - p0_21_t, 2),
        })

    out = pd.DataFrame(rows).sort_values("p0_pct").reset_index(drop=True)
    atomic_to_csv(out, out_dir / "d4_multiverse_sensitivity.csv", index=False)

    # Simonsohn et al. (2020) fast PSU-cluster bootstrap (B=200) across all 128 forks simultaneously
    rng = np.random.default_rng(2026)
    B = 200
    obs_p0 = np.array([r["p0_pct"] for r in rows], dtype=float)
    obs_se = np.array([max(r["se_pp"], 0.05) for r in rows], dtype=float)
    obs_med = float(np.median(obs_p0))
    obs_share_gt20 = float(np.mean(obs_p0 > 20.0))
    obs_mean_z = float(np.mean((obs_p0 - 20.0) / obs_se))

    boot_med = np.empty(B, dtype=float)
    boot_sh = np.empty(B, dtype=float)
    boot_mz = np.empty(B, dtype=float)
    for b in range(B):
        mult = np.zeros(n_psu, dtype=float)
        for idxs in strata_psu_idx:
            draws = rng.integers(0, len(idxs), size=len(idxs))
            np.add.at(mult, idxs[draws], 1.0)
        denom = float(np.dot(mult, psu_w))
        p_b = (mult @ psu_num_mat) / max(denom, 1.0) * 100.0
        # Centered null bootstrap distribution under H0: theta_f = 20.0
        p_null = p_b - obs_p0 + 20.0
        boot_med[b] = float(np.median(p_null))
        boot_sh[b] = float(np.mean(p_null > 20.0))
        boot_mz[b] = float(np.mean((p_null - 20.0) / obs_se))

    p_med = float((np.sum(boot_med >= obs_med) + 1) / (B + 1))
    p_sh = float((np.sum(boot_sh >= obs_share_gt20) + 1) / (B + 1))
    p_mz = float((np.sum(boot_mz >= obs_mean_z) + 1) / (B + 1))
    inf_df = pd.DataFrame([{
        "n_forks": len(out),
        "bootstrap_reps": B,
        "null_hypothesis": "H0: P0_DLF <= 20.0% (~2x PSA 9.73%)",
        "obs_median_p0_pct": round(obs_med, 2),
        "joint_p_median": round(p_med, 4),
        "obs_share_gt20_pct": round(obs_share_gt20 * 100.0, 2),
        "joint_p_share": round(p_sh, 4),
        "obs_mean_z": round(obs_mean_z, 2),
        "joint_p_mean_z": round(p_mz, 4),
        "min_p0_pct": round(float(out["p0_pct"].min()), 2),
        "max_p0_pct": round(float(out["p0_pct"].max()), 2),
        "iqr_p0_pp": round(float(out["p0_pct"].quantile(0.75) - out["p0_pct"].quantile(0.25)), 2),
        "n_distinct": int(out["p0_pct"].nunique()),
        "med_delta_21_25_lasp_pp": round(float(out["delta_21_25_lasp_pp"].median()), 2),
        "med_delta_21_25_torn_pp": round(float(out["delta_21_25_torn_pp"].median()), 2),
    }])
    atomic_to_csv(inf_df, out_dir / "d4_spec_curve_joint_inference.csv", index=False)

    # Exact orthogonal ANOVA variance decomposition across the 6 balanced design axes
    y_all = out["p0_pct"].to_numpy(dtype=float)
    ss_tot = float(np.sum((y_all - y_all.mean()) ** 2))
    v_rows = []
    ss_main = 0.0
    for col, lbl in [
        ("welfare", "Welfare Metric (PCINC vs PCEXP)"),
        ("food_standard", "Food Standard (RA8976 vs Raw MILP)"),
        ("housing", "Housing Tenure (Owner vs Renter)"),
        ("scale_theta", "Equivalence Scale (theta 0.50-1.00)"),
        ("buffer_tier", "Buffer Tier (5% Anker vs SRL)"),
        ("cooling_adj", "Tropical Cooling Add-on (Mastrucci 2022)"),
    ]:
        gmeans = out.groupby(col)["p0_pct"].transform("mean").to_numpy(dtype=float)
        ss_c = float(np.sum((gmeans - y_all.mean()) ** 2))
        ss_main += ss_c
        v_rows.append({
            "axis_key": col,
            "axis_label": lbl,
            "ss": round(ss_c, 2),
            "variance_share_pct": round(ss_c / max(ss_tot, 1e-9) * 100.0, 2),
            "range_pp": round(float(out.groupby(col)["p0_pct"].mean().max() - out.groupby(col)["p0_pct"].mean().min()), 2),
        })
    ss_int = max(0.0, ss_tot - ss_main)
    v_rows.append({"axis_key": "interactions", "axis_label": "Higher-Order Interactions", "ss": round(ss_int, 2), "variance_share_pct": round(ss_int / max(ss_tot, 1e-9) * 100.0, 2), "range_pp": np.nan})
    atomic_to_csv(pd.DataFrame(v_rows).sort_values("variance_share_pct", ascending=False), out_dir / "d4_spec_curve_variance_decomp.csv", index=False)

    print(f"[04] 128-fork Spec Curve: min={out['p0_pct'].min():.2f}%, med={obs_med:.2f}%, max={out['p0_pct'].max():.2f}%, distinct={out['p0_pct'].nunique()}/128 | joint p(med>20%)={p_med:.4f}")
    return out


def _test_rsd(
    label: str,
    r_a: np.ndarray, w_a: np.ndarray, st_a: np.ndarray, cl_a: np.ndarray,
    r_b: np.ndarray, w_b: np.ndarray, st_b: np.ndarray, cl_b: np.ndarray,
    z_grid: np.ndarray,
    order: int = 1,
) -> dict:
    """Davidson & Duclos (2013) intersection-union min-t test for restricted stochastic dominance: H0 = non-dominance."""
    t_vals = []
    d_vals = []
    for z in z_grid:
        ga = np.where(r_a < z, ((z - r_a) / z) ** (order - 1), 0.0)
        gb = np.where(r_b < z, ((z - r_b) / z) ** (order - 1), 0.0)
        da = float(np.sum(ga * w_a) / w_a.sum())
        db = float(np.sum(gb * w_b) / w_b.sum())
        sea = taylor_se_ratio(ga * w_a, w_a, st_a, cl_a)
        seb = taylor_se_ratio(gb * w_b, w_b, st_b, cl_b)
        se_diff = float(np.sqrt(sea ** 2 + seb ** 2))
        diff = da - db  # > 0 means A has higher poverty than B (i.e. B dominates A!)
        d_vals.append(diff)
        t_vals.append(diff / max(se_diff, 1e-9))
    t_arr = np.array(t_vals)
    # Test B dominates A (all diff > 0) vs A dominates B (all diff < 0)
    t_min_b_dom_a = float(np.min(t_arr))
    t_min_a_dom_b = float(np.min(-t_arr))
    if t_min_b_dom_a >= t_min_a_dom_b:
        t_stat = t_min_b_dom_a
        direction = "B_dominates_A" if t_stat > 0 else "Crossing/Inconclusive"
    else:
        t_stat = t_min_a_dom_b
        direction = "A_dominates_B" if t_stat > 0 else "Crossing/Inconclusive"
    p_val = float(min(1.0, 2.0 * (1.0 - norm.cdf(t_stat)))) if t_stat > 0 else 1.0
    return {
        "comparison": label,
        "order": order,
        "order_label": "1st-order (Headcount)" if order == 1 else "2nd-order (Gap/Deficit)",
        "z_min_ratio": round(float(z_grid[0]), 2),
        "z_max_ratio": round(float(z_grid[-1]), 2),
        "n_grid": len(z_grid),
        "min_t_stat": round(t_stat, 2),
        "p_value_iut": round(p_val, 5),
        "mean_diff_pp": round(float(np.mean(d_vals)) * 100.0, 2),
        "result": direction if p_val < 0.05 else "No strict dominance (p>=0.05)",
    }


def _run_stochastic_dominance(dfs: dict[int, pd.DataFrame], basket: pd.DataFrame, ratios: dict, out_dir: Path) -> None:
    z_grid = np.linspace(0.55, 1.25, 25)
    norm_r = {}
    for yr in (2021, 2023, 2025):
        d = dfs[yr]
        z = _attach_thresholds(d, yr, basket, ratios, theta=0.73)
        norm_r[yr] = d["toinc"].to_numpy(dtype=float) / z

    rows = []
    # Temporal dominance (2025 vs 2023, 2025 vs 2021)
    for y_a, y_b in [(2021, 2023), (2023, 2025), (2021, 2025)]:
        for order in (1, 2):
            rows.append(_test_rsd(
                f"{y_a} (A) vs {y_b} (B)",
                norm_r[y_a], dfs[y_a]["mem_w"].to_numpy(), dfs[y_a]["domain_id"].to_numpy(), dfs[y_a]["psu_id"].to_numpy(),
                norm_r[y_b], dfs[y_b]["mem_w"].to_numpy(), dfs[y_b]["domain_id"].to_numpy(), dfs[y_b]["psu_id"].to_numpy(),
                z_grid, order=order,
            ))

    # Regional pairwise dominance in 2025
    d25 = dfs[2025]
    r25 = norm_r[2025]
    for rg_a, rg_b in [(4, 13), (3, 4), (8, 7), (19, 11), (5, 7)]:
        ma = (d25["regn_18"] == rg_a).to_numpy()
        mb = (d25["regn_18"] == rg_b).to_numpy()
        rows.append(_test_rsd(
            f"2025 {REGN_SHORT_MAP[rg_a]} (A) vs {REGN_SHORT_MAP[rg_b]} (B)",
            r25[ma], d25["mem_w"].to_numpy()[ma], d25["domain_id"].to_numpy()[ma], d25["psu_id"].to_numpy()[ma],
            r25[mb], d25["mem_w"].to_numpy()[mb], d25["domain_id"].to_numpy()[mb], d25["psu_id"].to_numpy()[mb],
            z_grid, order=1,
        ))
    out = pd.DataFrame(rows)
    atomic_to_csv(out, out_dir / "d4_stochastic_dominance_tests.csv", index=False)
    print(f"[04] Davidson-Duclos (2013) RSD tests: {len(out)} pairs over [0.55, 1.25] x DLF")


def main() -> None:
    args = parse_cli("Stage 4 (v2.0): 5-Rung Living Standards Ladder, Superlative CPI, 128-Fork SCA & RSD.")
    depdev_dir, out_dir = resolve_dirs(args.depdev_dir, args.out_dir)
    with duckdb.connect() as con:
        basket = pd.read_csv(out_dir / "d3_regional_dignified_basket.csv")
        ratios = _load_dls_cpi_ratios(out_dir, basket)
        dfs = {yr: load_fies_coicop(con, depdev_dir, yr) for yr in (2021, 2023, 2025)}
        tot_hh = sum(len(d) for d in dfs.values())
        print(f"[04] Loaded FIES 2021-2025: total N={tot_hh:,} HHs")
        _, torn_to_25 = _compute_superlative_indices(dfs, out_dir)
        df_l, _ = _run_ladder(dfs, basket, ratios, out_dir)
        _run_shapley(dfs, basket, ratios, out_dir)
        _run_spec_curve_128(dfs[2025], dfs[2021], basket, ratios, torn_to_25, out_dir)
        _run_stochastic_dominance(dfs, basket, ratios, out_dir)
        inc25 = df_l[(df_l["year"] == 2025) & (df_l["metric"] == "PCINC")].iloc[0]
        print(f"[04] 2025 PCINC Headline: PSA={inc25['cum_p0_psa_pct']:.2f}%, DLF(0.73)={inc25['p0_dlf_eoscale_pct']:.2f}%, SRL={inc25['p0_srl_pct']:.2f}%, SPL={inc25['p0_wb_spl_pct']:.2f}%, PG={inc25['wb_prosperity_gap_28']:.2f}")


if __name__ == "__main__":
    main()
