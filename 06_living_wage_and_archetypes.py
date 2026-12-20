# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "pandas>=2.2",
#   "numpy>=1.26",
#   "duckdb>=1.1",
# ]
# ///
"""Stage 6: 18-Region Living Wage (2025 PH Tax Wedge), Wage Audit, LIMTIP Overwork, 7 HH Archetypes & WG-SS PWD Extra Cost."""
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
    find_fies_lfs,
    gross_to_net_2025,
    harmonize_regn_18,
    load_nwpc_wages,
    parse_cli,
    resolve_dirs,
    solve_gross_from_net_2025,
    weighted_mean,
    weighted_quantile,
    wls_clustered_se,
)

# 21.75 workdays/mo (5-day week) vs 26.08 workdays/mo (6-day NWPC statutory factor: 313/12)
DAYS_5WK = 21.75
DAYS_6WK = 313.0 / 12.0


def _load_fies_lfs_2025_hh_and_members(con: duckdb.DuckDBPyConnection, depdev_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    f_hh, f_mem = find_fies_lfs(depdev_dir, 2025)
    sp_hh = f_hh.as_posix().replace("'", "''")
    sp_mem = f_mem.as_posix().replace("'", "''")

    # Member-level labor + WG-SS disability flags
    q_mem = f"""
    SELECT
      TRIM(CAST(m.SEQNO AS VARCHAR)) AS seq_no,
      TRY_CAST(TRIM(CAST(h.W_REGN_R9SULU AS VARCHAR)) AS INT) AS regn_raw,
      TRY_CAST(TRIM(CAST(h.W_PROV AS VARCHAR)) AS INT) AS wprov,
      TRY_CAST(TRIM(CAST(h.URBAN AS VARCHAR)) AS INT) AS urb,
      TRY_CAST(TRIM(CAST(m.C03_REL AS VARCHAR)) AS INT) AS rel,
      TRY_CAST(TRIM(CAST(m.C04_SEX AS VARCHAR)) AS INT) AS sex,
      TRY_CAST(TRIM(CAST(m.C05_AGE AS VARCHAR)) AS INT) AS age,
      TRY_CAST(TRIM(CAST(m.C07_GRADE AS VARCHAR)) AS INT) AS grade,
      TRY_CAST(TRIM(CAST(m.CYRS_SCHOOLING AS VARCHAR)) AS DOUBLE) AS yrs_school,
      TRY_CAST(TRIM(CAST(m.C08_CURSCH AS VARCHAR)) AS INT) AS cursch,
      TRY_CAST(TRIM(CAST(m.CNEWEMPSTAT AS VARCHAR)) AS INT) AS empstat,
      TRY_CAST(TRIM(CAST(m.C23_PCLASS AS VARCHAR)) AS INT) AS pclass,
      TRY_CAST(TRIM(CAST(m.C17_NATEM AS VARCHAR)) AS INT) AS natem,
      CAST(FLOOR(TRY_CAST(TRIM(CAST(m.CC14_MAJOR_OCC AS VARCHAR)) AS INT) / 10) AS INT) AS occ_major,
      TRY_CAST(TRIM(CAST(m.CC16_MAJOR_IND AS VARCHAR)) AS INT) AS ind_major,
      TRY_CAST(TRIM(CAST(m.C18_PNWHRS AS VARCHAR)) AS DOUBLE) AS nhrs_day,
      TRY_CAST(TRIM(CAST(m.C25_PBASIC AS VARCHAR)) AS DOUBLE) AS daily_pay,
      TRY_CAST(TRIM(CAST(m.C28_THOURS AS VARCHAR)) AS DOUBLE) AS thours_wk,
      TRY_CAST(TRIM(CAST(m.C47_SEEING AS VARCHAR)) AS INT) AS wg_see,
      TRY_CAST(TRIM(CAST(m.C48_HEARING AS VARCHAR)) AS INT) AS wg_hear,
      TRY_CAST(TRIM(CAST(m.C49_WALKING AS VARCHAR)) AS INT) AS wg_walk,
      TRY_CAST(TRIM(CAST(m.C50_REMEMBER AS VARCHAR)) AS INT) AS wg_rem,
      TRY_CAST(TRIM(CAST(m.C51_SELFCARE AS VARCHAR)) AS INT) AS wg_self,
      TRY_CAST(TRIM(CAST(m.C52_UNDERSTAND AS VARCHAR)) AS INT) AS wg_comm,
      COALESCE(TRY_CAST(TRIM(CAST(m.CPWGTPRV AS VARCHAR)) AS DOUBLE), TRY_CAST(TRIM(CAST(h.RFACT AS VARCHAR)) AS DOUBLE)) AS pw
    FROM read_csv_auto('{sp_mem}', all_varchar=true) m
    INNER JOIN read_csv_auto('{sp_hh}', all_varchar=true) h
      ON TRIM(CAST(m.SEQNO AS VARCHAR)) = TRIM(CAST(h.SEQNO AS VARCHAR))
    """
    mdf = con.execute(q_mem).df()
    mdf["regn_18"] = harmonize_regn_18(mdf["regn_raw"].fillna(-1).to_numpy(), mdf["wprov"].fillna(-1).to_numpy())

    # Aggregate HH table including WG-SS disability domains & LIMTIP hours
    q_hh = f"""
    WITH mr AS (
      SELECT
        TRIM(CAST(SEQNO AS VARCHAR)) AS seq_no,
        TRY_CAST(TRIM(CAST(C03_REL AS VARCHAR)) AS INT) AS rel,
        TRY_CAST(TRIM(CAST(C04_SEX AS VARCHAR)) AS INT) AS sex,
        TRY_CAST(TRIM(CAST(C05_AGE AS VARCHAR)) AS INT) AS age,
        COALESCE(TRY_CAST(TRIM(CAST(CYRS_SCHOOLING AS VARCHAR)) AS DOUBLE), 0.0) AS yrs_sch,
        TRY_CAST(TRIM(CAST(C08_CURSCH AS VARCHAR)) AS INT) AS cursch,
        TRY_CAST(TRIM(CAST(CNEWEMPSTAT AS VARCHAR)) AS INT) AS emp,
        TRY_CAST(TRIM(CAST(C23_PCLASS AS VARCHAR)) AS INT) AS pcls,
        TRY_CAST(TRIM(CAST(C17_NATEM AS VARCHAR)) AS INT) AS nat,
        LEAST(GREATEST(COALESCE(TRY_CAST(TRIM(CAST(C28_THOURS AS VARCHAR)) AS DOUBLE), 0.0), 0.0), 112.0) AS thrs,
        TRY_CAST(TRIM(CAST(C47_SEEING AS VARCHAR)) AS INT) AS wg_see,
        TRY_CAST(TRIM(CAST(C48_HEARING AS VARCHAR)) AS INT) AS wg_hear,
        TRY_CAST(TRIM(CAST(C49_WALKING AS VARCHAR)) AS INT) AS wg_walk,
        TRY_CAST(TRIM(CAST(C50_REMEMBER AS VARCHAR)) AS INT) AS wg_rem,
        TRY_CAST(TRIM(CAST(C51_SELFCARE AS VARCHAR)) AS INT) AS wg_self,
        TRY_CAST(TRIM(CAST(C52_UNDERSTAND AS VARCHAR)) AS INT) AS wg_comm
      FROM read_csv_auto('{sp_mem}', all_varchar=true)
    ),
    mh AS (
      SELECT
        seq_no,
        COUNT(*) AS n_mem,
        MAX(CASE WHEN rel=1 THEN age END) AS head_age,
        MAX(CASE WHEN rel=1 THEN CASE WHEN sex=2 THEN 1 ELSE 0 END END) AS head_female,
        MAX(CASE WHEN rel=1 THEN yrs_sch END) AS head_yrs_sch,
        SUM(CASE WHEN age < 6 THEN 1 ELSE 0 END) AS n_lt6,
        SUM(CASE WHEN age BETWEEN 6 AND 14 THEN 1 ELSE 0 END) AS n_6_14,
        SUM(CASE WHEN age BETWEEN 15 AND 17 THEN 1 ELSE 0 END) AS n_15_17,
        SUM(CASE WHEN age >= 65 THEN 1 ELSE 0 END) AS n_65p,
        SUM(CASE WHEN age BETWEEN 18 AND 64 THEN 1 ELSE 0 END) AS n_18_64,
        SUM(CASE WHEN age BETWEEN 25 AND 59 THEN 1 ELSE 0 END) AS n_25_59,
        SUM(CASE WHEN emp=1 AND age BETWEEN 18 AND 64 THEN LEAST(thrs / 40.0, 1.0) ELSE 0.0 END) AS fte_workers,
        SUM(CASE WHEN emp=1 THEN 1 ELSE 0 END) AS n_emp,
        SUM(CASE WHEN emp=1 AND thrs > 48.0 THEN 1 ELSE 0 END) AS n_over48,
        SUM(CASE WHEN age >= 15 AND COALESCE(cursch, 2) <> 1 AND emp=1 THEN 1 ELSE 0 END) AS n_nonstud_emp,
        SUM(CASE WHEN age >= 15 AND COALESCE(cursch, 2) <> 1 THEN 1 ELSE 0 END) AS n_cap_adults,
        SUM(CASE WHEN emp=1 AND pcls IN (1,2) AND nat=1 THEN 1 ELSE 0 END) AS n_formal,
        SUM(CASE WHEN age >= 5 AND (wg_see>=3 OR wg_hear>=3 OR wg_walk>=3 OR wg_rem>=3 OR wg_self>=3 OR wg_comm>=3) THEN 1 ELSE 0 END) AS n_pwd_wg3,
        SUM(CASE WHEN age >= 5 AND ((CASE WHEN wg_see>=2 THEN 1 ELSE 0 END) + (CASE WHEN wg_hear>=2 THEN 1 ELSE 0 END) + (CASE WHEN wg_walk>=2 THEN 1 ELSE 0 END) + (CASE WHEN wg_rem>=2 THEN 1 ELSE 0 END) + (CASE WHEN wg_self>=2 THEN 1 ELSE 0 END) + (CASE WHEN wg_comm>=2 THEN 1 ELSE 0 END)) >= 2 THEN 1 ELSE 0 END) AS n_pwd_multi2,
        SUM(CASE WHEN age >= 5 AND wg_see>=3 THEN 1 ELSE 0 END) AS n_pwd_see,
        SUM(CASE WHEN age >= 5 AND wg_hear>=3 THEN 1 ELSE 0 END) AS n_pwd_hear,
        SUM(CASE WHEN age >= 5 AND wg_walk>=3 THEN 1 ELSE 0 END) AS n_pwd_walk,
        SUM(CASE WHEN age >= 5 AND wg_rem>=3 THEN 1 ELSE 0 END) AS n_pwd_rem,
        SUM(CASE WHEN age >= 5 AND wg_self>=3 THEN 1 ELSE 0 END) AS n_pwd_self,
        SUM(CASE WHEN age >= 5 AND wg_comm>=3 THEN 1 ELSE 0 END) AS n_pwd_comm,
        SUM(CASE WHEN age BETWEEN 18 AND 64 AND (wg_see>=3 OR wg_hear>=3 OR wg_walk>=3 OR wg_rem>=3 OR wg_self>=3 OR wg_comm>=3) THEN 1 ELSE 0 END) AS n_pwd_workage,
        SUM(CASE WHEN age >= 5 AND (wg_see=4 OR wg_hear=4 OR wg_walk=4 OR wg_rem=4 OR wg_self=4 OR wg_comm=4) THEN 1 ELSE 0 END) AS n_pwd_wg4,
        SUM(CASE WHEN age BETWEEN 5 AND 17 AND (wg_see>=3 OR wg_hear>=3 OR wg_walk>=3 OR wg_rem>=3 OR wg_self>=3 OR wg_comm>=3) THEN 1 ELSE 0 END) AS n_pwd_child,
        SUM(CASE WHEN age >= 65 AND (wg_see>=3 OR wg_hear>=3 OR wg_walk>=3 OR wg_rem>=3 OR wg_self>=3 OR wg_comm>=3) THEN 1 ELSE 0 END) AS n_pwd_elder,
        SUM(CASE WHEN age >= 15 AND COALESCE(cursch, 2) <> 1 AND sex=1 THEN 1 ELSE 0 END) AS n_m_cap,
        SUM(CASE WHEN age >= 15 AND COALESCE(cursch, 2) <> 1 AND sex=2 THEN 1 ELSE 0 END) AS n_f_cap,
        SUM(CASE WHEN age >= 15 AND COALESCE(cursch, 2) <> 1 AND sex=1 THEN thrs ELSE 0.0 END) AS m_paid_hrs,
        SUM(CASE WHEN age >= 15 AND COALESCE(cursch, 2) <> 1 AND sex=2 THEN thrs ELSE 0.0 END) AS f_paid_hrs,
        SUM(CASE WHEN age >= 15 AND COALESCE(cursch, 2) <> 1 AND sex=1 AND emp=1 THEN 1 ELSE 0 END) AS n_m_emp,
        SUM(CASE WHEN age >= 15 AND COALESCE(cursch, 2) <> 1 AND sex=2 AND emp=1 THEN 1 ELSE 0 END) AS n_f_emp,
        SUM(CASE WHEN age >= 15 AND COALESCE(cursch, 2) <> 1 THEN thrs ELSE 0.0 END) AS sum_adult_hrs
      FROM mr
      GROUP BY 1
    )
    SELECT
      TRIM(CAST(h.SEQNO AS VARCHAR)) AS seq_no,
      TRY_CAST(TRIM(CAST(h.W_REGN_R9SULU AS VARCHAR)) AS INT) AS regn_raw,
      TRY_CAST(TRIM(CAST(h.W_PROV AS VARCHAR)) AS INT) AS wprov,
      TRIM(CAST(h.RPROV AS VARCHAR)) AS domain_id,
      TRIM(CAST(h.RPSU AS VARCHAR)) AS rpsu,
      TRY_CAST(TRIM(CAST(h.URBAN AS VARCHAR)) AS INT) AS urb,
      TRY_CAST(TRIM(CAST(h.FSIZE AS VARCHAR)) AS DOUBLE) AS fsize,
      TRY_CAST(TRIM(CAST(h.RFACT AS VARCHAR)) AS DOUBLE) AS rfact,
      TRY_CAST(TRIM(CAST(h.MEM_RFACT AS VARCHAR)) AS DOUBLE) AS mem_w,
      TRY_CAST(TRIM(CAST(h.TOINC AS VARCHAR)) AS DOUBLE) AS toinc,
      TRY_CAST(TRIM(CAST(h.TOTEX AS VARCHAR)) AS DOUBLE) AS totex,
      TRY_CAST(TRIM(CAST(h.FOOD AS VARCHAR)) AS DOUBLE) AS food,
      TRY_CAST(TRIM(CAST(h.HEALTH AS VARCHAR)) AS DOUBLE) AS health,
      TRY_CAST(TRIM(CAST(h.RENTVAL AS VARCHAR)) AS DOUBLE) AS rentval,
      TRY_CAST(TRIM(CAST(h.CLOTH AS VARCHAR)) AS DOUBLE) AS cloth,
      TRY_CAST(TRIM(CAST(h.FURNISHING AS VARCHAR)) AS DOUBLE) AS furnishing,
      TRY_CAST(TRIM(CAST(h.COMMUNICATION AS VARCHAR)) AS DOUBLE) AS communication,
      TRY_CAST(TRIM(CAST(h.RECREATION AS VARCHAR)) AS DOUBLE) AS recreation,
      TRY_CAST(TRIM(CAST(h.DURABLE AS VARCHAR)) AS DOUBLE) AS durable,
      TRY_CAST(TRIM(CAST(h.WAGES AS VARCHAR)) AS DOUBLE) AS wages_inc,
      m.* EXCLUDE (seq_no)
    FROM read_csv_auto('{sp_hh}', all_varchar=true) h
    INNER JOIN mh m ON TRIM(CAST(h.SEQNO AS VARCHAR)) = m.seq_no
    WHERE TRY_CAST(TRIM(CAST(h.RFACT AS VARCHAR)) AS DOUBLE) > 0
      AND TRY_CAST(TRIM(CAST(h.FSIZE AS VARCHAR)) AS DOUBLE) > 0
      AND TRY_CAST(TRIM(CAST(h.MEM_RFACT AS VARCHAR)) AS DOUBLE) > 0
      AND TRY_CAST(TRIM(CAST(h.TOINC AS VARCHAR)) AS DOUBLE) >= 0
      AND TRY_CAST(TRIM(CAST(h.TOTEX AS VARCHAR)) AS DOUBLE) > 0
    """
    hdf = con.execute(q_hh).df()
    hdf["regn_18"] = harmonize_regn_18(hdf["regn_raw"].fillna(-1).to_numpy(), hdf["wprov"].fillna(-1).to_numpy())
    hdf["psu_id"] = hdf["regn_18"].astype(str) + "_" + hdf["domain_id"].astype(str) + "_" + hdf["rpsu"].astype(str)
    hdf["pcinc"] = hdf["toinc"] / hdf["fsize"]
    hdf["pcexp"] = hdf["totex"] / hdf["fsize"]
    return hdf, mdf


def _run_regional_living_wage(hdf: pd.DataFrame, basket: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    nwpc = load_nwpc_wages(out_dir)
    nwpc25 = {int(r["regn"]): float(r["wage_daily_high_php"]) for _, r in nwpc[nwpc["year"] == 2025].iterrows()}
    rows = []
    for rg in REGN_18_ORDER:
        b_reg = basket[basket["regn"] == rg]
        pop_w = b_reg["pop_w_m"].to_numpy(dtype=float)
        net_dlf_4 = weighted_mean(b_reg["dlf_4_owner_mo"], pop_w)
        net_srl_4 = weighted_mean(b_reg["srl_4_owner_mo"], pop_w)
        net_dlf_5 = weighted_mean(b_reg["dlf_5_owner_mo"], pop_w)

        # Empirical FTE workers per prime-age (25-59) multi-adult family (Anker Ch. 13 bounds: [1.30, 1.90])
        sub = hdf[(hdf["regn_18"] == rg) & (hdf["n_25_59"] >= 1) & (hdf["n_emp"] >= 1) & (hdf["fsize"] >= 2)]
        raw_fte = weighted_mean(sub["fte_workers"].clip(1.0, 2.5), sub["rfact"])
        emp_fte = float(np.clip(raw_fte, 1.30, 1.90))

        g_single = solve_gross_from_net_2025(net_dlf_4, include_13th_month=False)
        g_emp = solve_gross_from_net_2025(net_dlf_4 / emp_fte, include_13th_month=False)
        g_emp_13 = solve_gross_from_net_2025(net_dlf_4 / emp_fte, include_13th_month=True)
        g_dual = solve_gross_from_net_2025(net_dlf_4 / 2.0, include_13th_month=False)
        g_srl_emp = solve_gross_from_net_2025(net_srl_4 / emp_fte, include_13th_month=False)
        g_5pax_emp = solve_gross_from_net_2025(net_dlf_5 / emp_fte, include_13th_month=False)

        nw_day = nwpc25[rg]
        nw_mo_26 = nw_day * DAYS_6WK
        lw_day_26 = g_emp["gross_mo"] / DAYS_6WK
        lw_day_21 = g_emp["gross_mo"] / DAYS_5WK

        rows.append({
            "regn": rg,
            "region_short": REGN_SHORT_MAP[rg],
            "pop_w_m": round(float(pop_w.sum()), 3),
            "net_dlf_4_mo_php": round(net_dlf_4, 2),
            "net_srl_4_mo_php": round(net_srl_4, 2),
            "net_dlf_5_mo_php": round(net_dlf_5, 2),
            "empirical_fte_workers": round(emp_fte, 3),
            "gross_lw_1fte_mo": g_single["gross_mo"],
            "gross_lw_emp_fte_mo": g_emp["gross_mo"],
            "gross_lw_emp_fte_13th_mo": g_emp_13["gross_mo"],
            "gross_lw_2fte_mo": g_dual["gross_mo"],
            "gross_srl_emp_fte_mo": g_srl_emp["gross_mo"],
            "gross_lw_5pax_emp_fte_mo": g_5pax_emp["gross_mo"],
            "sss_ee_mo": g_emp["sss_ee"],
            "philhealth_ee_mo": g_emp["philhealth_ee"],
            "pagibig_ee_mo": g_emp["pagibig_ee"],
            "train_tax_mo": g_emp["tax_mo"],
            "total_ee_wedge_mo": g_emp["total_wedge_mo"],
            "employer_cost_emp_fte_mo": g_emp["employer_cost_mo"],
            "daily_lw_emp_fte_26d": round(lw_day_26, 2),
            "daily_lw_emp_fte_21d": round(lw_day_21, 2),
            "daily_lw_1fte_26d": round(g_single["gross_mo"] / DAYS_6WK, 2),
            "nwpc_2025_daily_php": round(nw_day, 2),
            "nwpc_2025_mo_26d_php": round(nw_mo_26, 2),
            "lw_emp_fte_to_nwpc_ratio": round(lw_day_26 / nw_day, 3),
            "nwpc_shortfall_pct": round((1.0 - nw_day / lw_day_26) * 100.0, 1),
        })
    df_lw = pd.DataFrame(rows)
    atomic_to_csv(df_lw, out_dir / "d6_regional_living_wage.csv", index=False)
    nat_lw = weighted_mean(df_lw["gross_lw_emp_fte_mo"], df_lw["pop_w_m"])
    nat_nw = weighted_mean(df_lw["nwpc_2025_mo_26d_php"], df_lw["pop_w_m"])
    nat_fte = weighted_mean(df_lw["empirical_fte_workers"], df_lw["pop_w_m"])
    print(f"[06] Nat. 4-pax Living Wage (Emp FTE={nat_fte:.2f}): PHP {nat_lw:,.0f}/mo (PHP {nat_lw / DAYS_6WK:,.0f}/d @26d) vs NWPC PHP {nat_nw:,.0f}/mo (ratio={nat_lw / nat_nw:.2f}x)")
    return df_lw


def _run_wage_sector_occ_audit(mdf: pd.DataFrame, lw_df: pd.DataFrame, out_dir: Path) -> None:
    lw_map = {int(r["regn"]): float(r["daily_lw_emp_fte_26d"]) for _, r in lw_df.iterrows()}
    lw1_map = {int(r["regn"]): float(r["daily_lw_1fte_26d"]) for _, r in lw_df.iterrows()}
    nw_map = {int(r["regn"]): float(r["nwpc_2025_daily_php"]) for _, r in lw_df.iterrows()}

    w = mdf[(mdf["empstat"] == 1) & (mdf["daily_pay"] > 0) & (mdf["pw"] > 0)].copy()
    w["is_formal"] = (w["pclass"].isin([1, 2]) & (w["natem"] == 1)).astype(int)
    w["lw_emp"] = w["regn_18"].map(lw_map)
    w["lw_1"] = w["regn_18"].map(lw1_map)
    w["nwpc"] = w["regn_18"].map(nw_map)
    w["below_nwpc"] = (w["daily_pay"] < w["nwpc"]).astype(float)
    w["below_lw_emp"] = (w["daily_pay"] < w["lw_emp"]).astype(float)
    w["below_lw_1"] = (w["daily_pay"] < w["lw_1"]).astype(float)

    occ_labels = {
        1: "Managers", 2: "Professionals", 3: "Technicians & Assoc. Prof.",
        4: "Clerical Support", 5: "Service & Sales", 6: "Skilled Agri/Fishery",
        7: "Craft & Trades", 8: "Plant & Machine Operators", 9: "Elementary Occupations",
        0: "Armed Forces",
    }

    rows = []
    # National + Formal/Informal
    for grp, sub in [("All Wage Earners", w), ("Formal Permanent", w[w["is_formal"] == 1]), ("Informal / Non-Permanent", w[w["is_formal"] == 0])]:
        pw = sub["pw"].to_numpy(dtype=float)
        rows.append({
            "panel": "Contract_Status", "group_key": grp, "n_workers": len(sub),
            "median_daily_pay_php": round(float(weighted_quantile(sub["daily_pay"].to_numpy(), [0.50], pw)[0]), 2),
            "median_mo_26d_php": round(float(weighted_quantile(sub["daily_pay"].to_numpy(), [0.50], pw)[0]) * DAYS_6WK, 0),
            "pct_below_nwpc": round(weighted_mean(sub["below_nwpc"], pw) * 100.0, 2),
            "pct_below_lw_emp_fte": round(weighted_mean(sub["below_lw_emp"], pw) * 100.0, 2),
            "pct_below_lw_1fte": round(weighted_mean(sub["below_lw_1"], pw) * 100.0, 2),
        })

    # By PSOC Major Occupation
    for code, lbl in occ_labels.items():
        sub = w[w["occ_major"] == code]
        if len(sub) < 50:
            continue
        pw = sub["pw"].to_numpy(dtype=float)
        rows.append({
            "panel": "Occupation", "group_key": lbl, "n_workers": len(sub),
            "median_daily_pay_php": round(float(weighted_quantile(sub["daily_pay"].to_numpy(), [0.50], pw)[0]), 2),
            "median_mo_26d_php": round(float(weighted_quantile(sub["daily_pay"].to_numpy(), [0.50], pw)[0]) * DAYS_6WK, 0),
            "pct_below_nwpc": round(weighted_mean(sub["below_nwpc"], pw) * 100.0, 2),
            "pct_below_lw_emp_fte": round(weighted_mean(sub["below_lw_emp"], pw) * 100.0, 2),
            "pct_below_lw_1fte": round(weighted_mean(sub["below_lw_1"], pw) * 100.0, 2),
        })

    # By Broad Industry
    ind_g = np.where(w["ind_major"].between(1, 3), "Agriculture/Fishery",
                     np.where(w["ind_major"].between(5, 43), "Industry/Construction/Mfg",
                              np.where(w["ind_major"] >= 45, "Services", "Other")))
    w["ind_broad"] = ind_g
    for lbl in ["Agriculture/Fishery", "Industry/Construction/Mfg", "Services"]:
        sub = w[w["ind_broad"] == lbl]
        pw = sub["pw"].to_numpy(dtype=float)
        rows.append({
            "panel": "Sector", "group_key": lbl, "n_workers": len(sub),
            "median_daily_pay_php": round(float(weighted_quantile(sub["daily_pay"].to_numpy(), [0.50], pw)[0]), 2),
            "median_mo_26d_php": round(float(weighted_quantile(sub["daily_pay"].to_numpy(), [0.50], pw)[0]) * DAYS_6WK, 0),
            "pct_below_nwpc": round(weighted_mean(sub["below_nwpc"], pw) * 100.0, 2),
            "pct_below_lw_emp_fte": round(weighted_mean(sub["below_lw_emp"], pw) * 100.0, 2),
            "pct_below_lw_1fte": round(weighted_mean(sub["below_lw_1"], pw) * 100.0, 2),
        })

    # By Region
    for rg in REGN_18_ORDER:
        sub = w[w["regn_18"] == rg]
        pw = sub["pw"].to_numpy(dtype=float)
        rows.append({
            "panel": "Region", "group_key": REGN_SHORT_MAP[rg], "n_workers": len(sub),
            "median_daily_pay_php": round(float(weighted_quantile(sub["daily_pay"].to_numpy(), [0.50], pw)[0]), 2),
            "median_mo_26d_php": round(float(weighted_quantile(sub["daily_pay"].to_numpy(), [0.50], pw)[0]) * DAYS_6WK, 0),
            "pct_below_nwpc": round(weighted_mean(sub["below_nwpc"], pw) * 100.0, 2),
            "pct_below_lw_emp_fte": round(weighted_mean(sub["below_lw_emp"], pw) * 100.0, 2),
            "pct_below_lw_1fte": round(weighted_mean(sub["below_lw_1"], pw) * 100.0, 2),
        })

    out = pd.DataFrame(rows)
    atomic_to_csv(out, out_dir / "d6_wage_audit_by_sector_occ.csv", index=False)
    all_w = out[out["group_key"] == "All Wage Earners"].iloc[0]
    print(f"[06] Wage audit (n={int(all_w['n_workers']):,}): {all_w['pct_below_nwpc']:.1f}% < NWPC | {all_w['pct_below_lw_emp_fte']:.1f}% < Emp-FTE LW | {all_w['pct_below_lw_1fte']:.1f}% < 1-FTE LW")

    # External validation vs PSA OpenSTAT 2024 OWS (>=10 workers) & Reconciliation Table
    ows_path = out_dir / "e1_openstat_ows_2024.csv"
    if ows_path.exists():
        ows = pd.read_csv(ows_path)
        ows_r = ows[ows["panel"] == "Region"].copy()
        name_to_rg = {
            "PHILIPPINES": 0, "NATIONAL CAPITAL REGION": 13, "CORDILLERA ADMINISTRATIVE REGION": 14,
            "REGION I": 1, "REGION II": 2, "REGION III": 3, "REGION IV-A": 4, "MIMAROPA": 17,
            "REGION V": 5, "REGION VI": 6, "REGION VII": 7, "REGION VIII": 8, "REGION IX": 9,
            "REGION X": 10, "REGION XI": 11, "REGION XII": 12, "REGION XIII": 16, "BANGSAMORO": 19,
        }
        v_rows = []
        w_form = w[w["is_formal"] == 1]
        name_to_rg_sorted = sorted(name_to_rg.items(), key=lambda kv: -len(kv[0]))
        for _, r in ows_r.iterrows():
            gl = str(r["group_label"]).lstrip(".").upper().strip()
            rg = next((code for k, code in name_to_rg_sorted if gl.startswith(k)), -1)
            if rg < 0:
                continue
            ows_val = pd.to_numeric(r.get("2024 Wage Rate"), errors="coerce")
            if not np.isfinite(ows_val):
                continue
            sub_f = w_form if rg == 0 else w_form[w_form["regn_18"] == rg]
            if len(sub_f) < 30:
                continue
            lfs_mo = weighted_mean(sub_f["daily_pay"], sub_f["pw"]) * DAYS_6WK
            v_rows.append({
                "regn": rg,
                "region_short": "Philippines" if rg == 0 else REGN_SHORT_MAP[rg],
                "ows_2024_wage_rate_mo": round(float(ows_val), 0),
                "ows_2024_basic_pay_mo": round(float(pd.to_numeric(r.get("2024 Basic Pay"), errors="coerce")), 0),
                "lfs_2025_formal_mean_mo": round(lfs_mo, 0),
                "lfs_to_ows_ratio": round(lfs_mo / max(float(ows_val), 1.0), 3),
                "diff_pct": round((lfs_mo / max(float(ows_val), 1.0) - 1.0) * 100.0, 1),
            })
        if v_rows:
            atomic_to_csv(pd.DataFrame(v_rows), out_dir / "d6_ows_anker_validation.csv", index=False)
            print(f"  [06] Wrote d6_ows_anker_validation.csv ({len(v_rows)} regions vs PSA 2024 OWS)")

    # Reconciliation table: NWPC (RA 6727) vs Anker June 2026 vs IBON FLW ref vs Dignified LW
    nat_lw_emp = weighted_mean(lw_df["gross_lw_emp_fte_mo"], lw_df["pop_w_m"])
    nat_lw_1 = weighted_mean(lw_df["gross_lw_1fte_mo"], lw_df["pop_w_m"])
    nat_nwpc = weighted_mean(lw_df["nwpc_2025_mo_26d_php"], lw_df["pop_w_m"])
    ncr_row = lw_df[lw_df["regn"] == 13].iloc[0]
    r1_row = lw_df[lw_df["regn"] == 1].iloc[0]
    rec_rows = [
        {"benchmark": "PSA 2025 Poverty Line (4-pax, ~tab16 mean)", "scope": "Philippines", "monthly_php": round(35120.89 / 12.0 * 4.0, 0), "daily_26d_php": round(35120.89 / 12.0 * 4.0 / DAYS_6WK, 0), "fte_assumed": 1.0, "notes": "Bare calorie/basic CBN floor"},
        {"benchmark": "NWPC 2025 High-Tier Minimum Wage (RA 6727)", "scope": "Philippines (pop-wt)", "monthly_php": round(nat_nwpc, 0), "daily_26d_php": round(nat_nwpc / DAYS_6WK, 0), "fte_assumed": 1.0, "notes": "Statutory wage floor, ignores full family dignity"},
        {"benchmark": "Dignified Living Wage v2.0 (Empirical FTE)", "scope": "Philippines (pop-wt)", "monthly_php": round(nat_lw_emp, 0), "daily_26d_php": round(nat_lw_emp / DAYS_6WK, 0), "fte_assumed": round(weighted_mean(lw_df["empirical_fte_workers"], lw_df["pop_w_m"]), 2), "notes": "Anker family earner rule + exact 2025 statutory tax wedge"},
        {"benchmark": "Dignified Living Wage v2.0 (Single Earner)", "scope": "Philippines (pop-wt)", "monthly_php": round(nat_lw_1, 0), "daily_26d_php": round(nat_lw_1 / DAYS_6WK, 0), "fte_assumed": 1.0, "notes": "Upper bound assuming 1 breadwinner supports 4 pax"},
        {"benchmark": "Anker/GLWC Rural Ilocos Sur (June 2026 Gross LW)", "scope": "Region I (Rural)", "monthly_php": 19066, "daily_26d_php": round(19066 / DAYS_6WK, 0), "fte_assumed": 1.65, "notes": "External field-audited benchmark (Net LW PHP 17,440; LI PHP 28,008)"},
        {"benchmark": "Our Region I Gross Living Wage (Emp. FTE)", "scope": "Region I (All)", "monthly_php": round(float(r1_row["gross_lw_emp_fte_mo"]), 0), "daily_26d_php": round(float(r1_row["daily_lw_emp_fte_26d"]), 0), "fte_assumed": float(r1_row["empirical_fte_workers"]), "notes": "Regional comparison to Anker Rural Ilocos Sur"},
        {"benchmark": "Our NCR Gross Living Wage (Emp. FTE)", "scope": "NCR", "monthly_php": round(float(ncr_row["gross_lw_emp_fte_mo"]), 0), "daily_26d_php": round(float(ncr_row["daily_lw_emp_fte_26d"]), 0), "fte_assumed": float(ncr_row["empirical_fte_workers"]), "notes": f"vs NCR NWPC 2025 PHP {ncr_row['nwpc_2025_daily_php']:.0f}/d"},
        {"benchmark": "IBON Family Living Wage (NCR 5-pax ref., 1-earner)", "scope": "NCR (5-pax)", "monthly_php": 31800, "daily_26d_php": 1220, "fte_assumed": 1.0, "notes": "External civil-society 5-pax single-earner benchmark (indicative 2025)"},
    ]
    atomic_to_csv(pd.DataFrame(rec_rows), out_dir / "d6_wage_benchmark_reconciliation.csv", index=False)


def _run_time_overwork_dignity(hdf: pd.DataFrame, basket: pd.DataFrame, out_dir: Path) -> None:
    b_map = {(int(r["regn"]), int(r["urb"])): float(r["dlf_4_owner_mo"]) for _, r in basket.iterrows()}
    rg = hdf["regn_18"].to_numpy(dtype=int)
    u = hdf["urb"].to_numpy(dtype=int)
    fs = hdf["fsize"].to_numpy(dtype=float)
    dlf_yr = np.array([b_map.get((int(rg[i]), int(u[i])), b_map[(int(rg[i]), 1)]) * 12.0 * ((fs[i] / 4.0) ** 0.73) for i in range(len(hdf))], dtype=float)

    # Replacement wage from empirical informal audit (fallback 55 PHP/hr)
    inf_path = out_dir / "p3_informal_wage_audit.csv"
    rep_w_map: dict[int, float] = {}
    if inf_path.exists():
        ia = pd.read_csv(inf_path)
        for _, r in ia[ia["year"] == 2025].iterrows():
            if pd.notna(r.get("regn")) and str(r.get("regn")).isdigit():
                rep_w_map[int(r["regn"])] = float(np.clip(r["informal_median_hr_php"], 30.0, 100.0))
    rep_hr = np.array([rep_w_map.get(int(x), 55.0) for x in rg], dtype=float)

    # Zacharias (2011) household production norm (hr/wk) calibrated w/ PH NTTA / 2021 Oxfam-PCW NHCS (+14 h/wk if PWD in HH)
    req_hh_hrs = (
        14.0 + 3.5 * hdf["n_mem"].to_numpy()
        + np.where(hdf["n_lt6"] >= 1, 14.0 + 7.0 * np.maximum(hdf["n_lt6"] - 1, 0), 0.0)
        + np.where(hdf["n_6_14"] >= 1, 4.0, 0.0)
        + np.where(hdf["n_65p"] >= 1, 7.0, 0.0)
        + np.where(hdf["n_pwd_wg3"] >= 1, 14.0, 0.0)
    )
    cap_ad = np.maximum(hdf["n_cap_adults"].to_numpy(dtype=float), 1.0)
    paid_hrs = hdf["sum_adult_hrs"].to_numpy(dtype=float)
    comm_hrs = np.where(hdf["n_emp"] > 0, 5.0 * np.minimum(hdf["n_emp"].to_numpy(), cap_ad), 0.0)
    avail_after_sleep = 84.0 * cap_ad
    time_deficit_wk = np.maximum(0.0, paid_hrs + comm_hrs + req_hh_hrs - avail_after_sleep)
    monetized_deficit_yr = time_deficit_wk * 52.0 * rep_hr

    # Individual-level gender-disaggregated LIMTIP (Aloe 2023; 2021 Oxfam-PCW NHCS ~70% female / 30% male unpaid care share)
    n_f = hdf["n_f_cap"].to_numpy(dtype=float)
    n_m = hdf["n_m_cap"].to_numpy(dtype=float)
    f_share = np.where((n_f > 0) & (n_m > 0), 0.70, np.where(n_f > 0, 1.0, 0.0))
    m_share = 1.0 - f_share
    f_def_wk = np.where(
        n_f > 0,
        np.maximum(0.0, hdf["m_paid_hrs"].to_numpy() * 0.0 + hdf["f_paid_hrs"].to_numpy() + 5.0 * hdf["n_f_emp"].to_numpy() + req_hh_hrs * f_share - 84.0 * n_f),
        0.0,
    )
    m_def_wk = np.where(
        n_m > 0,
        np.maximum(0.0, hdf["m_paid_hrs"].to_numpy() + 5.0 * hdf["n_m_emp"].to_numpy() + req_hh_hrs * m_share - 84.0 * n_m),
        0.0,
    )
    indiv_def_wk = f_def_wk + m_def_wk
    indiv_monet_yr = indiv_def_wk * 52.0 * rep_hr

    inc = hdf["toinc"].to_numpy(dtype=float)
    wm = hdf["mem_w"].to_numpy(dtype=float)
    meets_dlf = inc >= dlf_yr
    overwork_hh = (hdf["n_over48"] >= 1).to_numpy()
    limtip_below = (inc - monetized_deficit_yr) < dlf_yr
    indiv_limtip_below = (inc - indiv_monet_yr) < dlf_yr

    rows = []
    for scope, m in [
        ("National", np.ones(len(hdf), dtype=bool)),
        ("Single-Earner w/ Child <6", ((hdf["n_emp"] == 1) & (hdf["n_lt6"] >= 1)).to_numpy()),
        ("Dual-Earner w/ Child <6", ((hdf["n_emp"] >= 2) & (hdf["n_lt6"] >= 1)).to_numpy()),
        ("Solo-Head Female w/ Child", ((hdf["head_female"] == 1) & (hdf["n_18_64"] == 1) & ((hdf["n_lt6"] + hdf["n_6_14"]) >= 1)).to_numpy()),
        ("PWD Household (WG-SS >=3)", (hdf["n_pwd_wg3"] >= 1).to_numpy()),
        ("Elderly-Only HH (65+)", ((hdf["n_65p"] >= 1) & (hdf["n_18_64"] == 0)).to_numpy()),
    ]:
        ws = wm[m]
        rows.append({
            "group": scope,
            "n_hh": int(m.sum()),
            "pct_below_dlf_income": round(weighted_mean((~meets_dlf[m]).astype(float), ws) * 100.0, 2),
            "pct_overworked_48h_plus": round(weighted_mean(overwork_hh[m].astype(float), ws) * 100.0, 2),
            "pct_overworked_dignity": round(weighted_mean((meets_dlf[m] & overwork_hh[m]).astype(float), ws) * 100.0, 2),
            "pct_time_poor_pooled": round(weighted_mean((time_deficit_wk[m] > 0).astype(float), ws) * 100.0, 2),
            "pct_female_time_poor": round(weighted_mean((f_def_wk[m] > 0).astype(float), ws) * 100.0, 2),
            "pct_male_time_poor": round(weighted_mean((m_def_wk[m] > 0).astype(float), ws) * 100.0, 2),
            "pct_below_limtip_dlf": round(weighted_mean(limtip_below[m].astype(float), ws) * 100.0, 2),
            "pct_below_indiv_limtip_dlf": round(weighted_mean(indiv_limtip_below[m].astype(float), ws) * 100.0, 2),
            "hidden_time_dignity_gap_pp": round((weighted_mean(limtip_below[m].astype(float), ws) - weighted_mean((~meets_dlf[m]).astype(float), ws)) * 100.0, 2),
            "hidden_indiv_limtip_gap_pp": round((weighted_mean(indiv_limtip_below[m].astype(float), ws) - weighted_mean((~meets_dlf[m]).astype(float), ws)) * 100.0, 2),
        })
    out = pd.DataFrame(rows)
    atomic_to_csv(out, out_dir / "d6_time_overwork_dignity.csv", index=False)
    n0 = out.iloc[0]
    print(f"[06] Time-adjusted DLF: pooled LIMTIP={n0['pct_below_limtip_dlf']:.2f}%, indiv LIMTIP={n0['pct_below_indiv_limtip_dlf']:.2f}% (female TP={n0['pct_female_time_poor']:.1f}% vs male={n0['pct_male_time_poor']:.1f}%)")


def _run_archetypes(basket: pd.DataFrame, lw_df: pd.DataFrame, out_dir: Path) -> None:
    """7 benchmark household archetypes across all 18 regions + Philippines (weighted)."""
    # Ratios relative to 4-pax baseline (1M + 1F_fort + 1C6-9 + 1C3-5)
    f_ratio = 0.937
    ame4 = 1.0 + f_ratio + 0.72 + 0.58
    archetypes = [
        ("single_1a", "Single Adult (1A)", 1.0, 1.0 / ame4, 0.0, 0.50, 1.0),
        ("solo_1c", "Solo Parent + 1 Child (1A+1C)", 2.0, (f_ratio + 0.72) / ame4, 0.55, 0.65, 1.0),
        ("solo_2c", "Solo Parent + 2 Children (1A+2C)", 3.0, (f_ratio + 0.72 + 0.58) / ame4, 1.0, 0.70, 1.0),
        ("couple_2a", "Young Couple (2A, no children)", 2.0, (1.0 + f_ratio) / ame4, 0.0, 0.85, 1.6),
        ("fam_4pax", "Reference Family (2A+2C)", 4.0, 1.0, 1.0, 1.0, 1.6),
        ("fam_5pax", "PSA/DEPDev Family (2A+3C)", 5.0, (ame4 + 0.96) / ame4, 1.40, 1.15, 1.6),
        ("elderly_2", "Elderly Couple (2 Seniors 65+)", 2.0, (0.85 + 0.80) / ame4, 0.0, 0.50, 0.0),
    ]
    fte_map = {int(r["regn"]): float(r["empirical_fte_workers"]) for _, r in lw_df.iterrows()}

    v2_path = out_dir / "d3_vol2_granular_nonfood.csv"
    cc_reg_map: dict[int, float] = {}
    if v2_path.exists():
        v2d = pd.read_csv(v2_path)
        cc_col = "v2_childcare_users_2025_mo" if "v2_childcare_users_2025_mo" in v2d.columns else "v2_childcare_2025_mo"
        for rg_c, grp in v2d.groupby("regn"):
            cc_reg_map[int(rg_c)] = float(np.clip(grp[cc_col].mean(), 900.0, 6000.0))
    cc_nat = float(np.mean(list(cc_reg_map.values()))) if cc_reg_map else 1800.0

    rows = []
    # Build regional weighted 4-pax pillars
    reg_recs = {}
    for rg in REGN_18_ORDER:
        b = basket[basket["regn"] == rg]
        wp = b["pop_w_m"].to_numpy(dtype=float)
        reg_recs[rg] = {c: weighted_mean(b[c], wp) for c in [
            "p1_food_fort", "p2_housing_owner", "p2_housing_renter", "p3_utilities",
            "p4_health", "p5_transport", "p6_education", "p7_digital", "p8_cloth_hygiene", "p9_furn_social",
        ]}
        reg_recs[rg]["pop_w_m"] = float(wp.sum())

    # Add national weighted average
    nat_wp = np.array([reg_recs[r]["pop_w_m"] for r in REGN_18_ORDER])
    reg_recs[0] = {c: float(np.average([reg_recs[r][c] for r in REGN_18_ORDER], weights=nat_wp)) for c in reg_recs[13] if c != "pop_w_m"}
    reg_recs[0]["pop_w_m"] = float(nat_wp.sum())

    for rg in [0] + REGN_18_ORDER:
        rr = reg_recs[rg]
        for aid, albl, fs, f_mult, ed_mult, tr_mult, earn_def in archetypes:
            p1 = rr["p1_food_fort"] * f_mult
            p2 = rr["p2_housing_owner"] * ((fs / 4.0) ** 0.35)
            p2_rent = rr["p2_housing_renter"] * ((fs / 4.0) ** 0.35)
            p3 = rr["p3_utilities"] * ((fs / 4.0) ** 0.45)
            # Elderly couple has elevated routine preventive/maintenance health (+2.1x)
            h_mult = 2.10 if aid == "elderly_2" else ((fs / 4.0) ** 0.70)
            p4 = rr["p4_health"] * h_mult
            p5 = rr["p5_transport"] * tr_mult
            p6 = rr["p6_education"] * ed_mult
            p7 = rr["p7_digital"] * (0.75 if fs == 1 else (0.88 if fs == 2 else (1.0 if fs <= 4 else 1.05)))
            p8 = rr["p8_cloth_hygiene"] * (fs / 4.0)
            p9 = rr["p9_furn_social"] * ((fs / 4.0) ** 0.65)
            core = p1 + p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            net_mo = core * 1.05
            net_renter_mo = (core - p2 + p2_rent) * 1.05
            # MIT Glasmeier-Nadeau working-parent childcare add-on (solo parents & dual-earner families w/ young children)
            cc_base = cc_nat if rg == 0 else cc_reg_map.get(rg, cc_nat)
            cc_addon = cc_base if aid in ("solo_1c", "fam_4pax", "fam_5pax") else (cc_base * 1.5 if aid == "solo_2c" else 0.0)
            use_fte = fte_map.get(rg, 1.6) if earn_def == 1.6 else earn_def
            gross_lw = solve_gross_from_net_2025(net_mo / use_fte)["gross_mo"] if use_fte > 0 else np.nan
            rows.append({
                "regn": rg,
                "region_short": "Philippines" if rg == 0 else REGN_SHORT_MAP[rg],
                "archetype_id": aid,
                "archetype_label": albl,
                "hh_size": int(fs),
                "earners_fte": round(use_fte, 2),
                "p1_food": round(p1, 2),
                "p2_housing": round(p2, 2),
                "p3_utilities": round(p3, 2),
                "p4_health": round(p4, 2),
                "p5_transport": round(p5, 2),
                "p6_education": round(p6, 2),
                "p7_digital": round(p7, 2),
                "p8_cloth_hygiene": round(p8, 2),
                "p9_furn_social": round(p9, 2),
                "p10_emergency_5pct": round(core * 0.05, 2),
                "net_dlf_owner_mo": round(net_mo, 2),
                "net_dlf_renter_mo": round(net_renter_mo, 2),
                "childcare_mo_mit": round(cc_addon, 2),
                "net_dlf_with_childcare_mo": round(net_mo + cc_addon * 1.05, 2),
                "gross_lw_per_earner_mo": round(gross_lw, 2) if np.isfinite(gross_lw) else np.nan,
            })
    atomic_to_csv(pd.DataFrame(rows), out_dir / "d6_household_archetypes_18reg.csv", index=False)


def _run_pwd_extra_cost(hdf: pd.DataFrame, basket: pd.DataFrame, out_dir: Path) -> None:
    """Zaidi & Burchardt (2005) / Mitra et al. (2017) Standard-of-Living PWD extra-cost estimation."""
    df = hdf.copy()
    # Non-health expenditure & welfare strictly excluding HEALTH to avoid endogeneity/double-counting
    nh_totex = np.maximum(df["totex"] - df["health"], 1.0)
    df["ln_pcinc"] = np.log(np.maximum(df["toinc"] / df["fsize"], 100.0))
    df["ln_pcexp_nh"] = np.log(nh_totex / df["fsize"])
    df["ln_fsize"] = np.log(df["fsize"])
    df["share_lt6"] = df["n_lt6"] / df["fsize"]
    df["share_6_17"] = (df["n_6_14"] + df["n_15_17"]) / df["fsize"]
    df["share_65p"] = df["n_65p"] / df["fsize"]
    df["head_age_s"] = df["head_age"].fillna(45.0) / 10.0
    df["head_fem"] = df["head_female"].fillna(0.0)
    df["head_sch"] = df["head_yrs_sch"].fillna(9.0)
    df["is_urb"] = (df["urb"] == 1).astype(float)
    df["pwd_wg3"] = (df["n_pwd_wg3"] >= 1).astype(float)
    df["pwd_wg3_only"] = ((df["n_pwd_wg3"] >= 1) & (df["n_pwd_wg4"] == 0)).astype(float)
    df["pwd_wg4"] = (df["n_pwd_wg4"] >= 1).astype(float)
    df["pwd_child"] = (df["n_pwd_child"] >= 1).astype(float)
    df["pwd_elder"] = (df["n_pwd_elder"] >= 1).astype(float)
    df["pwd_multi2"] = (df["n_pwd_multi2"] >= 1).astype(float)
    df["pwd_workage"] = (df["n_pwd_workage"] >= 1).astype(float)

    # 3 strictly non-health Standard-of-Living proxies + Pure Asset/Housing SoL (no exp-share attenuation) + Total-exp SoL (retains health)
    food_sh_nh = np.clip(df["food"] / nh_totex, 0.01, 0.99)
    tot_all = np.maximum(df["totex"].to_numpy(dtype=float), 1.0)
    disc_nh = df["furnishing"] + df["recreation"] + df["communication"] + df["cloth"] + df["durable"]
    disc_sh_nh = np.clip(disc_nh / nh_totex, 0.0, 0.95)
    df["sol_engel_inv"] = 1.0 - food_sh_nh
    df["sol_disc_share"] = disc_sh_nh
    df["sol_engel_incl_health"] = 1.0 - np.clip(df["food"] / tot_all, 0.01, 0.99)

    def _zscore(s: pd.Series, w: np.ndarray) -> np.ndarray:
        v = s.to_numpy(dtype=float)
        mu = weighted_mean(v, w)
        sd = float(np.sqrt(max(weighted_mean((v - mu) ** 2, w), 1e-8)))
        return (v - mu) / sd

    w_hh = df["rfact"].to_numpy(dtype=float)
    df["sol_composite"] = (
        _zscore(df["sol_engel_inv"], w_hh)
        + _zscore(pd.Series(np.log1p(np.maximum(disc_nh / df["fsize"], 0.0))), w_hh)
        + _zscore(pd.Series(np.log1p(np.maximum(df["rentval"] / df["fsize"], 0.0))), w_hh)
    ) / 3.0
    # Pure Asset/Housing-Quality SoL (avoids expenditure-share mechanical attenuation!)
    df["sol_asset_housing"] = (
        _zscore(pd.Series(np.log1p(np.maximum(df["rentval"] / df["fsize"], 0.0))), w_hh)
        + _zscore((df["durable"] > 0).astype(float), w_hh)
        + _zscore((df["communication"] > 0).astype(float), w_hh)
        + _zscore((df["furnishing"] > 0).astype(float), w_hh)
    ) / 4.0

    # Design matrix with 17 region dummies (NCR omitted)
    reg_dummies = []
    for rg in REGN_18_ORDER[1:]:
        reg_dummies.append((df["regn_18"] == rg).astype(float).to_numpy())
    X_base = np.column_stack([
        np.ones(len(df)),
        df["ln_pcinc"].to_numpy(),
        df["ln_fsize"].to_numpy(),
        df["share_lt6"].to_numpy(),
        df["share_6_17"].to_numpy(),
        df["share_65p"].to_numpy(),
        df["head_age_s"].to_numpy(),
        df["head_fem"].to_numpy(),
        df["head_sch"].to_numpy(),
        df["is_urb"].to_numpy(),
        *reg_dummies,
    ])
    cl = df["psu_id"].to_numpy()

    def _fit_sol(sol_col: str, pwd_col: str, spec_label: str) -> dict:
        X = np.column_stack([X_base[:, :2], df[pwd_col].to_numpy(), X_base[:, 2:]])
        y = df[sol_col].to_numpy(dtype=float)
        beta, V = wls_clustered_se(X, y, w_hh, cl)
        by, bd = float(beta[1]), float(beta[2])
        vy, vd, cyd = float(V[1, 1]), float(V[2, 2]), float(V[1, 2])
        # Extra cost pct = (exp(-bd / by) - 1) * 100
        ratio = -bd / max(by, 1e-8)
        extra_pct = (np.exp(np.clip(ratio, -0.5, 1.5)) - 1.0) * 100.0
        # Delta method SE for ratio = -bd/by
        grad_bd = -1.0 / by
        grad_by = bd / (by ** 2)
        var_ratio = (grad_bd ** 2) * vd + (grad_by ** 2) * vy + 2.0 * grad_bd * grad_by * cyd
        se_ratio = float(np.sqrt(max(var_ratio, 0.0)))
        se_pct = float(np.exp(np.clip(ratio, -0.5, 1.5)) * se_ratio * 100.0)
        t_bd = bd / np.sqrt(max(vd, 1e-12))
        return {
            "spec_label": spec_label,
            "sol_proxy": sol_col,
            "pwd_definition": pwd_col,
            "n_hh_total": len(df),
            "n_hh_pwd": int(df[pwd_col].sum()),
            "pct_hh_pwd": round(weighted_mean(df[pwd_col], w_hh) * 100.0, 2),
            "pct_pop_pwd": round(weighted_mean(df[pwd_col], df["mem_w"].to_numpy()) * 100.0, 2),
            "beta_ln_pcinc": round(by, 5),
            "beta_pwd": round(bd, 5),
            "t_stat_pwd": round(t_bd, 2),
            "extra_cost_pct": round(extra_pct, 2),
            "se_extra_cost_pct": round(se_pct, 2),
            "ci95_low_pct": round(extra_pct - 1.96 * se_pct, 2),
            "ci95_high_pct": round(extra_pct + 1.96 * se_pct, 2),
        }

    # Dual-Track PWD: Track 1 (Observed SoL lower bound across proxies/severity/age) + Track 2 (Normative GSR adequacy)
    rows = [
        _fit_sol("sol_composite", "pwd_wg3", "Headline: Composite Non-Health SoL (WG-SS >=3)"),
        _fit_sol("sol_engel_inv", "pwd_wg3", "Robustness: Engel Non-Health Food Share Inv. (WG-SS >=3)"),
        _fit_sol("sol_disc_share", "pwd_wg3", "Robustness: Discretionary Non-Health Share (WG-SS >=3)"),
        _fit_sol("sol_composite", "pwd_multi2", "Sensitivity: Multi-Domain Some Difficulty (2+ domains >=2)"),
        _fit_sol("sol_composite", "pwd_workage", "Sensitivity: Working-Age PWD Only (18-64, WG-SS >=3)"),
        _fit_sol("sol_asset_housing", "pwd_wg3", "Track 1b: Pure Asset/Housing SoL (WG-SS >=3)"),
        _fit_sol("sol_engel_incl_health", "pwd_wg3", "Track 1c: Total-Exp Engel SoL Retaining Health OOP (WG-SS >=3)"),
        _fit_sol("sol_asset_housing", "pwd_wg3_only", "Severity: Moderate Only (WG-SS = 3)"),
        _fit_sol("sol_asset_housing", "pwd_wg4", "Severity: Severe / Cannot Do At All (WG-SS = 4)"),
        _fit_sol("sol_asset_housing", "pwd_child", "Age: Child PWD (5-17, WG-SS >=3)"),
        _fit_sol("sol_asset_housing", "pwd_elder", "Age: Elderly PWD (65+, WG-SS >=3)"),
    ]
    # Track 2: Normative Goods & Services Required (GSR) Adequacy Benchmark (Carraro et al. 2023 / Mont 2023 / UNICEF-DSWD 2022)
    for gsr_lbl, gsr_def, gsr_pct in [
        ("Track 2 GSR: Moderate Adult PWD Adequacy (+25%)", "gsr_mod_25", 25.0),
        ("Track 2 GSR: Severe Adult PWD Adequacy (+45%)", "gsr_sev_45", 45.0),
        ("Track 2 GSR: Child w/ Disability Adequacy (+55%, UNICEF/DSWD)", "gsr_child_55", 55.0),
    ]:
        rows.append({
            "spec_label": gsr_lbl, "sol_proxy": "normative_gsr_benchmark", "pwd_definition": gsr_def,
            "n_hh_total": len(df), "n_hh_pwd": int(df["pwd_wg3"].sum()),
            "pct_hh_pwd": round(weighted_mean(df["pwd_wg3"], w_hh) * 100.0, 2),
            "pct_pop_pwd": round(weighted_mean(df["pwd_wg3"], df["mem_w"].to_numpy()) * 100.0, 2),
            "beta_ln_pcinc": np.nan, "beta_pwd": np.nan, "t_stat_pwd": np.nan,
            "extra_cost_pct": gsr_pct, "se_extra_cost_pct": 0.0, "ci95_low_pct": gsr_pct, "ci95_high_pct": gsr_pct,
        })
    # Also domain prevalence + unadjusted OOP health & P0_DLF gap
    for dom_col, dom_lbl in [
        ("n_pwd_see", "Seeing"), ("n_pwd_hear", "Hearing"), ("n_pwd_walk", "Mobility/Walking"),
        ("n_pwd_rem", "Remembering/Cognition"), ("n_pwd_self", "Self-Care"), ("n_pwd_comm", "Communicating"),
    ]:
        flag = (df[dom_col] >= 1).astype(float)
        rows.append({
            "spec_label": f"Domain Prevalence: {dom_lbl}",
            "sol_proxy": "prevalence_only", "pwd_definition": dom_col,
            "n_hh_total": len(df), "n_hh_pwd": int(flag.sum()),
            "pct_hh_pwd": round(weighted_mean(flag, w_hh) * 100.0, 2),
            "pct_pop_pwd": round(weighted_mean(flag, df["mem_w"].to_numpy()) * 100.0, 2),
            "beta_ln_pcinc": np.nan, "beta_pwd": np.nan, "t_stat_pwd": np.nan,
            "extra_cost_pct": np.nan, "se_extra_cost_pct": np.nan, "ci95_low_pct": np.nan, "ci95_high_pct": np.nan,
        })

    # Compute direct PWD-adjusted DLF shortfall vs naive unadjusted
    b_map = {(int(r["regn"]), int(r["urb"])): float(r["dlf_4_owner_mo"]) for _, r in basket.iterrows()}
    rg_a, u_a, fs_a = df["regn_18"].to_numpy(int), df["urb"].to_numpy(int), df["fsize"].to_numpy(float)
    dlf_yr = np.array([b_map.get((int(rg_a[i]), int(u_a[i])), b_map[(int(rg_a[i]), 1)]) * 12.0 * ((fs_a[i] / 4.0) ** 0.73) for i in range(len(df))], dtype=float)
    headline_extra = max(0.0, float(rows[0]["extra_cost_pct"])) / 100.0
    dlf_pwd_yr = np.where(df["pwd_wg3"] == 1, dlf_yr * (1.0 + headline_extra), dlf_yr)

    m_pwd = df["pwd_wg3"].to_numpy() == 1
    wm = df["mem_w"].to_numpy(dtype=float)
    p0_pwd_naive = weighted_mean((df["toinc"].to_numpy()[m_pwd] < dlf_yr[m_pwd]).astype(float), wm[m_pwd]) * 100.0
    p0_pwd_adj = weighted_mean((df["toinc"].to_numpy()[m_pwd] < dlf_pwd_yr[m_pwd]).astype(float), wm[m_pwd]) * 100.0
    p0_nonpwd = weighted_mean((df["toinc"].to_numpy()[~m_pwd] < dlf_yr[~m_pwd]).astype(float), wm[~m_pwd]) * 100.0
    oop_pwd = weighted_mean(df["health"].to_numpy()[m_pwd], w_hh[m_pwd])
    oop_nonpwd = weighted_mean(df["health"].to_numpy()[~m_pwd], w_hh[~m_pwd])

    rows.append({
        "spec_label": "Impact Summary: PWD OOP Health & DLF Shortfall",
        "sol_proxy": f"oop_pwd={oop_pwd:.0f}_vs_{oop_nonpwd:.0f}",
        "pwd_definition": f"p0_nonpwd={p0_nonpwd:.2f}|naive={p0_pwd_naive:.2f}|adj={p0_pwd_adj:.2f}",
        "n_hh_total": len(df), "n_hh_pwd": int(m_pwd.sum()),
        "pct_hh_pwd": round(weighted_mean(df["pwd_wg3"], w_hh) * 100.0, 2),
        "pct_pop_pwd": round(weighted_mean(df["pwd_wg3"], wm) * 100.0, 2),
        "beta_ln_pcinc": round(oop_pwd, 0), "beta_pwd": round(oop_nonpwd, 0),
        "t_stat_pwd": round(p0_pwd_naive, 2), "extra_cost_pct": round(p0_pwd_adj, 2),
        "se_extra_cost_pct": round(p0_pwd_adj - p0_pwd_naive, 2),
        "ci95_low_pct": round(p0_nonpwd, 2), "ci95_high_pct": round(headline_extra * 100.0, 2),
    })

    out = pd.DataFrame(rows)
    atomic_to_csv(out, out_dir / "d6_disability_extra_cost.csv", index=False)
    for r in rows[:5]:
        print(f"  [06] PWD {r['spec_label']}: extra={r['extra_cost_pct']:+.2f}% (SE={r['se_extra_cost_pct']:.2f}, t={r['t_stat_pwd']:.2f})")
    print(f"  [06] PWD HHs ({rows[0]['pct_hh_pwd']:.2f}%): OOP=PHP {oop_pwd:,.0f} vs {oop_nonpwd:,.0f}/yr | P0_DLF non-PWD={p0_nonpwd:.2f}% | PWD naive={p0_pwd_naive:.2f}% | PWD adj={p0_pwd_adj:.2f}%")


def main() -> None:
    args = parse_cli("Stage 6: 18-Region Living Wage, Wage Audit, LIMTIP Overwork, Archetypes & WG-SS PWD Extra Cost.")
    depdev_dir, out_dir = resolve_dirs(args.depdev_dir, args.out_dir)
    con = duckdb.connect()
    basket = pd.read_csv(out_dir / "d3_regional_dignified_basket.csv")
    hdf, mdf = _load_fies_lfs_2025_hh_and_members(con, depdev_dir)
    print(f"[06] Loaded Merged FIES-LFS 2025: {len(hdf):,} HHs / {len(mdf):,} individuals")
    lw_df = _run_regional_living_wage(hdf, basket, out_dir)
    _run_wage_sector_occ_audit(mdf, lw_df, out_dir)
    _run_time_overwork_dignity(hdf, basket, out_dir)
    _run_archetypes(basket, lw_df, out_dir)
    _run_pwd_extra_cost(hdf, basket, out_dir)


if __name__ == "__main__":
    main()
