# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "pandas>=2.2",
#   "numpy>=1.26",
#   "scipy>=1.13",
#   "scikit-learn>=1.5",
#   "duckdb>=1.1",
# ]
# ///
"""Stage 6b (v2.0): LPW (2022 JPE) Intrahousehold Resource Shares & Calvi (2020), DML/DR-Learner PWD & ECCD, and RIF-OLS Wage Gap Decomposition."""
from __future__ import annotations

import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dls_io import (
    attach_basket_col,
    atomic_to_csv,
    find_fies_lfs,
    harmonize_regn_18,
    load_fies_lfs_2023_hh_and_members,
    parse_cli,
    resolve_dirs,
    sql_path,
    weighted_mean,
    weighted_quantile,
    wls_clustered_se,
)



def _attach_dlf(df: pd.DataFrame, basket: pd.DataFrame, mult: float = 1.0) -> np.ndarray:
    return attach_basket_col(df, basket, "dlf_4_owner_mo", annualize=True, cpi_mult=mult)


# =============================================================================
# 1. Lechene, Pendakur & Wolf (2022 JPE) Intrahousehold Shares & Calvi (2020 JPE)
# =============================================================================
def _run_lpw_intrahousehold(con: duckdb.DuckDBPyConnection, depdev_dir: Path, basket: pd.DataFrame, out_dir: Path) -> None:
    f_rec = depdev_dir / "FIES PUF 2023 Volume2 FIES Record.CSV"
    if not f_rec.exists():
        print("[06b] Skipping LPW intrahousehold: FIES 2023 Vol. 2 not found")
        return
    h23, _ = load_fies_lfs_2023_hh_and_members(con, depdev_dir)
    sp_rec = sql_path(f_rec)
    cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_csv_auto('{sp_rec}', all_varchar=true, sample_size=50)").fetchall()]
    c_men = [c for c in cols if c.startswith(("TOTAL_3121", "TOTAL_3211"))]
    c_wom = [c for c in cols if c.startswith(("TOTAL_3122", "TOTAL_3212"))]
    # Include TOTAL_3124 (infants' clothing) so children <15 covers ages 0-14 cleanly (69.1% non-zero!)
    c_chd = [c for c in cols if c.startswith(("TOTAL_3123", "TOTAL_3213", "TOTAL_3124"))]

    def _s(cl: list[str], al: str) -> str:
        return "(" + " + ".join(f'COALESCE(TRY_CAST(TRIM(r."{c}") AS DOUBLE), 0.0)' for c in cl) + f") AS {al}"

    q_cl = f"""
    SELECT
      TRIM(CAST(r.W_REGN AS VARCHAR)) AS w_regn_key,
      TRIM(CAST(r.W_PROV AS VARCHAR)) AS w_prov_key,
      TRIM(CAST(r.SEQ_NO AS VARCHAR)) AS seq_no,
      {_s(c_men, 'cl_men')},
      {_s(c_wom, 'cl_wom')},
      {_s(c_chd, 'cl_chd')}
    FROM read_csv_auto('{sp_rec}', all_varchar=true) r
    """
    cdf = con.execute(q_cl).df()
    m = h23.merge(cdf, on=["w_regn_key", "w_prov_key", "seq_no"], how="inner")
    match_rate = len(m) / max(len(h23), 1) * 100.0
    print(f"[06b] LPW Vol. 2 <-> FIES-LFS 2023 join: {len(m):,}/{len(h23):,} ({match_rate:.2f}% match)")
    assert match_rate >= 90.0, f"Vol. 2 join rate too low: {match_rate:.2f}%"

    # Restrict to households with Men + Women + Children for 3-group LPW (2022) system
    cpi = pd.read_csv(out_dir / "d1_cpi_coicop_regions.csv")
    r23 = float(cpi[(cpi["regn"] == 0) & (cpi["coicop_key"] == "ALL_ITEMS")]["ratio_23_25"].iloc[0])
    m["dlf_yr"] = _attach_dlf(m, basket, mult=1.0 / r23)
    sub = m[(m["n_men_15p"] >= 1) & (m["n_women_15p"] >= 1) & (m["n_children_lt15"] >= 1) & (m["totex"] > 1000)].copy()
    sub["w_m"] = sub["cl_men"] / sub["totex"]
    sub["w_w"] = sub["cl_wom"] / sub["totex"]
    sub["w_c"] = sub["cl_chd"] / sub["totex"]
    sub["ln_x"] = np.log(sub["totex"])
    sub["ln_y"] = np.log(np.maximum(sub["toinc"], 500.0))
    sub["has_ow50"] = (sub["n_women_50p"] >= 1).astype(float)

    def _estimate_lpw(df_g: pd.DataFrame, label: str, n_boot: int = 120) -> list[dict]:
        X_ctrl = np.column_stack([
            np.ones(len(df_g)),
            np.log(df_g["n_men_15p"].to_numpy(float)),
            np.log(df_g["n_women_15p"].to_numpy(float)),
            np.log(df_g["n_children_lt15"].to_numpy(float)),
            df_g["head_yrs_sch"].fillna(9.0).to_numpy(float),
            (df_g["urb"] == 1).astype(float).to_numpy(),
            df_g["has_ow50"].to_numpy(float),
        ])
        wt = df_g["rfact"].to_numpy(dtype=float)
        # 2SLS: instrument ln(totex) with ln(toinc)
        Z = np.column_stack([X_ctrl, df_g["ln_y"].to_numpy(float)])
        sw = np.sqrt(wt)
        b_fs = np.linalg.lstsq(Z * sw[:, None], df_g["ln_x"].to_numpy(float) * sw, rcond=None)[0]
        ln_x_hat = Z @ b_fs
        X_ss = np.column_stack([X_ctrl, ln_x_hat])

        def _shares(idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            Xs = X_ss[idx] * sw[idx, None]
            # At weighted median ln_x_hat, predict household-level assignable shares (level-normalized SAT/LPW)
            # AND record raw 2SLS slopes for SAP/SAT diagnostic transparency (children's clothing is slightly
            # necessity-sloped in PH, violating strict raw-slope-ratio positivity when tweens wear adult sizes).
            x_bar = np.average(X_ss[idx], axis=0, weights=wt[idx])
            pred_levels = []
            raw_slopes = []
            for col in ("w_m", "w_w", "w_c"):
                yv = df_g[col].to_numpy(float)[idx] * sw[idx]
                bh = np.linalg.lstsq(Xs, yv, rcond=None)[0]
                pred_levels.append(max(float(x_bar @ bh), 1e-6))
                raw_slopes.append(float(bh[-1]))
            s_arr = np.array(pred_levels)
            return s_arr / np.sum(s_arr), np.array(raw_slopes)

        sh, slopes_raw = _shares(np.arange(len(df_g)))
        rng = np.random.default_rng(2026)
        bmat = np.empty((n_boot, 3))
        for b in range(n_boot):
            bi = rng.integers(0, len(df_g), size=len(df_g))
            bmat[b], _ = _shares(bi)
        ses = np.std(bmat, axis=0)

        # Compare equal-sharing HH P0_DLF vs unequal LPW individual P0_DLF
        hh_poor_eq = (df_g["toinc"].to_numpy(float) < df_g["dlf_yr"].to_numpy(float)).astype(float)
        p0_eq = weighted_mean(hh_poor_eq, wt) * 100.0
        # LPW individual budget = (eta_g / n_g) * toinc vs per-capita DLF = dlf_yr / fsize
        # Compare against normalized equal share (n_g / fsize)
        n_m = df_g["n_men_15p"].to_numpy(float)
        n_w = df_g["n_women_15p"].to_numpy(float)
        n_c = df_g["n_children_lt15"].to_numpy(float)
        fs = df_g["fsize"].to_numpy(float)
        eq_m = weighted_mean(n_m / fs, wt)
        eq_w = weighted_mean(n_w / fs, wt)
        eq_c = weighted_mean(n_c / fs, wt)

        out_r = []
        for gi, (gnm, n_vec, eq_sh) in enumerate([
            ("Men (15+)", n_m, eq_m),
            ("Women (15+)", n_w, eq_w),
            ("Children (<15)", n_c, eq_c),
        ]):
            # Individual resource ratio relative to equal sharing
            indiv_inc_mult = (sh[gi] / np.maximum(n_vec / fs, 0.05))
            indiv_poor = (df_g["toinc"].to_numpy(float) * np.clip(indiv_inc_mult, 0.25, 3.0) < df_g["dlf_yr"].to_numpy(float)).astype(float)
            p0_ind = weighted_mean(indiv_poor, wt * n_vec) * 100.0
            out_r.append({
                "panel": label,
                "group": gnm,
                "n_hh": len(df_g),
                "lpw_resource_share": round(float(sh[gi]), 4),
                "se_share_boot": round(float(ses[gi]), 4),
                "lpw_2sls_slope_lnx": round(float(slopes_raw[gi]), 6),
                "equal_pop_share": round(float(eq_sh), 4),
                "share_gap_vs_equal_pp": round(float((sh[gi] - eq_sh) * 100.0), 2),
                "p0_dlf_equal_share_pct": round(p0_eq, 2),
                "p0_dlf_lpw_indiv_pct": round(p0_ind, 2),
                "hidden_intrahh_gap_pp": round(p0_ind - p0_eq, 2),
            })
        return out_r

    rows = _estimate_lpw(sub, "All Nuclear/Multi-Adult w/ Kids")
    rows += _estimate_lpw(sub[sub["has_ow50"] == 1], "Calvi (2020) HHs w/ Older Women (50+)")
    rows += _estimate_lpw(sub[sub["has_ow50"] == 0], "HHs w/o Older Women (50+)")
    rows += _estimate_lpw(sub[sub["urb"] == 1], "Urban HHs w/ Kids")
    rows += _estimate_lpw(sub[sub["urb"] == 2], "Rural HHs w/ Kids")
    out = pd.DataFrame(rows)
    atomic_to_csv(out, out_dir / "d6b_intrahousehold_resource_shares.csv", index=False)
    print(f"[06b] LPW (2022) shares (All): M={out.iloc[0]['lpw_resource_share']:.3f}, W={out.iloc[1]['lpw_resource_share']:.3f}, C={out.iloc[2]['lpw_resource_share']:.3f} (sum={out.iloc[:3]['lpw_resource_share'].sum():.3f})")


# =============================================================================
# 2. DML (Chernozhukov 2018) & DR-Learner (Kennedy 2023) for PWD & ECCD
# =============================================================================
def _load_fl25_ml(con: duckdb.DuckDBPyConnection, depdev_dir: Path, basket: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    f_hh, f_mem = find_fies_lfs(depdev_dir, 2025)
    sp_hh, sp_mem = sql_path(f_hh), sql_path(f_mem)
    q_hh = f"""
    WITH mr AS (
      SELECT
        TRIM(CAST(SEQNO AS VARCHAR)) AS seq_no,
        TRY_CAST(TRIM(CAST(C03_REL AS VARCHAR)) AS INT) AS rel,
        TRY_CAST(TRIM(CAST(C04_SEX AS VARCHAR)) AS INT) AS sex,
        TRY_CAST(TRIM(CAST(C05_AGE AS VARCHAR)) AS INT) AS age,
        COALESCE(TRY_CAST(TRIM(CAST(CYRS_SCHOOLING AS VARCHAR)) AS DOUBLE), 0.0) AS yrs_sch,
        TRY_CAST(TRIM(CAST(CNEWEMPSTAT AS VARCHAR)) AS INT) AS emp,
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
        MAX(CASE WHEN rel=1 THEN age END) AS head_age,
        MAX(CASE WHEN rel=1 THEN CASE WHEN sex=2 THEN 1 ELSE 0 END END) AS head_female,
        MAX(CASE WHEN rel=1 THEN yrs_sch END) AS head_yrs_sch,
        SUM(CASE WHEN age < 6 THEN 1 ELSE 0 END) AS n_lt6,
        SUM(CASE WHEN age BETWEEN 6 AND 17 THEN 1 ELSE 0 END) AS n_6_17,
        SUM(CASE WHEN age BETWEEN 18 AND 64 THEN 1 ELSE 0 END) AS n_18_64,
        SUM(CASE WHEN age >= 65 THEN 1 ELSE 0 END) AS n_65p,
        SUM(CASE WHEN emp=1 THEN 1 ELSE 0 END) AS n_emp,
        SUM(CASE WHEN age >= 5 AND (wg_see>=3 OR wg_hear>=3 OR wg_walk>=3 OR wg_rem>=3 OR wg_self>=3 OR wg_comm>=3) THEN 1 ELSE 0 END) AS n_pwd_wg3,
        SUM(CASE WHEN age >= 5 AND (wg_see=4 OR wg_hear=4 OR wg_walk=4 OR wg_rem=4 OR wg_self=4 OR wg_comm=4) THEN 1 ELSE 0 END) AS n_pwd_wg4,
        SUM(CASE WHEN age BETWEEN 5 AND 17 AND (wg_see>=3 OR wg_hear>=3 OR wg_walk>=3 OR wg_rem>=3 OR wg_self>=3 OR wg_comm>=3) THEN 1 ELSE 0 END) AS n_pwd_child,
        SUM(CASE WHEN age >= 65 AND (wg_see>=3 OR wg_hear>=3 OR wg_walk>=3 OR wg_rem>=3 OR wg_self>=3 OR wg_comm>=3) THEN 1 ELSE 0 END) AS n_pwd_elder
      FROM mr GROUP BY 1
    )
    SELECT
      TRIM(CAST(h.SEQNO AS VARCHAR)) AS seq_no,
      TRY_CAST(TRIM(CAST(h.W_REGN_R9SULU AS VARCHAR)) AS INT) AS regn_raw,
      TRY_CAST(TRIM(CAST(h.W_PROV AS VARCHAR)) AS INT) AS wprov,
      TRIM(CAST(h.RPROV AS VARCHAR)) AS rprov,
      TRIM(CAST(h.RPSU AS VARCHAR)) AS rpsu,
      TRY_CAST(TRIM(CAST(h.URBAN AS VARCHAR)) AS INT) AS urb,
      TRY_CAST(TRIM(CAST(h.FSIZE AS VARCHAR)) AS DOUBLE) AS fsize,
      TRY_CAST(TRIM(CAST(h.RFACT AS VARCHAR)) AS DOUBLE) AS rfact,
      TRY_CAST(TRIM(CAST(h.MEM_RFACT AS VARCHAR)) AS DOUBLE) AS mem_w,
      TRY_CAST(TRIM(CAST(h.TOINC AS VARCHAR)) AS DOUBLE) AS toinc,
      TRY_CAST(TRIM(CAST(h.TOTEX AS VARCHAR)) AS DOUBLE) AS totex,
      COALESCE(TRY_CAST(TRIM(CAST(h.FOOD AS VARCHAR)) AS DOUBLE), 0.0) AS food,
      COALESCE(TRY_CAST(TRIM(CAST(h.HEALTH AS VARCHAR)) AS DOUBLE), 0.0) AS health,
      COALESCE(TRY_CAST(TRIM(CAST(h.RENTVAL AS VARCHAR)) AS DOUBLE), 0.0) AS rentval,
      COALESCE(TRY_CAST(TRIM(CAST(h.DURABLE AS VARCHAR)) AS DOUBLE), 0.0) AS durable,
      COALESCE(TRY_CAST(TRIM(CAST(h.COMMUNICATION AS VARCHAR)) AS DOUBLE), 0.0) AS communication,
      COALESCE(TRY_CAST(TRIM(CAST(h.FURNISHING AS VARCHAR)) AS DOUBLE), 0.0) AS furnishing,
      COALESCE(TRY_CAST(TRIM(CAST(h.WAGES AS VARCHAR)) AS DOUBLE), 0.0) AS wages,
      m.* EXCLUDE (seq_no)
    FROM read_csv_auto('{sp_hh}', all_varchar=true) h
    INNER JOIN mh m ON TRIM(CAST(h.SEQNO AS VARCHAR)) = m.seq_no
    WHERE TRY_CAST(TRIM(CAST(h.RFACT AS VARCHAR)) AS DOUBLE) > 0
      AND TRY_CAST(TRIM(CAST(h.FSIZE AS VARCHAR)) AS DOUBLE) > 0
      AND TRY_CAST(TRIM(CAST(h.TOINC AS VARCHAR)) AS DOUBLE) >= 0
      AND TRY_CAST(TRIM(CAST(h.TOTEX AS VARCHAR)) AS DOUBLE) > 0
    """
    hdf = con.execute(q_hh).df()
    hdf["regn_18"] = harmonize_regn_18(hdf["regn_raw"].fillna(-1).to_numpy(), hdf["wprov"].fillna(-1).to_numpy())
    hdf["psu_id"] = hdf["regn_18"].astype(str) + "_" + hdf["rprov"].astype(str) + "_" + hdf["rpsu"].astype(str)
    hdf["dlf_yr"] = _attach_dlf(hdf, basket)

    q_w = f"""
    SELECT
      TRIM(CAST(m.SEQNO AS VARCHAR)) AS seq_no,
      TRY_CAST(TRIM(CAST(h.W_REGN_R9SULU AS VARCHAR)) AS INT) AS regn_raw,
      TRY_CAST(TRIM(CAST(h.W_PROV AS VARCHAR)) AS INT) AS wprov,
      TRIM(CAST(h.RPROV AS VARCHAR)) AS rprov,
      TRIM(CAST(h.RPSU AS VARCHAR)) AS rpsu,
      TRY_CAST(TRIM(CAST(h.URBAN AS VARCHAR)) AS INT) AS urb,
      TRY_CAST(TRIM(CAST(m.C04_SEX AS VARCHAR)) AS INT) AS sex,
      TRY_CAST(TRIM(CAST(m.C05_AGE AS VARCHAR)) AS INT) AS age,
      COALESCE(TRY_CAST(TRIM(CAST(m.CYRS_SCHOOLING AS VARCHAR)) AS DOUBLE), 9.0) AS yrs_sch,
      TRY_CAST(TRIM(CAST(m.C23_PCLASS AS VARCHAR)) AS INT) AS pcls,
      TRY_CAST(TRIM(CAST(m.C17_NATEM AS VARCHAR)) AS INT) AS nat,
      CAST(FLOOR(TRY_CAST(TRIM(CAST(m.CC14_MAJOR_OCC AS VARCHAR)) AS INT) / 10) AS INT) AS occ_major,
      TRY_CAST(TRIM(CAST(m.CC16_MAJOR_IND AS VARCHAR)) AS INT) AS ind_major,
      TRY_CAST(TRIM(CAST(m.C25_PBASIC AS VARCHAR)) AS DOUBLE) AS daily_pay,
      COALESCE(TRY_CAST(TRIM(CAST(m.CPWGTPRV AS VARCHAR)) AS DOUBLE), TRY_CAST(TRIM(CAST(h.RFACT AS VARCHAR)) AS DOUBLE)) AS pw
    FROM read_csv_auto('{sp_mem}', all_varchar=true) m
    INNER JOIN read_csv_auto('{sp_hh}', all_varchar=true) h ON TRIM(CAST(m.SEQNO AS VARCHAR)) = TRIM(CAST(h.SEQNO AS VARCHAR))
    WHERE TRY_CAST(TRIM(CAST(m.CNEWEMPSTAT AS VARCHAR)) AS INT) = 1
      AND TRY_CAST(TRIM(CAST(m.C25_PBASIC AS VARCHAR)) AS DOUBLE) > 0
      AND TRY_CAST(TRIM(CAST(m.C25_PBASIC AS VARCHAR)) AS DOUBLE) < 20000
    """
    wdf = con.execute(q_w).df()
    wdf["regn_18"] = harmonize_regn_18(wdf["regn_raw"].fillna(-1).to_numpy(), wdf["wprov"].fillna(-1).to_numpy())
    wdf["psu_id"] = wdf["regn_18"].astype(str) + "_" + wdf["rprov"].astype(str) + "_" + wdf["rpsu"].astype(str)
    return hdf, wdf


def _run_dml_and_dr_learner(hdf: pd.DataFrame, out_dir: Path) -> None:
    df = hdf.copy()
    w = df["rfact"].to_numpy(dtype=float)

    def _zs(arr: np.ndarray) -> np.ndarray:
        mu = weighted_mean(arr, w)
        sd = float(np.sqrt(max(weighted_mean((arr - mu) ** 2, w), 1e-8)))
        return (arr - mu) / sd

    # Use Pure Asset/Housing SoL (no expenditure-share mechanical attenuation!)
    sol = (
        _zs(np.log1p(np.maximum(df["rentval"].to_numpy() / df["fsize"].to_numpy(), 0.0)))
        + _zs((df["durable"].to_numpy() > 0).astype(float))
        + _zs((df["communication"].to_numpy() > 0).astype(float))
        + _zs((df["furnishing"].to_numpy() > 0).astype(float))
    ) / 4.0
    ln_y = np.log(np.maximum(df["toinc"].to_numpy() / df["fsize"].to_numpy(), 100.0))
    pwd = (df["n_pwd_wg3"] >= 1).to_numpy(dtype=int)

    X = np.column_stack([
        np.log(df["fsize"].to_numpy(float)),
        (df["n_lt6"] / df["fsize"]).to_numpy(float),
        (df["n_6_17"] / df["fsize"]).to_numpy(float),
        (df["n_65p"] / df["fsize"]).to_numpy(float),
        df["head_age"].fillna(45.0).to_numpy(float),
        df["head_female"].fillna(0.0).to_numpy(float),
        df["head_yrs_sch"].fillna(9.0).to_numpy(float),
        (df["urb"] == 1).astype(float).to_numpy(),
        df["regn_18"].to_numpy(float),
        np.clip(df["wages"].to_numpy(float) / np.maximum(df["toinc"].to_numpy(float), 1.0), 0.0, 1.0),
    ])
    groups = df["psu_id"].to_numpy()
    gkf = GroupKFold(n_splits=5)

    # 1. Partially Linear DML (Chernozhukov et al. 2018) with 5-fold PSU-grouped cross-fitting
    oof_sol = np.zeros(len(df))
    oof_lny = np.zeros(len(df))
    oof_pwd = np.zeros(len(df))
    mu0_oof = np.zeros(len(df))
    mu1_oof = np.zeros(len(df))
    # For DR-Learner, include ln_y inside X_dr so CATE compares equal-income PWD vs non-PWD!
    X_dr = np.column_stack([ln_y, X])

    for tr, va in gkf.split(X, sol, groups):
        m_s = HistGradientBoostingRegressor(max_iter=90, max_depth=5, random_state=42).fit(X[tr], sol[tr], sample_weight=w[tr])
        m_y = HistGradientBoostingRegressor(max_iter=90, max_depth=5, random_state=42).fit(X[tr], ln_y[tr], sample_weight=w[tr])
        m_p = HistGradientBoostingClassifier(max_iter=90, max_depth=5, random_state=42).fit(X[tr], pwd[tr], sample_weight=w[tr])
        oof_sol[va] = m_s.predict(X[va])
        oof_lny[va] = m_y.predict(X[va])
        oof_pwd[va] = np.clip(m_p.predict_proba(X[va])[:, 1], 0.02, 0.98)
        # Outcome models for DR-Learner
        tr0 = tr[pwd[tr] == 0]
        tr1 = tr[pwd[tr] == 1]
        r0 = HistGradientBoostingRegressor(max_iter=80, max_depth=4, random_state=42).fit(X_dr[tr0], sol[tr0], sample_weight=w[tr0])
        r1 = HistGradientBoostingRegressor(max_iter=80, max_depth=4, random_state=42).fit(X_dr[tr1], sol[tr1], sample_weight=w[tr1])
        mu0_oof[va] = r0.predict(X_dr[va])
        mu1_oof[va] = r1.predict(X_dr[va])

    s_res = sol - oof_sol
    y_res = ln_y - oof_lny
    d_res = pwd - oof_pwd
    X_dml = np.column_stack([y_res, d_res])
    b_dml, V_dml = wls_clustered_se(X_dml, s_res, w, groups)
    by, bd = float(b_dml[0]), float(b_dml[1])
    ratio = -bd / max(by, 1e-6)
    extra_dml = (np.exp(np.clip(ratio, -0.5, 1.5)) - 1.0) * 100.0
    var_r = ((-1.0 / by) ** 2) * V_dml[1, 1] + ((bd / (by ** 2)) ** 2) * V_dml[0, 0] + 2 * (-1.0 / by) * (bd / (by ** 2)) * V_dml[0, 1]
    se_dml = float(np.exp(np.clip(ratio, -0.5, 1.5)) * np.sqrt(max(var_r, 0.0)) * 100.0)

    # 2. Kennedy (2023) DR-Learner AIPW pseudo-outcome for heterogeneous PWD CATEs
    pi = oof_pwd
    mu_a = np.where(pwd == 1, mu1_oof, mu0_oof)
    phi = ((pwd - pi) / (pi * (1.0 - pi))) * (sol - mu_a) + (mu1_oof - mu0_oof)
    phi = np.clip(phi, -4.0, 4.0)

    edges_q = weighted_quantile(ln_y, np.linspace(0, 1, 6), w)
    edges_q[0], edges_q[-1] = -np.inf, np.inf
    q5 = np.clip(np.digitize(ln_y, edges_q), 1, 5)

    cate_rows = [{
        "method": "DML (Chernozhukov 2018)", "subgroup": "National (All HHs, Asset/Housing SoL)",
        "n_hh": len(df), "cate_sol_effect": round(bd, 4), "se_sol_effect": round(float(np.sqrt(V_dml[1, 1])), 4),
        "extra_cost_pct": round(extra_dml, 2), "se_extra_cost_pct": round(se_dml, 2),
        "ci95_low_pct": round(extra_dml - 1.96 * se_dml, 2), "ci95_high_pct": round(extra_dml + 1.96 * se_dml, 2),
    }]
    subgroups = [
        ("Q1 (Poorest 20%)", q5 == 1),
        ("Q2", q5 == 2),
        ("Q3", q5 == 3),
        ("Q4", q5 == 4),
        ("Q5 (Richest 20%)", q5 == 5),
        ("Urban", (df["urb"] == 1).to_numpy()),
        ("Rural", (df["urb"] == 2).to_numpy()),
    ]
    def _psu_clustered_mean_se(vals: np.ndarray, wt: np.ndarray, psu_ids: np.ndarray) -> tuple[float, float]:
        mu = weighted_mean(vals, wt)
        c_sums = pd.Series(wt * (vals - mu)).groupby(psu_ids).sum().to_numpy(dtype=float)
        g = len(c_sums)
        w_tot = max(float(np.sum(wt)), 1e-12)
        var_mu = (g / max(g - 1, 1)) * float(np.sum(c_sums ** 2)) / (w_tot ** 2)
        return mu, float(np.sqrt(max(var_mu, 0.0)))

    for slbl, mask in subgroups:
        ms = np.asarray(mask, dtype=bool)
        tau_s, se_tau = _psu_clustered_mean_se(phi[ms], w[ms], groups[ms])
        ec = (np.exp(np.clip(-tau_s / max(by, 0.05), -0.4, 1.5)) - 1.0) * 100.0
        se_ec = float(np.exp(np.clip(-tau_s / max(by, 0.05), -0.4, 1.5)) * (se_tau / max(by, 0.05)) * 100.0)
        cate_rows.append({
            "method": "DR-Learner (Kennedy 2023)", "subgroup": slbl, "n_hh": int(ms.sum()),
            "cate_sol_effect": round(tau_s, 4), "se_sol_effect": round(se_tau, 4),
            "extra_cost_pct": round(ec, 2), "se_extra_cost_pct": round(se_ec, 2),
            "ci95_low_pct": round(ec - 1.96 * se_ec, 2), "ci95_high_pct": round(ec + 1.96 * se_ec, 2),
        })

    # Treated-only severity tiers: 5-fold PSU-grouped Doubly-Robust ATT vs non-PWD controls (pwd == 0)
    for slbl, sev_mask in [
        ("Moderate PWD (WG-SS=3 only)", ((df["n_pwd_wg3"] >= 1) & (df["n_pwd_wg4"] == 0)).to_numpy()),
        ("Severe PWD (WG-SS=4)", (df["n_pwd_wg4"] >= 1).to_numpy()),
    ]:
        sev_b = np.asarray(sev_mask, dtype=bool)
        cmp_mask = sev_b | (pwd == 0)
        A_s = sev_b[cmp_mask].astype(int)
        X_s = X[cmp_mask]
        w_s = w[cmp_mask]
        g_s = groups[cmp_mask]
        res0_s = (sol - mu0_oof)[cmp_mask]
        e_s = np.zeros(len(A_s), dtype=float)
        for tr, va in GroupKFold(n_splits=5).split(X_s, A_s, g_s):
            m_es = HistGradientBoostingClassifier(max_iter=80, max_depth=4, random_state=42).fit(X_s[tr], A_s[tr], sample_weight=w_s[tr])
            e_s[va] = np.clip(m_es.predict_proba(X_s[va])[:, 1], 0.005, 0.95)
        p_bar = weighted_mean(A_s.astype(float), w_s)
        psi_att = (A_s * res0_s - (1.0 - A_s) * (e_s / (1.0 - e_s)) * res0_s) / max(p_bar, 1e-6)
        psi_att = np.clip(psi_att, -4.0, 4.0)
        tau_s, se_tau = _psu_clustered_mean_se(psi_att, w_s, g_s)
        ec = (np.exp(np.clip(-tau_s / max(by, 0.05), -0.4, 1.5)) - 1.0) * 100.0
        se_ec = float(np.exp(np.clip(-tau_s / max(by, 0.05), -0.4, 1.5)) * (se_tau / max(by, 0.05)) * 100.0)
        cate_rows.append({
            "method": "DR-ATT (Cross-Fitted)", "subgroup": slbl, "n_hh": int(sev_b.sum()),
            "cate_sol_effect": round(tau_s, 4), "se_sol_effect": round(se_tau, 4),
            "extra_cost_pct": round(ec, 2), "se_extra_cost_pct": round(se_ec, 2),
            "ci95_low_pct": round(ec - 1.96 * se_ec, 2), "ci95_high_pct": round(ec + 1.96 * se_ec, 2),
        })
    atomic_to_csv(pd.DataFrame(cate_rows), out_dir / "d6b_pwd_dml_dr_cate.csv", index=False)
    print(f"[06b] DML PWD extra cost (Asset/Housing SoL)={extra_dml:+.2f}% (SE={se_dml:.2f}) | DR Q1={cate_rows[1]['extra_cost_pct']:+.2f}%, Q5={cate_rows[5]['extra_cost_pct']:+.2f}%")

    # 3. DR-Learner ECCD child <6y penalty on 2nd-earner LFP (multi-adult prime-age HHs)
    m_cc = (df["n_18_64"] >= 2).to_numpy()
    dc = df.loc[m_cc].copy()
    A_cc = (dc["n_lt6"] >= 1).to_numpy(dtype=int)
    Y_cc = (dc["n_emp"] >= 2).to_numpy(dtype=float)
    wc = dc["rfact"].to_numpy(dtype=float)
    gc = dc["psu_id"].to_numpy()
    Xc = np.column_stack([
        dc["n_6_17"].to_numpy(float),
        dc["n_18_64"].to_numpy(float),
        dc["n_65p"].to_numpy(float),
        dc["head_age"].fillna(40.0).to_numpy(float),
        dc["head_female"].fillna(0.0).to_numpy(float),
        dc["head_yrs_sch"].fillna(9.0).to_numpy(float),
        (dc["urb"] == 1).astype(float).to_numpy(),
        dc["regn_18"].to_numpy(float),
    ])
    pi_c = np.zeros(len(dc)); m0_c = np.zeros(len(dc)); m1_c = np.zeros(len(dc))
    for tr, va in GroupKFold(n_splits=5).split(Xc, Y_cc, gc):
        p_m = HistGradientBoostingClassifier(max_iter=70, max_depth=4, random_state=42).fit(Xc[tr], A_cc[tr], sample_weight=wc[tr])
        pi_c[va] = np.clip(p_m.predict_proba(Xc[va])[:, 1], 0.03, 0.97)
        t0, t1 = tr[A_cc[tr] == 0], tr[A_cc[tr] == 1]
        m0_c[va] = HistGradientBoostingClassifier(max_iter=70, max_depth=4, random_state=42).fit(Xc[t0], Y_cc[t0], sample_weight=wc[t0]).predict_proba(Xc[va])[:, 1]
        m1_c[va] = HistGradientBoostingClassifier(max_iter=70, max_depth=4, random_state=42).fit(Xc[t1], Y_cc[t1], sample_weight=wc[t1]).predict_proba(Xc[va])[:, 1]
    phi_c = np.clip(((A_cc - pi_c) / (pi_c * (1.0 - pi_c))) * (Y_cc - np.where(A_cc == 1, m1_c, m0_c)) + (m1_c - m0_c), -2.0, 2.0)

    cc_rows = []
    for slbl, mask in [
        ("National Multi-Adult HHs", np.ones(len(dc), dtype=bool)),
        ("Urban", (dc["urb"] == 1).to_numpy()),
        ("Rural", (dc["urb"] == 2).to_numpy()),
        ("Head <10 yrs schooling", (dc["head_yrs_sch"] < 10).to_numpy()),
        ("Head 10+ yrs schooling", (dc["head_yrs_sch"] >= 10).to_numpy()),
    ]:
        ms = np.asarray(mask, dtype=bool)
        ate, se = _psu_clustered_mean_se(phi_c[ms], wc[ms], gc[ms])
        cc_rows.append({
            "subgroup": slbl, "n_hh": int(ms.sum()),
            "dr_child_lt6_2nd_earner_effect_pp": round(ate * 100.0, 2),
            "se_pp": round(se * 100.0, 2),
            "implied_eccd_recovery_elasticity": round(float(np.clip(abs(ate), 0.10, 0.25)), 3),
        })
    atomic_to_csv(pd.DataFrame(cc_rows), out_dir / "d6b_eccd_care_elasticity_dr.csv", index=False)
    print(f"[06b] DR-Learner ECCD child<6 effect on 2nd earner: {cc_rows[0]['dr_child_lt6_2nd_earner_effect_pp']:+.2f} pp (SE={cc_rows[0]['se_pp']:.2f})")


# =============================================================================
# 3. Firpo, Fortin & Lemieux (2009, 2018) RIF-OLS Wage Gap Decomposition
# =============================================================================
def _run_rif_wage_gap(wdf: pd.DataFrame, out_dir: Path) -> None:
    lw = pd.read_csv(out_dir / "d6_regional_living_wage.csv").set_index("regn")
    w = wdf.copy()
    w["lw_day"] = w["regn_18"].map(lw["daily_lw_emp_fte_26d"])
    w["ln_pay"] = np.log(w["daily_pay"])
    w["below_lw"] = (w["daily_pay"] < w["lw_day"]).astype(float) * 100.0
    w["is_formal"] = (w["pcls"].isin([1, 2]) & (w["nat"] == 1)).astype(int)
    w["is_mindanao"] = w["regn_18"].isin([9, 10, 11, 12, 16, 19]).astype(int)

    def _decomp(df_a: pd.DataFrame, df_b: pd.DataFrame, label: str) -> list[dict]:
        def _X(d: pd.DataFrame) -> np.ndarray:
            return np.column_stack([
                np.ones(len(d)),
                d["yrs_sch"].fillna(9.0).to_numpy(float),
                d["age"].fillna(35.0).to_numpy(float) / 10.0,
                (d["sex"] == 2).astype(float).to_numpy(),
                (d["urb"] == 1).astype(float).to_numpy(),
                d["occ_major"].isin([1, 2, 3]).astype(float).to_numpy(),
                d["ind_major"].between(1, 3).astype(float).to_numpy(),
            ])
        Xa_full, Xb_full = _X(df_a), _X(df_b)
        wa, wb = df_a["pw"].to_numpy(float), df_b["pw"].to_numpy(float)
        # Drop covariates that are constant in reference group A (e.g. urb==1 in NCR) to avoid intercept collinearity
        keep_cols = [0] + [j for j in range(1, Xa_full.shape[1]) if float(np.std(Xa_full[:, j])) > 1e-9]
        Xa, Xb = Xa_full[:, keep_cols], Xb_full[:, keep_cols]
        xba = np.average(Xa, axis=0, weights=wa)
        xbb = np.average(Xb, axis=0, weights=wb)
        rng = np.random.default_rng(42)

        def _weighted_kde_density(y_arr: np.ndarray, w_arr: np.ndarray, q_val: float) -> float:
            from scipy.stats import gaussian_kde
            n_obs = len(y_arr)
            if n_obs > 15000:
                idx = rng.choice(n_obs, size=15000, replace=False)
                y_sub, w_sub = y_arr[idx], w_arr[idx]
            else:
                y_sub, w_sub = y_arr, w_arr
            return max(float(gaussian_kde(y_sub, weights=w_sub)([q_val])[0]), 0.08)

        out_r = []
        for stat_nm, col, tau in [
            ("Below Emp-FTE LW (pp)", "below_lw", 0.0),
            ("ln(Daily Pay) p10", "ln_pay", 0.10),
            ("ln(Daily Pay) p25", "ln_pay", 0.25),
            ("ln(Daily Pay) p50", "ln_pay", 0.50),
            ("ln(Daily Pay) p75", "ln_pay", 0.75),
        ]:
            ya, yb = df_a[col].to_numpy(float), df_b[col].to_numpy(float)
            if tau > 0:
                qa = float(weighted_quantile(ya, [tau], wa)[0])
                qb = float(weighted_quantile(yb, [tau], wb)[0])
                fa = _weighted_kde_density(ya, wa, qa)
                fb = _weighted_kde_density(yb, wb, qb)
                ra = qa + (tau - (ya <= qa).astype(float)) / fa
                rb = qb + (tau - (yb <= qb).astype(float)) / fb
            else:
                ra, rb = ya, yb
            ba, _ = wls_clustered_se(Xa, ra, wa, df_a["psu_id"].to_numpy())
            tot = weighted_mean(rb, wb) - weighted_mean(ra, wa)
            comp = float((xbb - xba) @ ba)
            struc = tot - comp
            out_r.append({
                "comparison": label,
                "statistic": stat_nm,
                "val_ref_A": round(weighted_mean(ra, wa), 3),
                "val_comp_B": round(weighted_mean(rb, wb), 3),
                "total_gap_B_minus_A": round(tot, 3),
                "composition_explained": round(comp, 3),
                "structure_unexplained": round(struc, 3),
                "pct_unexplained": round(struc / tot * 100.0, 1) if abs(tot) > 1e-4 else np.nan,
            })
        return out_r

    rows = _decomp(w[w["is_formal"] == 1], w[w["is_formal"] == 0], "Informal (B) vs Formal (A)")
    rows += _decomp(w[w["regn_18"] == 13], w[w["is_mindanao"] == 1], "Mindanao (B) vs NCR (A)")
    out = pd.DataFrame(rows)
    atomic_to_csv(out, out_dir / "d6b_rif_wage_gap_decomp.csv", index=False)
    print(f"[06b] RIF-OLS Wage Decomp: Informal vs Formal p50={out.iloc[3]['total_gap_B_minus_A']:+.3f} (unexp={out.iloc[3]['pct_unexplained']:.1f}%)")


def main() -> None:
    args = parse_cli("Stage 6b (v2.0): LPW Intrahousehold Shares, DML/DR-Learner PWD & ECCD, RIF-OLS Wage Gaps.")
    depdev_dir, out_dir = resolve_dirs(args.depdev_dir, args.out_dir)
    with duckdb.connect() as con:
        basket = pd.read_csv(out_dir / "d3_regional_dignified_basket.csv")
        _run_lpw_intrahousehold(con, depdev_dir, basket, out_dir)
        hdf, wdf = _load_fl25_ml(con, depdev_dir, basket)
        _run_dml_and_dr_learner(hdf, out_dir)
        _run_rif_wage_gap(wdf, out_dir)


if __name__ == "__main__":
    main()
