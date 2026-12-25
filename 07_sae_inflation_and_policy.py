# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "pandas>=2.2",
#   "numpy>=1.26",
#   "scipy>=1.13",
#   "duckdb>=1.1",
# ]
# ///
"""Stage 7 (v2.0): Spatial GVF-Bootstrap Arcsin-REML SAE (112 Domains), Democratic/Plutocratic CPI, 2026 CoL Microsim, MVPF & WDRO Portfolio."""
from __future__ import annotations

import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from numpy.polynomial.hermite import hermgauss
from scipy.optimize import minimize, minimize_scalar
from scipy.stats import chi2, kurtosis, shapiro, skew

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage07_policy import run_policy_counterfactuals
from dls_io import (
    REGN_18_ORDER,
    REGN_SHORT_MAP,
    atomic_to_csv,
    find_fies_lfs,
    harmonize_regn_18,
    load_nwpc_wages,
    parse_cli,
    resolve_dirs,
    sql_path,
    solve_gross_from_net_2025,
    taylor_se_ratio,
    weighted_mean,
    weighted_quantile,
    wprov_to_atomic_domain,
)

# Precompute 25-node Gauss-Hermite nodes/weights for exact emdi (Harmening 2023) arcsin back-transform
GH_X, GH_W = hermgauss(25)
GH_Z = GH_X * np.sqrt(2.0)
GH_WT = GH_W / np.sqrt(np.pi)


def _exact_arcsin_backtransform(theta: np.ndarray, g1: np.ndarray) -> np.ndarray:
    """Exact numerical integration E[sin^2(clip(T, 0, pi/2))] for T ~ N(theta, g1)."""
    sd = np.sqrt(np.maximum(g1, 1e-10))[:, None]
    t_mat = np.clip(theta[:, None] + sd * GH_Z[None, :], 0.0, np.pi / 2.0)
    return np.clip((np.sin(t_mat) ** 2) @ GH_WT, 0.001, 0.999)


def _load_fies_lfs_2025_policy(con: duckdb.DuckDBPyConnection, depdev_dir: Path, basket: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    f_hh, f_mem = find_fies_lfs(depdev_dir, 2025)
    sp_hh = sql_path(f_hh)
    sp_mem = sql_path(f_mem)

    q_hh = f"""
    WITH mr AS (
      SELECT
        TRIM(CAST(SEQNO AS VARCHAR)) AS seq_no,
        TRY_CAST(TRIM(CAST(C05_AGE AS VARCHAR)) AS INT) AS age,
        TRY_CAST(TRIM(CAST(C04_SEX AS VARCHAR)) AS INT) AS sex,
        COALESCE(TRY_CAST(TRIM(CAST(CYRS_SCHOOLING AS VARCHAR)) AS DOUBLE), 0.0) AS yrs_sch,
        TRY_CAST(TRIM(CAST(CNEWEMPSTAT AS VARCHAR)) AS INT) AS emp,
        TRY_CAST(TRIM(CAST(C23_PCLASS AS VARCHAR)) AS INT) AS pcls,
        TRY_CAST(TRIM(CAST(C17_NATEM AS VARCHAR)) AS INT) AS nat,
        TRY_CAST(TRIM(CAST(CC16_MAJOR_IND AS VARCHAR)) AS INT) AS ind_maj,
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
        SUM(CASE WHEN age < 6 THEN 1 ELSE 0 END) AS n_lt6,
        SUM(CASE WHEN age BETWEEN 18 AND 64 THEN 1 ELSE 0 END) AS n_18_64,
        SUM(CASE WHEN age < 15 OR age >= 65 THEN 1 ELSE 0 END) AS n_dep,
        SUM(CASE WHEN age BETWEEN 13 AND 49 AND sex=2 THEN 1 ELSE 0 END) AS n_reprod_f,
        SUM(CASE WHEN age >= 18 AND yrs_sch >= 10 THEN 1 ELSE 0 END) AS n_hs_plus,
        SUM(CASE WHEN age >= 18 THEN 1 ELSE 0 END) AS n_18p,
        SUM(CASE WHEN emp=1 THEN 1 ELSE 0 END) AS n_emp,
        SUM(CASE WHEN emp=1 AND pcls IN (1,2) AND nat=1 THEN 1 ELSE 0 END) AS n_formal,
        SUM(CASE WHEN emp=1 AND ind_maj BETWEEN 1 AND 3 THEN 1 ELSE 0 END) AS n_agri,
        SUM(CASE WHEN age >= 5 AND (wg_see>=3 OR wg_hear>=3 OR wg_walk>=3 OR wg_rem>=3 OR wg_self>=3 OR wg_comm>=3) THEN 1 ELSE 0 END) AS n_pwd_wg3
      FROM mr
      GROUP BY 1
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
      COALESCE(TRY_CAST(TRIM(CAST(h.ACTRENT AS VARCHAR)) AS DOUBLE), 0.0) AS actrent,
      COALESCE(TRY_CAST(TRIM(CAST(h.IMPUTED_RENT AS VARCHAR)) AS DOUBLE), 0.0) AS imp_rent,
      COALESCE(TRY_CAST(TRIM(CAST(h.BIMPUTED_RENT AS VARCHAR)) AS DOUBLE), 0.0) AS bimp_rent,
      COALESCE(TRY_CAST(TRIM(CAST(h.HEALTH AS VARCHAR)) AS DOUBLE), 0.0) AS health,
      COALESCE(TRY_CAST(TRIM(CAST(h.TRANSPORT AS VARCHAR)) AS DOUBLE), 0.0) AS transport,
      COALESCE(TRY_CAST(TRIM(CAST(h.HOUSING_WATER AS VARCHAR)) AS DOUBLE), 0.0) AS housing_water,
      COALESCE(TRY_CAST(TRIM(CAST(h.COMMUNICATION AS VARCHAR)) AS DOUBLE), 0.0) AS communication,
      COALESCE(TRY_CAST(TRIM(CAST(h.CLOTH AS VARCHAR)) AS DOUBLE), 0.0) AS cloth,
      COALESCE(TRY_CAST(TRIM(CAST(h.FURNISHING AS VARCHAR)) AS DOUBLE), 0.0) AS furnishing,
      COALESCE(TRY_CAST(TRIM(CAST(h.EDUCATION AS VARCHAR)) AS DOUBLE), 0.0) AS education,
      COALESCE(TRY_CAST(TRIM(CAST(h.WAGES AS VARCHAR)) AS DOUBLE), 0.0) AS wages,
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
    hdf["domain_id"] = hdf["regn_18"].astype(str) + "_" + hdf["rprov"].astype(str)
    hdf["psu_id"] = hdf["domain_id"] + "_" + hdf["rpsu"].astype(str)

    b_map = {(int(r["regn"]), int(r["urb"])): r for _, r in basket.iterrows()}
    dlf_yr = np.empty(len(hdf), dtype=float)
    srl_yr = np.empty(len(hdf), dtype=float)
    food_fort_saving_yr = np.empty(len(hdf), dtype=float)
    lpg_cost_yr = np.empty(len(hdf), dtype=float)
    elec_cost_yr = np.empty(len(hdf), dtype=float)
    rg_a, u_a, fs_a, rf_a = hdf["regn_18"].to_numpy(int), hdf["urb"].to_numpy(int), hdf["fsize"].to_numpy(float), hdf["n_reprod_f"].to_numpy(float)
    for i in range(len(hdf)):
        rec = b_map.get((int(rg_a[i]), int(u_a[i])), b_map[(int(rg_a[i]), 1)])
        sc = (fs_a[i] / 4.0) ** 0.73
        dlf_yr[i] = float(rec["dlf_4_owner_mo"]) * 12.0 * sc
        srl_yr[i] = float(rec["srl_4_owner_mo"]) * 12.0 * sc
        food_fort_saving_yr[i] = max(0.0, float(rec["p1_food_unfort"]) - float(rec["p1_food_fort"])) * 12.0 * min(rf_a[i], 3.0)
        lpg_cost_yr[i] = float(rec["p3_lpg"]) * 12.0
        elec_cost_yr[i] = float(rec["p3_elec"]) * 12.0
    hdf["dlf_yr"] = dlf_yr
    hdf["srl_yr"] = srl_yr
    hdf["fort_saving_yr"] = food_fort_saving_yr
    hdf["lpg_cost_yr"] = lpg_cost_yr
    hdf["elec_cost_yr"] = elec_cost_yr

    q_w = f"""
    SELECT
      TRIM(CAST(m.SEQNO AS VARCHAR)) AS seq_no,
      TRY_CAST(TRIM(CAST(h.W_REGN_R9SULU AS VARCHAR)) AS INT) AS regn_raw,
      TRY_CAST(TRIM(CAST(h.W_PROV AS VARCHAR)) AS INT) AS wprov,
      TRY_CAST(TRIM(CAST(m.C23_PCLASS AS VARCHAR)) AS INT) AS pcls,
      TRY_CAST(TRIM(CAST(m.C17_NATEM AS VARCHAR)) AS INT) AS nat,
      TRY_CAST(TRIM(CAST(m.C25_PBASIC AS VARCHAR)) AS DOUBLE) AS daily_pay,
      COALESCE(TRY_CAST(TRIM(CAST(m.CPWGTPRV AS VARCHAR)) AS DOUBLE), TRY_CAST(TRIM(CAST(h.RFACT AS VARCHAR)) AS DOUBLE)) AS pw
    FROM read_csv_auto('{sp_mem}', all_varchar=true) m
    INNER JOIN read_csv_auto('{sp_hh}', all_varchar=true) h ON TRIM(CAST(m.SEQNO AS VARCHAR)) = TRIM(CAST(h.SEQNO AS VARCHAR))
    WHERE TRY_CAST(TRIM(CAST(m.CNEWEMPSTAT AS VARCHAR)) AS INT) = 1
      AND TRY_CAST(TRIM(CAST(m.C25_PBASIC AS VARCHAR)) AS DOUBLE) > 0
      AND TRY_CAST(TRIM(CAST(m.C23_PCLASS AS VARCHAR)) AS INT) IN (0, 1, 2)
    """
    wdf = con.execute(q_w).df()
    wdf["regn_18"] = harmonize_regn_18(wdf["regn_raw"].fillna(-1).to_numpy(), wdf["wprov"].fillna(-1).to_numpy())
    return hdf, wdf


# =============================================================================
# 1. Spatial GVF + External-Covariate Arcsin-REML SAE (Corral 2022, Pratesi-Salvati 2008, Harmening 2023)
# =============================================================================
def _fit_fh_core(y: np.ndarray, X: np.ndarray, D: np.ndarray, W: np.ndarray | None = None, rho_fixed: float | None = 0.0) -> dict:
    m = len(y)
    I_m = np.eye(m)

    def _neg_reml(params: np.ndarray) -> float:
        su2 = float(np.exp(params[0]))
        rho = 0.0 if (W is None or rho_fixed is not None) else float(np.clip(params[1], -0.82, 0.82))
        if W is None or rho == 0.0:
            vi = D + su2
            inv_v = 1.0 / vi
            logdet_v = float(np.sum(np.log(vi)))
            XtV = X.T * inv_v[None, :]
            XtVX = XtV @ X
            s, ld = np.linalg.slogdet(XtVX)
            if s <= 0:
                return 1e12
            beta = np.linalg.solve(XtVX, XtV @ y)
            r = y - X @ beta
            quad = float(np.sum((r ** 2) * inv_v))
            return 0.5 * (logdet_v + float(ld) + quad)
        A = I_m - rho * W
        try:
            G = su2 * np.linalg.inv(A.T @ A)
            V = G + np.diag(D)
            s_v, logdet_v = np.linalg.slogdet(V)
            if s_v <= 0:
                return 1e12
            V_inv = np.linalg.inv(V)
            XtVX = X.T @ V_inv @ X
            s_x, ld_x = np.linalg.slogdet(XtVX)
            if s_x <= 0:
                return 1e12
            beta = np.linalg.solve(XtVX, X.T @ (V_inv @ y))
            r = y - X @ beta
            return 0.5 * (float(logdet_v) + float(ld_x) + float(r @ (V_inv @ r)))
        except np.linalg.LinAlgError:
            return 1e12

    if W is None or rho_fixed is not None:
        r_opt = minimize_scalar(lambda lv: _neg_reml(np.array([lv])), bounds=(-12.0, -1.0), method="bounded")
        su2_hat = float(np.exp(r_opt.x))
        rho_hat = 0.0
        nll = float(r_opt.fun)
        vi = D + su2_hat
        XtV = X.T / vi[None, :]
        XwX_inv = np.linalg.pinv(XtV @ X)
        beta_hat = XwX_inv @ (XtV @ y)
        gamma = su2_hat / vi
        theta = gamma * y + (1.0 - gamma) * (X @ beta_hat)
        g1 = gamma * D
        G_hat = np.diag(np.full(m, su2_hat))
    else:
        r_opt = minimize(
            _neg_reml,
            x0=np.array([-5.0, 0.25]),
            method="L-BFGS-B",
            bounds=[(-12.0, -1.0), (-0.82, 0.82)],
        )
        su2_hat = float(np.exp(r_opt.x[0]))
        rho_hat = float(r_opt.x[1])
        nll = float(r_opt.fun)
        A = I_m - rho_hat * W
        G_hat = su2_hat * np.linalg.inv(A.T @ A)
        V = G_hat + np.diag(D)
        V_inv = np.linalg.inv(V)
        XwX_inv = np.linalg.pinv(X.T @ V_inv @ X)
        beta_hat = XwX_inv @ (X.T @ (V_inv @ y))
        resid = y - X @ beta_hat
        u_hat = G_hat @ (V_inv @ resid)
        theta = X @ beta_hat + u_hat
        # Conditional variance matrix G - G V^-1 G
        cond_var = G_hat - G_hat @ V_inv @ G_hat
        g1 = np.maximum(np.diag(cond_var), 1e-8)
        gamma = np.clip(g1 / np.maximum(D, 1e-8), 0.0, 1.0)

    return {"su2": su2_hat, "rho": rho_hat, "nll": nll, "beta": beta_hat, "theta": theta, "g1": g1, "gamma": gamma, "G": G_hat}


def _run_fay_herriot_sae(hdf: pd.DataFrame, out_dir: Path) -> None:
    hdf = hdf.copy()
    hdf["atomic_dom"] = hdf["wprov"].map(wprov_to_atomic_domain)
    hdf["poor_dlf"] = (hdf["toinc"] < hdf["dlf_yr"]).astype(float)

    dom_rows = []
    for dom, g in hdf.groupby("atomic_dom"):
        wm = g["mem_w"].to_numpy(dtype=float)
        wh = g["rfact"].to_numpy(dtype=float)
        p = weighted_mean(g["poor_dlf"].to_numpy(), wm)
        if not np.isfinite(p) or len(g) < 30:
            continue
        se = taylor_se_ratio(g["poor_dlf"].to_numpy() * wm, wm, g["domain_id"].to_numpy(), g["psu_id"].to_numpy())
        p_c = float(np.clip(p, 0.005, 0.995))
        se_c = float(max(se, 0.004))
        y_arc = float(np.arcsin(np.sqrt(p_c)))
        d_var = (se_c ** 2) / (4.0 * p_c * (1.0 - p_c))
        rg_mode = int(g["regn_18"].mode().iloc[0])
        dom_rows.append({
            "atomic_domain": dom, "regn": rg_mode, "region_short": REGN_SHORT_MAP[rg_mode],
            "n_hh": len(g), "pop_w": float(wm.sum()), "p_direct": p, "p_c": p_c, "se_direct": se_c,
            "cv_direct_pct": (se_c / max(p, 0.01)) * 100.0, "y_arc": y_arc, "d_var_raw": d_var,
            # Legacy internal covariates kept strictly for LORO R2 audit comparison
            "x_urb_int": weighted_mean((g["urb"] == 1).astype(float), wh),
            "x_agri_int": weighted_mean((g["n_agri"] / np.maximum(g["n_emp"], 1.0)).to_numpy(), wh),
            "x_hs_int": weighted_mean((g["n_hs_plus"] / np.maximum(g["n_18p"], 1.0)).to_numpy(), wh),
            "x_formal_int": weighted_mean((g["n_formal"] / np.maximum(g["n_emp"], 1.0)).to_numpy(), wh),
            "x_dep_int": weighted_mean((g["n_dep"] / np.maximum(g["fsize"], 1.0)).to_numpy(), wh),
        })
    df_d = pd.DataFrame(dom_rows).reset_index(drop=True)
    if len(df_d) > 112:
        df_d = df_d.sort_values("pop_w", ascending=False).head(112).reset_index(drop=True)

    # Merge EXTERNAL zero-error covariates (OpenSTAT PO_2024 + Meta RWI + BIR Zonal Values)
    ext_cols = []
    p_c24 = out_dir / "e1_openstat_census2024_112dom.csv"
    if p_c24.exists():
        c24 = pd.read_csv(p_c24).drop_duplicates(subset=["atomic_domain"])
        keep = [c for c in ["atomic_domain", "pct_urban_2024", "dep_ratio_2024", "share_65p_2024", "pop_density_2024", "avg_hh_size_2024"] if c in c24.columns]
        df_d = df_d.merge(c24[keep], on="atomic_domain", how="left")
        ext_cols += [c for c in keep if c != "atomic_domain"]
    p_rwi = out_dir / "e1_meta_rwi_112dom.csv"
    if p_rwi.exists():
        rw = pd.read_csv(p_rwi).drop_duplicates(subset=["atomic_domain"])
        keep = [c for c in ["atomic_domain", "rwi_mean", "rwi_sd"] if c in rw.columns]
        df_d = df_d.merge(rw[keep], on="atomic_domain", how="left")
        ext_cols += [c for c in keep if c != "atomic_domain"]
    p_bir = out_dir / "e1_bir_zonal_values_prov.csv"
    if p_bir.exists():
        br = pd.read_csv(p_bir).drop_duplicates(subset=["atomic_domain"])
        if "bir_zonal_median_sqm" in br.columns:
            br["ln_bir_zonal"] = np.log1p(np.maximum(br["bir_zonal_median_sqm"].to_numpy(float), 0.0))
            df_d = df_d.merge(br[["atomic_domain", "ln_bir_zonal"]], on="atomic_domain", how="left")
            ext_cols.append("ln_bir_zonal")
    p_ndhs_sp = out_dir / "e1_ndhs_2022_spatial_112dom.csv"
    ndhs_sp_df = None
    if p_ndhs_sp.exists():
        ndhs_sp_df = pd.read_csv(p_ndhs_sp).drop_duplicates(subset=["atomic_domain"])
        if {"ndhs_aridity_2020", "ndhs_lst_day_2020", "ndhs_travel_min_mean"} <= set(ndhs_sp_df.columns):
            nsp = ndhs_sp_df[["atomic_domain", "ndhs_aridity_2020", "ndhs_lst_day_2020", "ndhs_travel_min_mean"]].copy()
            nsp["ln_ndhs_travel"] = np.log1p(np.maximum(nsp["ndhs_travel_min_mean"].to_numpy(float), 0.0))
            df_d = df_d.merge(nsp[["atomic_domain", "ndhs_aridity_2020", "ndhs_lst_day_2020", "ln_ndhs_travel"]], on="atomic_domain", how="left")
            ext_cols += ["ndhs_aridity_2020", "ndhs_lst_day_2020", "ln_ndhs_travel"]

    # Log-transform skewed density
    if "pop_density_2024" in df_d.columns:
        df_d["ln_pop_dens_2024"] = np.log1p(np.maximum(df_d["pop_density_2024"].fillna(df_d["pop_density_2024"].median()).to_numpy(float), 0.0))
        ext_cols = ["ln_pop_dens_2024" if c == "pop_density_2024" else c for c in ext_cols]

    # Audit coverage & standardize external X (regional median fallback for rare missing domains)
    cov_ok = []
    for c in ext_cols:
        cov = float(df_d[c].notna().mean())
        if cov >= 0.75:
            df_d[c] = df_d.groupby("regn")[c].transform(lambda s: s.fillna(s.median()))
            df_d[c] = df_d[c].fillna(df_d[c].median())
            cov_ok.append(c)
    use_ext = len(cov_ok) >= 3
    if use_ext:
        X_raw = df_d[cov_ok].to_numpy(dtype=float)
        X_std = (X_raw - X_raw.mean(axis=0)) / np.maximum(X_raw.std(axis=0), 1e-8)
        X = np.column_stack([np.ones(len(df_d)), X_std])
        cov_label = f"External ({len(cov_ok)} cols: {', '.join(cov_ok)})"
    else:
        X_int = df_d[["x_urb_int", "x_agri_int", "x_hs_int", "x_formal_int", "x_dep_int"]].to_numpy(dtype=float)
        X = np.column_stack([np.ones(len(df_d)), X_int])
        cov_label = "Fallback_Internal_FIES"

    # Corral et al. (2022) GVF variance smoothing
    y = df_d["y_arc"].to_numpy(dtype=float)
    D_raw = df_d["d_var_raw"].to_numpy(dtype=float)
    X_gvf = np.column_stack([
        np.ones(len(df_d)),
        np.log(np.maximum(df_d["n_hh"].to_numpy(float), 10.0)),
        np.log(np.maximum(df_d["p_c"].to_numpy(float) * (1.0 - df_d["p_c"].to_numpy(float)), 1e-4)),
    ])
    ly = np.log(np.maximum(D_raw, 1e-6))
    b_gvf = np.linalg.lstsq(X_gvf, ly, rcond=None)[0]
    eta_gvf = X_gvf @ b_gvf
    s2_gvf = float(np.var(ly - eta_gvf, ddof=3))
    D_gvf = np.clip(np.exp(eta_gvf + 0.5 * s2_gvf), 1e-5, 0.05)

    # Spatial kNN-4 row-standardized weight matrix W from HDX COD-AB centroids
    W = None
    cen_p = out_dir / "e1_phl_adm2_centroids_W.csv"
    if cen_p.exists():
        cen = pd.read_csv(cen_p)
        dom_idx = {d: i for i, d in enumerate(df_d["atomic_domain"].tolist())}
        m = len(df_d)
        W_mat = np.zeros((m, m), dtype=float)
        for _, cr in cen.iterrows():
            i = dom_idx.get(str(cr["atomic_domain"]))
            if i is None:
                continue
            for nb in str(cr.get("knn4_domains", "")).split("|"):
                j = dom_idx.get(nb.strip())
                if j is not None and j != i:
                    W_mat[i, j] = 1.0
        # Ensure every row has at least 1 neighbor using closest distance in region
        for i in range(m):
            if W_mat[i].sum() == 0:
                same_r = np.where((df_d["regn"].to_numpy() == df_d["regn"].iloc[i]) & (np.arange(m) != i))[0]
                if len(same_r) > 0:
                    W_mat[i, same_r[:min(3, len(same_r))]] = 1.0
            if W_mat[i].sum() > 0:
                W_mat[i] /= W_mat[i].sum()
        if np.all(W_mat.sum(axis=1) > 0):
            W = W_mat

    # Fit Non-Spatial FH and Spatial SAR FH, run LRT
    fit_ns = _fit_fh_core(y, X, D_gvf, W=None, rho_fixed=0.0)
    fit_sp = _fit_fh_core(y, X, D_gvf, W=W, rho_fixed=None) if W is not None else fit_ns
    lrt_stat = max(0.0, 2.0 * (fit_ns["nll"] - fit_sp["nll"]))
    lrt_p = float(1.0 - chi2.cdf(lrt_stat, df=1)) if W is not None else 1.0
    use_spatial = (W is not None) and (lrt_p < 0.10)
    fit = fit_sp if use_spatial else fit_ns

    # Exact Harmening (2023) Gauss-Hermite arcsin back-transform
    p_eblup_raw = _exact_arcsin_backtransform(fit["theta"], fit["g1"])

    # Gonzalez-Manteiga et al. (2008) parametric bootstrap MSE (B=250, fixed fitted rho for speed/stability)
    rng = np.random.default_rng(2026)
    B = 250
    m = len(y)
    L_G = np.linalg.cholesky(fit["G"] + 1e-10 * np.eye(m))
    sd_D = np.sqrt(D_gvf)
    sq_err = np.zeros((B, m), dtype=float)
    X_beta = X @ fit["beta"]
    for b in range(B):
        u_b = L_G @ rng.standard_normal(m)
        theta_true = X_beta + u_b
        p_true = np.clip(np.sin(np.clip(theta_true, 0.0, np.pi / 2.0)) ** 2, 0.001, 0.999)
        y_b = theta_true + sd_D * rng.standard_normal(m)
        fb = _fit_fh_core(y_b, X, D_gvf, W=W if use_spatial else None, rho_fixed=fit["rho"] if use_spatial else 0.0)
        p_hat_b = _exact_arcsin_backtransform(fb["theta"], fb["g1"])
        sq_err[b] = (p_hat_b - p_true) ** 2
    mse_boot = np.mean(sq_err, axis=0)
    se_eblup = np.sqrt(np.maximum(mse_boot, 1e-8))

    # Regional population-weighted ratio benchmarking
    p_eblup_bench = p_eblup_raw.copy()
    for rg, grp in df_d.groupby("regn"):
        idx = grp.index.to_numpy()
        wp = grp["pop_w"].to_numpy()
        dir_reg = float(np.average(grp["p_direct"].to_numpy(), weights=wp))
        eb_reg = float(np.average(p_eblup_raw[idx], weights=wp))
        if eb_reg > 1e-6:
            p_eblup_bench[idx] = np.clip(p_eblup_raw[idx] * (dir_reg / eb_reg), 0.001, 0.999)

    # Yeh et al. (2020) LORO spatial cross-validation R2 (external vs legacy internal)
    def _loro_r2(Xm: np.ndarray) -> float:
        preds = np.zeros(m)
        regs = df_d["regn"].to_numpy()
        for rg in np.unique(regs):
            va = regs == rg
            tr = ~va
            if tr.sum() < Xm.shape[1] + 2:
                preds[va] = y[tr].mean()
            else:
                bt = np.linalg.lstsq(Xm[tr], y[tr], rcond=None)[0]
                preds[va] = Xm[va] @ bt
        ss_res = float(np.sum((y - preds) ** 2))
        ss_tot = float(np.sum((y - y.mean()) ** 2))
        return 1.0 - ss_res / max(ss_tot, 1e-9)

    r2_loro_ext = _loro_r2(X)
    X_int_full = np.column_stack([np.ones(m), df_d[["x_urb_int", "x_agri_int", "x_hs_int", "x_formal_int", "x_dep_int"]].to_numpy(float)])
    r2_loro_int = _loro_r2(X_int_full)

    # Corral (2022) residual & calibration diagnostics
    u_res = fit["theta"] - (X @ fit["beta"])
    u_std = u_res / max(np.std(u_res), 1e-8)
    sw_stat, sw_p = shapiro(u_std)
    cal_slope = float(np.polyfit(p_eblup_bench, df_d["p_direct"].to_numpy(), 1)[0])

    df_d["gamma_shrinkage"] = np.round(fit["gamma"], 4)
    df_d["p_direct_pct"] = np.round(df_d["p_direct"] * 100.0, 2)
    df_d["se_direct_pp"] = np.round(df_d["se_direct"] * 100.0, 2)
    df_d["cv_direct_pct"] = np.round(df_d["cv_direct_pct"], 2)
    df_d["p_eblup_pct"] = np.round(p_eblup_bench * 100.0, 2)
    df_d["se_eblup_pp"] = np.round(se_eblup * 100.0, 2)
    df_d["cv_eblup_pct"] = np.round((se_eblup / np.maximum(p_eblup_bench, 0.01)) * 100.0, 2)
    df_d["ci95_low_pct"] = np.round(np.clip((p_eblup_bench - 1.96 * se_eblup) * 100.0, 0.0, 100.0), 2)
    df_d["ci95_high_pct"] = np.round(np.clip((p_eblup_bench + 1.96 * se_eblup) * 100.0, 0.0, 100.0), 2)
    df_d["se_reduction_pct"] = np.round((1.0 - df_d["se_eblup_pp"] / np.maximum(df_d["se_direct_pp"], 0.01)) * 100.0, 2)
    df_d["pop_w_m"] = np.round(df_d["pop_w"] / 1e6, 4)

    cols_out = [
        "atomic_domain", "regn", "region_short", "n_hh", "pop_w_m",
        "p_direct_pct", "se_direct_pp", "cv_direct_pct",
        "p_eblup_pct", "se_eblup_pp", "cv_eblup_pct", "ci95_low_pct", "ci95_high_pct",
        "se_reduction_pct", "gamma_shrinkage",
    ]
    df_out = df_d[cols_out].sort_values("p_eblup_pct", ascending=False).reset_index(drop=True)
    atomic_to_csv(df_out, out_dir / "d7_sae_112_provinces.csv", index=False)

    # 12-City Project CCHAIN geospatial validation appendix (kept outside 112-domain FH model: 10.7% coverage)
    cc_p = out_dir / "e1_cchain_geospatial_112dom.csv"
    if cc_p.exists():
        cc = pd.read_csv(cc_p)
        jm = df_out.merge(cc, on="atomic_domain", how="inner")
        if len(jm) >= 5:
            from scipy.stats import pearsonr, spearmanr
            for col in ("viirs_ntl_mean", "ookla_fixed_mean_avg_d_kbps_mean", "noah_pct_area_flood_hazard_100yr_high", "doh_doh_pois_count"):
                if col in jm.columns and jm[col].notna().sum() >= 5:
                    pr, _ = pearsonr(jm["p_eblup_pct"], jm[col].fillna(jm[col].median()))
                    sr, _ = spearmanr(jm["p_eblup_pct"], jm[col].fillna(jm[col].median()))
                    jm[f"r_pearson_{col[:12]}"] = round(float(pr), 3)
                    jm[f"rho_spearman_{col[:12]}"] = round(float(sr), 3)
            atomic_to_csv(jm, out_dir / "d7_cchain_12city_validation.csv", index=False)
            print(f"  [07] Wrote d7_cchain_12city_validation.csv ({len(jm)} matched CCHAIN cities)")

    # 112-domain NDHS 2022 spatial cross-validation (HR wealth/deprivations kept out of FH X to avoid measurement error)
    if ndhs_sp_df is not None:
        from scipy.stats import pearsonr, spearmanr
        nv_cols = [
            "atomic_domain", "ndhs_n_clusters", "ndhs_pct_pip", "ndhs_n_hh", "low_n_flag",
            "ndhs_wealth_mean", "ndhs_clean_cook_pct", "ndhs_fin_all3_pct", "ndhs_san_basic_pct",
            "ndhs_travel_min_mean", "ndhs_ntl_mean", "ndhs_aridity_2020", "ndhs_lst_day_2020",
        ]
        nv = df_out[["atomic_domain", "regn", "region_short", "n_hh", "p_direct_pct", "p_eblup_pct", "se_eblup_pp"]].merge(
            ndhs_sp_df[[c for c in nv_cols if c in ndhs_sp_df.columns]], on="atomic_domain", how="left"
        )
        for src_col, tag in [
            ("ndhs_wealth_mean", "ndhs_wealth"),
            ("ndhs_clean_cook_pct", "clean_cook"),
            ("ndhs_fin_all3_pct", "fin_all3"),
            ("ndhs_travel_min_mean", "travel"),
        ]:
            ok = nv["p_eblup_pct"].notna() & nv[src_col].notna()
            if int(ok.sum()) >= 5:
                pr, _ = pearsonr(nv.loc[ok, "p_eblup_pct"], nv.loc[ok, src_col])
                sr, _ = spearmanr(nv.loc[ok, "p_eblup_pct"], nv.loc[ok, src_col])
                nv[f"r_eblup_{tag}"] = round(float(pr), 3)
                nv[f"rho_eblup_{tag}"] = round(float(sr), 3)
            else:
                nv[f"r_eblup_{tag}"] = np.nan
                nv[f"rho_eblup_{tag}"] = np.nan
        atomic_to_csv(nv, out_dir / "d7_ndhs_spatial_sae_validation.csv", index=False)
        n_match = int(nv["ndhs_n_clusters"].notna().sum())
        med_cl = float(nv["ndhs_n_clusters"].median()) if n_match else 0.0
        print(f"  [07] Wrote d7_ndhs_spatial_sae_validation.csv ({n_match}/{len(nv)} matched, med {med_cl:.0f} clusters/dom): r(EBLUP, wealth)={nv['r_eblup_ndhs_wealth'].iloc[0]:.3f} (rho={nv['rho_eblup_ndhs_wealth'].iloc[0]:.3f})")

    n_red = int((df_out["se_eblup_pp"] < df_out["se_direct_pp"]).sum())
    summary = pd.DataFrame([{
        "n_domains": len(df_out),
        "model_selected": "Spatial_SAR_FH_GVF_Bootstrap" if use_spatial else "FH_External_GVF_Bootstrap",
        "covariates_used": cov_label,
        "sigma_u2_reml": round(fit["su2"], 6),
        "spatial_rho": round(fit["rho"], 4),
        "lrt_spatial_p": round(lrt_p, 5),
        "bootstrap_reps": B,
        "n_se_reduced": n_red,
        "pct_se_reduced": round(n_red / len(df_out) * 100.0, 1),
        "median_cv_direct_pct": round(float(df_out["cv_direct_pct"].median()), 2),
        "median_cv_eblup_pct": round(float(df_out["cv_eblup_pct"].median()), 2),
        "median_se_reduction_pct": round(float(df_out["se_reduction_pct"].median()), 2),
        "max_se_reduction_pct": round(float(df_out["se_reduction_pct"].max()), 2),
        "n_cv_gt20_direct": int((df_out["cv_direct_pct"] > 20.0).sum()),
        "n_cv_gt20_eblup": int((df_out["cv_eblup_pct"] > 20.0).sum()),
    }])
    atomic_to_csv(summary, out_dir / "d7_sae_summary.csv", index=False)

    diag = pd.DataFrame([{
        "n_domains": len(df_out),
        "covariates_source": cov_label,
        "loro_r2_external": round(r2_loro_ext, 4),
        "loro_r2_legacy_internal": round(r2_loro_int, 4),
        "nonspatial_su2": round(fit_ns["su2"], 6),
        "spatial_su2": round(fit_sp["su2"], 6),
        "spatial_rho": round(fit_sp["rho"], 4),
        "spatial_lrt_stat": round(lrt_stat, 3),
        "spatial_lrt_p": round(lrt_p, 5),
        "shapiro_w_u_std": round(float(sw_stat), 4),
        "shapiro_p_u_std": round(float(sw_p), 5),
        "skew_u_std": round(float(skew(u_std)), 3),
        "kurtosis_u_std": round(float(kurtosis(u_std)), 3),
        "calibration_slope_dir_on_eblup": round(cal_slope, 4),
    }])
    atomic_to_csv(diag, out_dir / "d7_sae_diagnostics.csv", index=False)
    print(f"[07] SAE v2.0 ({summary['model_selected'].iloc[0]}): {n_red}/{len(df_out)} SEs cut | med CV {summary['median_cv_direct_pct'].iloc[0]:.2f}% -> {summary['median_cv_eblup_pct'].iloc[0]:.2f}% | rho={fit['rho']:.3f} (p={lrt_p:.4f}) | LORO R2={r2_loro_ext:.3f}")


# =============================================================================
# 2. Democratic vs Plutocratic CPI (Prais 1959), Bug Fix & 2026 CoL Crisis Microsim (Lokshin 2025)
# =============================================================================
def _run_monthly_dls_inflation_and_2026(hdf: pd.DataFrame, basket: pd.DataFrame, out_dir: Path) -> None:
    cpi_all = pd.read_csv(out_dir / "cpi_all_income.csv", low_memory=False)
    cpi_b30 = pd.read_csv(out_dir / "cpi_bottom30.csv", low_memory=False)
    cpi_all["Geolocation"] = cpi_all["Geolocation"].astype(str).str.strip()
    cpi_all["Commodity Description"] = cpi_all["Commodity Description"].astype(str).str.strip()
    cpi_b30["Geolocation"] = cpi_b30["Geolocation"].astype(str).str.strip()

    mcols = [c for c in cpi_all.columns if any(c.startswith(f"{y} ") for y in range(2021, 2027)) and not c.endswith(("Ave", "Annual"))]
    ph_all = cpi_all[(cpi_all["Geolocation"] == "PHILIPPINES") & (cpi_all["Commodity Description"] == "0 - ALL ITEMS")].iloc[0]
    valid_mcols = [c for c in mcols if np.isfinite(pd.to_numeric(ph_all[c], errors="coerce"))]

    nsum = pd.read_csv(out_dir / "d3_national_pillar_summary.csv")
    w_raw = {r["pillar_key"]: float(r["national_4pax_mo"]) for _, r in nsum.iterrows()}
    coicop_w = [
        ("01.1 - FOOD", w_raw["p1_food_fort"]),
        ("04.1 - ACTUAL RENTALS FOR HOUSING", w_raw["p2_housing_owner"]),
        ("04.5.1 - Electricity (ND)", w_raw["p3_utilities"] * 0.50),
        ("04.4.1 - Water supply (ND)", w_raw["p3_utilities"] * 0.17),
        ("04.5.2 - Gas (ND)", w_raw["p3_utilities"] * 0.33),
        ("06 - HEALTH", w_raw["p4_health"]),
        ("07.3 - PASSENGER TRANSPORT SERVICES", w_raw["p5_transport"]),
        ("10 - EDUCATION SERVICES", w_raw["p6_education"]),
        ("08.3.2 - Mobile communication services (S)", w_raw["p7_digital"]),
        ("03 - CLOTHING AND FOOTWEAR", w_raw["p8_cloth_hygiene"] * 0.45),
        ("13.1 - PERSONAL CARE", w_raw["p8_cloth_hygiene"] * 0.55),
        ("05 - FURNISHINGS, HOUSEHOLD EQUIPMENT AND ROUTINE HOUSEHOLD MAINTENANCE", w_raw["p9_furn_social"]),
    ]
    w_tot = sum(wt for _, wt in coicop_w)
    coicop_w = [(k, wt / w_tot) for k, wt in coicop_w]

    # Prais (1959) Democratic vs Plutocratic weights from FIES-LFS 2025 household COICOP shares
    f_cols = [
        ("01.1 - FOOD", "food"),
        ("04 - HOUSING, WATER, ELECTRICITY, GAS, AND OTHER FUELS", "housing_water"),
        ("06 - HEALTH", "health"),
        ("07.3 - PASSENGER TRANSPORT SERVICES", "transport"),
        ("10 - EDUCATION SERVICES", "education"),
        ("08.3.2 - Mobile communication services (S)", "communication"),
        ("03 - CLOTHING AND FOOTWEAR", "cloth"),
        ("05 - FURNISHINGS, HOUSEHOLD EQUIPMENT AND ROUTINE HOUSEHOLD MAINTENANCE", "furnishing"),
    ]
    wh = hdf["rfact"].to_numpy(dtype=float)
    E_mat = np.column_stack([hdf[c].to_numpy(dtype=float) for _, c in f_cols])
    E_sum = np.maximum(np.sum(E_mat, axis=1), 1.0)
    S_mat = E_mat / E_sum[:, None]
    w_dem = np.average(S_mat, axis=0, weights=wh)
    w_dem /= w_dem.sum()
    w_plut = np.average(S_mat, axis=0, weights=wh * E_sum)
    w_plut /= w_plut.sum()

    ph_sub = cpi_all[cpi_all["Geolocation"] == "PHILIPPINES"].set_index("Commodity Description")
    b30_ph = cpi_b30[cpi_b30["Geolocation"].str.upper().str.contains("PHILIPPINES")]
    if "Commodity Description" in b30_ph.columns:
        hit = b30_ph[b30_ph["Commodity Description"].astype(str).str.upper().str.contains("ALL ITEMS")]
        if not hit.empty:
            b30_ph = hit
    b30_row = b30_ph.iloc[0]

    def _series_val(desc: str, mc: str) -> float:
        v = pd.to_numeric(ph_sub.loc[desc, mc], errors="coerce") if desc in ph_sub.index else np.nan
        return float(v) if np.isfinite(v) else float(pd.to_numeric(ph_sub.loc["0 - ALL ITEMS", mc], errors="coerce"))

    dls_arr = np.array([sum(wt * _series_val(d, mc) for d, wt in coicop_w) for mc in valid_mcols], dtype=float)
    dem_arr = np.array([sum(float(w_dem[j]) * _series_val(f_cols[j][0], mc) for j in range(len(f_cols))) for mc in valid_mcols], dtype=float)
    plut_arr = np.array([sum(float(w_plut[j]) * _series_val(f_cols[j][0], mc) for j in range(len(f_cols))) for mc in valid_mcols], dtype=float)
    head_arr = np.array([_series_val("0 - ALL ITEMS", mc) for mc in valid_mcols], dtype=float)
    food_arr = np.array([_series_val("01.1 - FOOD", mc) for mc in valid_mcols], dtype=float)
    b30_arr = np.array([float(pd.to_numeric(b30_row[mc], errors="coerce")) if mc in b30_row.index else np.nan for mc in valid_mcols], dtype=float)

    idx25 = [i for i, c in enumerate(valid_mcols) if c.startswith("2025 ")]
    dls_100 = dls_arr / np.nanmean(dls_arr[idx25]) * 100.0
    dem_100 = dem_arr / np.nanmean(dem_arr[idx25]) * 100.0
    plut_100 = plut_arr / np.nanmean(plut_arr[idx25]) * 100.0
    head_100 = head_arr / np.nanmean(head_arr[idx25]) * 100.0
    b30_100 = b30_arr / np.nanmean(b30_arr[idx25]) * 100.0
    food_100 = food_arr / np.nanmean(food_arr[idx25]) * 100.0

    m_rows = []
    for i, mc in enumerate(valid_mcols):
        yoy_dls = (dls_100[i] / dls_100[i - 12] - 1.0) * 100.0 if i >= 12 else np.nan
        yoy_dem = (dem_100[i] / dem_100[i - 12] - 1.0) * 100.0 if i >= 12 else np.nan
        yoy_plut = (plut_100[i] / plut_100[i - 12] - 1.0) * 100.0 if i >= 12 else np.nan
        yoy_head = (head_100[i] / head_100[i - 12] - 1.0) * 100.0 if i >= 12 else np.nan
        yoy_b30 = (b30_100[i] / b30_100[i - 12] - 1.0) * 100.0 if (i >= 12 and np.isfinite(b30_100[i]) and np.isfinite(b30_100[i - 12])) else np.nan
        yoy_food = (food_100[i] / food_100[i - 12] - 1.0) * 100.0 if i >= 12 else np.nan
        m_rows.append({
            "month": mc,
            "dls_cpi_2025base": round(float(dls_100[i]), 3),
            "democratic_cpi_2025base": round(float(dem_100[i]), 3),
            "plutocratic_cpi_2025base": round(float(plut_100[i]), 3),
            "headline_cpi_2025base": round(float(head_100[i]), 3),
            "bottom30_cpi_2025base": round(float(b30_100[i]), 3) if np.isfinite(b30_100[i]) else np.nan,
            "food_cpi_2025base": round(float(food_100[i]), 3),
            "yoy_dls_pct": round(float(yoy_dls), 2) if np.isfinite(yoy_dls) else np.nan,
            "yoy_democratic_pct": round(float(yoy_dem), 2) if np.isfinite(yoy_dem) else np.nan,
            "yoy_plutocratic_pct": round(float(yoy_plut), 2) if np.isfinite(yoy_plut) else np.nan,
            "plutocratic_minus_democratic_pp": round(float(yoy_plut - yoy_dem), 2) if np.isfinite(yoy_dem) else np.nan,
            "yoy_headline_pct": round(float(yoy_head), 2) if np.isfinite(yoy_head) else np.nan,
            "yoy_bottom30_pct": round(float(yoy_b30), 2) if np.isfinite(yoy_b30) else np.nan,
            "yoy_food_pct": round(float(yoy_food), 2) if np.isfinite(yoy_food) else np.nan,
            "dls_minus_headline_yoy_pp": round(float(yoy_dls - yoy_head), 2) if np.isfinite(yoy_dls) else np.nan,
        })
    df_m = pd.DataFrame(m_rows)
    atomic_to_csv(df_m, out_dir / "d7_dls_inflation_monthly.csv", index=False)

    # Regional 2025->2026 Projection — FIX BUG: use exact region-specific pillar shares from b_reg (NOT hardcoded!)
    cpi1 = pd.read_csv(out_dir / "d1_cpi_coicop_regions.csv")
    c_map = {(int(r["regn"]), str(r["coicop_key"])): r for _, r in cpi1.iterrows()}
    lw25 = pd.read_csv(out_dir / "d6_regional_living_wage.csv")
    nwpc = load_nwpc_wages(out_dir)
    nw21 = {int(r["regn"]): float(r["wage_daily_high_php"]) for _, r in nwpc[nwpc["year"] == 2021].iterrows()}

    def _r_col(rg: int, ck: str, col: str) -> float:
        rec = c_map.get((rg, ck))
        if rec is None or pd.isna(rec[col]):
            rec = c_map.get((0, ck))
        if rec is None or pd.isna(rec[col]):
            rec = c_map.get((0, "ALL_ITEMS"))
        return float(rec[col])

    reg_p_cols = [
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
    proj_rows = []
    for _, r in lw25.iterrows():
        rg = int(r["regn"])
        b_reg = basket[basket["regn"] == rg]
        wp = b_reg["pop_w_m"].to_numpy(dtype=float)
        rw = {pc: weighted_mean(b_reg[pc], wp) for pc, _ in reg_p_cols}
        wtot = max(sum(rw.values()), 1e-9)
        infl_25_26 = sum((rw[pc] / wtot) * _r_col(rg, ck, "ratio_25_26") for pc, ck in reg_p_cols)
        infl_21_25 = sum((rw[pc] / wtot) * _r_col(rg, ck, "ratio_21_25") for pc, ck in reg_p_cols)
        dlf_25 = float(r["net_dlf_4_mo_php"])
        dlf_26 = dlf_25 * infl_25_26
        dlf_21 = dlf_25 / infl_21_25
        fte = float(r["empirical_fte_workers"])
        lw_26 = solve_gross_from_net_2025(dlf_26 / fte)["gross_mo"]
        nw21_mo = nw21[rg] * (313.0 / 12.0)
        nw25_mo = float(r["nwpc_2025_mo_26d_php"])
        proj_rows.append({
            "regn": rg, "region_short": r["region_short"], "pop_w_m": float(r["pop_w_m"]),
            "dls_infl_25_26_pct": round((infl_25_26 - 1.0) * 100.0, 2),
            "dlf_4_2021_mo": round(dlf_21, 2), "dlf_4_2025_mo": round(dlf_25, 2),
            "dlf_4_2026_proj_mo": round(dlf_26, 2),
            "gross_lw_emp_fte_2025_mo": float(r["gross_lw_emp_fte_mo"]),
            "gross_lw_emp_fte_2026_proj_mo": round(lw_26, 2),
            "nwpc_2021_cov_pct": round(nw21_mo / (dlf_21 / fte) * 100.0, 1),
            "nwpc_2025_cov_pct": round(nw25_mo / (dlf_25 / fte) * 100.0, 1),
        })
    df_p = pd.DataFrame(proj_rows)
    atomic_to_csv(df_p, out_dir / "d7_dls_2026_projection.csv", index=False)

    # Hobijn & Lagakos (2005) + Lokshin, Sajaia & Torre (2025) 2026 Household-Specific Cost-of-Living Microsim
    ck_map = [
        ("FOOD", "food"), ("HOUSING_UTIL", "housing_water"), ("HEALTH", "health"),
        ("PASSENGER_TRANS", "transport"), ("EDUCATION", "education"), ("MOBILE_COMM", "communication"),
        ("CLOTHING", "cloth"), ("FURNISHING", "furnishing"),
    ]
    rg_a = hdf["regn_18"].to_numpy(int)
    hh_pi_26 = np.zeros(len(hdf), dtype=float)
    r_mat = np.zeros((len(hdf), len(ck_map)), dtype=float)
    for j, (ck, _) in enumerate(ck_map):
        rm = {rg: _r_col(rg, ck, "ratio_25_26") for rg in REGN_18_ORDER}
        r_mat[:, j] = np.array([rm.get(int(x), 1.04) for x in rg_a], dtype=float)
    hh_pi_26 = (np.sum(S_mat * r_mat, axis=1) - 1.0) * 100.0

    inc = hdf["toinc"].to_numpy(dtype=float)
    dlf = hdf["dlf_yr"].to_numpy(dtype=float)
    srl = hdf["srl_yr"].to_numpy(dtype=float)
    wm = hdf["mem_w"].to_numpy(dtype=float)
    p0_25 = weighted_mean((inc < dlf).astype(float), wm) * 100.0
    p0_26_hhspec = weighted_mean((inc < dlf * (1.0 + hh_pi_26 / 100.0)).astype(float), wm) * 100.0
    unif_pi = weighted_mean(df_p["dls_infl_25_26_pct"], df_p["pop_w_m"])
    p0_26_unif = weighted_mean((inc < dlf * (1.0 + unif_pi / 100.0)).astype(float), wm) * 100.0

    # Jaravel (2021) TRAIN PHP 250k bracket creep (share of formal HHs pushed over PHP 250k nominal threshold)
    creep_rate = weighted_mean(((inc >= 250000.0 / (1.0 + unif_pi / 100.0)) & (inc < 250000.0)).astype(float), wh) * 100.0

    # Post-Sept 28, 2026 Statutory Fare (LTFRB) + CY 2026 Water (MWSS-RO) Shock Scenario
    ltfrb_hike = 0.0
    mwss_hike = 0.0
    lf_p = out_dir / "e1_ltfrb_fare_matrices_2025_2026.csv"
    if lf_p.exists():
        lfd = pd.read_csv(lf_p).set_index("mode")
        w_modes = [("Traditional PUJ", 0.50), ("Modern/Electric PUJ", 0.25), ("PUB City Ordinary", 0.15), ("PUB City Aircon", 0.10)]
        ltfrb_hike = sum(wt * float(lfd.loc[md, "hike_10km_pct"]) / 100.0 for md, wt in w_modes if md in lfd.index)
    mw_p = out_dir / "e1_mwss_ro_water_tariffs_2023_2026.csv"
    if mw_p.exists():
        mwd = pd.read_csv(mw_p)
        b25 = mwd[(mwd["concessionaire"] == "NCR East/West Avg") & (mwd["year"] == 2025)]["bill_15m3_php"]
        b26 = mwd[(mwd["concessionaire"] == "NCR East/West Avg") & (mwd["year"] == 2026)]["bill_15m3_php"]
        if not b25.empty and not b26.empty:
            mwss_hike = float(b26.iloc[0]) / float(b25.iloc[0]) - 1.0
    r_mat_stat = r_mat.copy()
    # Apply LTFRB statutory hike to passenger transport (col 3) & MWSS hike to ~20% water share of housing_util (col 1) in NCR/CLuzon/CALABARZON
    r_mat_stat[:, 3] = np.maximum(r_mat_stat[:, 3], 1.0 + ltfrb_hike)
    is_mwss = np.isin(rg_a, [13, 3, 4])
    r_mat_stat[is_mwss, 1] = np.maximum(r_mat_stat[is_mwss, 1], r_mat_stat[is_mwss, 1] + 0.15 * mwss_hike)
    hh_pi_stat = (np.sum(S_mat * r_mat_stat, axis=1) - 1.0) * 100.0
    p0_26_stat = weighted_mean((inc < dlf * (1.0 + hh_pi_stat / 100.0)).astype(float), wm) * 100.0
    pop_total_k = float(np.sum(wm)) / 1000.0
    extra_k_stat = (p0_26_stat - p0_26_hhspec) / 100.0 * pop_total_k

    # Annualized Dec 2026 Meralco run-rate stress test across Meralco's core franchise
    # (NCR + Bulacan, Cavite, Laguna, Rizal, Lucena City; excluding NEA EC-dominated provinces in R3/R4)
    # using empirical FIES Vol. 2 electricity share of HOUSING_WATER and Jan-Nov 2026 YTD baseline
    # matching PSA OpenSTAT CPI's 11-month 2026 window.
    mer_2026_avg_hike = 0.0
    mer_2026_ytd_hike = 0.0
    mer_dec2026_hike = 0.0
    mer_p = out_dir / "e1_meralco_rates_2022_2026.csv"
    if mer_p.exists():
        mrd = pd.read_csv(mer_p)
        m25_r = mrd.loc[mrd["year"] == 2025, "eff_rate_200kwh_php_kwh"].mean()
        m26_r = mrd.loc[mrd["year"] == 2026, "eff_rate_200kwh_php_kwh"].mean()
        m26_ytd = mrd.loc[(mrd["year"] == 2026) & (mrd["month"] <= 11), "eff_rate_200kwh_php_kwh"].mean()
        d26_s = mrd.loc[mrd["year_month"] == "2026-12", "eff_rate_200kwh_php_kwh"]
        if np.isfinite(m25_r) and m25_r > 0:
            if np.isfinite(m26_r):
                mer_2026_avg_hike = float(m26_r / m25_r - 1.0)
            if np.isfinite(m26_ytd):
                mer_2026_ytd_hike = float(m26_ytd / m25_r - 1.0)
            if not d26_s.empty:
                mer_dec2026_hike = float(d26_s.iloc[0] / m25_r - 1.0)

    # Empirical stratum-level electricity share of HOUSING_WATER (v2_elec_2025_mo * 12 / mean housing_water)
    urb_a = hdf["urb"].to_numpy(int)
    hw_a = hdf["housing_water"].to_numpy(dtype=float)
    elec_share_hw = np.full(len(hdf), 0.21, dtype=float)
    v2_p = out_dir / "d3_vol2_granular_nonfood.csv"
    if v2_p.exists():
        v2d = pd.read_csv(v2_p)
        for _, vr in v2d.iterrows():
            vrg, vub = int(vr["regn"]), int(vr["urb"])
            mk = (rg_a == vrg) & (urb_a == vub)
            if mk.any():
                mean_hw = weighted_mean(hw_a[mk], wh[mk])
                if mean_hw > 0:
                    sh = float(np.clip(float(vr["v2_elec_2025_mo"]) * 12.0 / mean_hw, 0.10, 0.35))
                    elec_share_hw[mk] = sh

    wprov_a = hdf["wprov"].fillna(-1).to_numpy(int)
    is_meralco = (rg_a == 13) | np.isin(wprov_a, [14, 21, 34, 58, 312])
    inc_mer_jump = max(0.0, mer_dec2026_hike - max(0.0, mer_2026_ytd_hike))
    r_mat_mer = r_mat_stat.copy()
    r_mat_mer[is_meralco, 1] = r_mat_stat[is_meralco, 1] + elec_share_hw[is_meralco] * inc_mer_jump
    hh_pi_mer = (np.sum(S_mat * r_mat_mer, axis=1) - 1.0) * 100.0
    p0_26_mer = weighted_mean((inc < dlf * (1.0 + hh_pi_mer / 100.0)).astype(float), wm) * 100.0
    extra_k_mer = (p0_26_mer - p0_26_stat) / 100.0 * pop_total_k

    ineq_rows = []
    r_ratio = inc / np.maximum(dlf, 1.0)
    for grp, m in [
        ("Philippines (All HHs)", np.ones(len(hdf), dtype=bool)),
        ("Below 0.5x DLF (Deep Sub-Dignity)", r_ratio < 0.50),
        ("0.5x-1.0x DLF (Sub-Dignity)", (r_ratio >= 0.50) & (r_ratio < 1.00)),
        ("DLF to SRL (Exposed Middle)", (inc >= dlf) & (inc < srl)),
        ("At/Above SRL (Secure Middle+)", inc >= srl),
        ("Urban", (hdf["urb"] == 1).to_numpy()),
        ("Rural", (hdf["urb"] == 2).to_numpy()),
    ]:
        if m.sum() == 0:
            continue
        p10, p50, p90 = weighted_quantile(hh_pi_26[m], [0.10, 0.50, 0.90], wh[m])
        ineq_rows.append({
            "group": grp, "n_hh": int(m.sum()),
            "mean_hh_infl_25_26_pct": round(weighted_mean(hh_pi_26[m], wh[m]), 2),
            "p10_pct": round(float(p10), 2), "p50_pct": round(float(p50), 2), "p90_pct": round(float(p90), 2),
            "iqr_spread_p90_p10_pp": round(float(p90 - p10), 2),
        })
    atomic_to_csv(pd.DataFrame(ineq_rows), out_dir / "d7_inflation_inequality_by_rung.csv", index=False)

    micro_df = pd.DataFrame([{
        "p0_dlf_2025_base_pct": round(p0_25, 2),
        "p0_dlf_2026_hh_specific_pct": round(p0_26_hhspec, 2),
        "p0_dlf_2026_uniform_cpi_pct": round(p0_26_unif, 2),
        "delta_p0_hh_specific_pp": round(p0_26_hhspec - p0_25, 2),
        "delta_p0_uniform_pp": round(p0_26_unif - p0_25, 2),
        "uniform_dls_infl_25_26_pct": round(unif_pi, 2),
        "train_250k_bracket_creep_hh_pct": round(creep_rate, 2),
        "ltfrb_2026_fare_hike_pct": round(ltfrb_hike * 100.0, 2),
        "mwss_2026_water_hike_pct": round(mwss_hike * 100.0, 2),
        "p0_dlf_2026_statutory_shock_pct": round(p0_26_stat, 2),
        "delta_p0_statutory_vs_base_pp": round(p0_26_stat - p0_25, 2),
        "delta_p0_statutory_extra_over_cpi_pp": round(p0_26_stat - p0_26_hhspec, 2),
        "extra_persons_statutory_shock_k": round(extra_k_stat, 1),
        "meralco_2026_avg_hike_pct": round(mer_2026_avg_hike * 100.0, 2),
        "meralco_dec2026_hike_pct": round(mer_dec2026_hike * 100.0, 2),
        "p0_dlf_2026_dec_meralco_shock_pct": round(p0_26_mer, 2),
        "extra_persons_dec_meralco_k": round(extra_k_mer, 1),
    }])
    atomic_to_csv(micro_df, out_dir / "d7_2026_col_crisis_microsim.csv", index=False)
    print(f"[07] DLS-CPI v2.0 ({len(df_m)} mos) | Reg-weighted 2025->2026={unif_pi:+.2f}% | 2026 HH-specific P0 shock={p0_26_hhspec - p0_25:+.2f} pp (stat. LTFRB+{ltfrb_hike*100:.1f}%/MWSS+{mwss_hike*100:.1f}%={p0_26_stat - p0_25:+.2f} pp; ann. Dec Meralco+{mer_dec2026_hike*100:.1f}% core franchise -> {p0_26_mer:.2f}%, +{extra_k_mer:.1f}k)")



def main() -> None:
    args = parse_cli("Stage 7 (v2.0): Spatial GVF-Bootstrap SAE, Democratic/Plutocratic CPI, 2026 CoL Microsim, MVPF & WDRO.")
    depdev_dir, out_dir = resolve_dirs(args.depdev_dir, args.out_dir)
    with duckdb.connect() as con:
        basket = pd.read_csv(out_dir / "d3_regional_dignified_basket.csv")
        hdf, wdf = _load_fies_lfs_2025_policy(con, depdev_dir, basket)
        _run_fay_herriot_sae(hdf, out_dir)
        _run_monthly_dls_inflation_and_2026(hdf, basket, out_dir)
        run_policy_counterfactuals(hdf, wdf, out_dir)


if __name__ == "__main__":
    main()
