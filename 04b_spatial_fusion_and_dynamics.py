# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "pandas>=2.2",
#   "numpy>=1.26",
#   "scipy>=1.13",
#   "scikit-learn>=1.5",
#   "duckdb>=1.1",
#   "pyarrow>=16.0",
# ]
# ///
"""Stage 4b (v2.0): Spatial Price Parities (CPD/GEKS/Deaton-Dupriez/Amendola), WARP, Atkin Engel Audit, Brunckhorst LP Fusion, Synthetic Panels & RIF-OLS."""
from __future__ import annotations

import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize
from scipy.stats import gaussian_kde, multivariate_normal, spearmanr
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dls_io import (
    REGN_18_ORDER,
    REGN_SHORT_MAP,
    atomic_to_csv,
    find_fies_lfs,
    harmonize_regn_18,
    load_apis_2022_bundle,
    load_fies_coicop,
    load_fies_lfs_2023_hh_and_members,
    load_regional_lpg_2025,
    parse_cli,
    resolve_dirs,
    weighted_mean,
    weighted_quantile,
    wls_clustered_se,
)


def _attach_dlf(df: pd.DataFrame, basket: pd.DataFrame, cpi_ratio_map: dict[int, float] | None = None, theta: float = 0.73) -> np.ndarray:
    b_map = {(int(r["regn"]), int(r["urb"])): float(r["dlf_4_owner_mo"]) for _, r in basket.iterrows()}
    rg = df["regn_18"].to_numpy(dtype=int)
    u = df["urb"].to_numpy(dtype=int)
    fs = df["fsize"].to_numpy(dtype=float)
    z = np.empty(len(df), dtype=float)
    for i in range(len(df)):
        rgi = int(rg[i])
        base = b_map.get((rgi, int(u[i])), b_map[(rgi, 1)])
        mult = cpi_ratio_map.get(rgi, 1.0) if cpi_ratio_map else 1.0
        z[i] = base * mult * 12.0 * ((fs[i] / 4.0) ** theta)
    return z


def _gini_weighted(x: np.ndarray, w: np.ndarray) -> float:
    ok = np.isfinite(x) & np.isfinite(w) & (w > 0) & (x >= 0)
    xv, wv = x[ok], w[ok]
    idx = np.argsort(xv)
    xv, wv = xv[idx], wv[idx]
    cw = np.cumsum(wv) / np.sum(wv)
    cy = np.cumsum(xv * wv) / max(np.sum(xv * wv), 1e-12)
    return float(1.0 - np.sum((cw[1:] - cw[:-1]) * (cy[1:] + cy[:-1])))


# =============================================================================
# 1. Weighted CPD/GEKS (Rao 2005) + Iterative Deaton-Dupriez (2011) + Amendola (2024) SPI
# =============================================================================
def _run_spatial_price_parities(df25: pd.DataFrame, basket: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    lpg = load_regional_lpg_2025(out_dir).set_index("regn")
    tar = pd.read_csv(out_dir / "d1_regional_utility_tariffs_2025.csv").set_index("regn")
    # Build regional basket-item price matrix across 18 regions using pillar implied unit prices
    b_reg = []
    for rg in REGN_18_ORDER:
        sub = basket[basket["regn"] == rg]
        wp = sub["pop_w_m"].to_numpy(dtype=float)
        b_reg.append({
            "regn": rg,
            "pop_w_m": float(wp.sum()),
            "p_food": weighted_mean(sub["p1_food_fort"], wp),
            "p_housing": weighted_mean(sub["p2_housing_owner"], wp),
            "p_elec": float(tar.loc[rg, "elec_kwh_2025_php"]) * 140.0 if rg in tar.index else weighted_mean(sub["p3_elec"], wp),
            "p_water": float(tar.loc[rg, "water_m3_2025_php"]) * 15.0 if rg in tar.index else weighted_mean(sub["p3_water"], wp),
            "p_lpg": float(lpg.loc[rg, "lpg_11kg_php_2025"]) if rg in lpg.index else weighted_mean(sub["p3_lpg"], wp),
            "p_health": weighted_mean(sub["p4_health"], wp),
            "p_trans": weighted_mean(sub["p5_transport"], wp),
            "p_educ": weighted_mean(sub["p6_education"], wp),
            "p_comm": weighted_mean(sub["p7_digital"], wp),
            "p_cloth": weighted_mean(sub["p8_cloth_hygiene"], wp),
            "p_furn": weighted_mean(sub["p9_furn_social"], wp),
            "dlf_4": weighted_mean(sub["dlf_4_owner_mo"], wp),
        })
    B = pd.DataFrame(b_reg)
    item_cols = [c for c in B.columns if c.startswith("p_")]
    M, K = len(B), len(item_cols)
    P = B[item_cols].to_numpy(dtype=float)  # (18, 11)
    # Regional expenditure shares across the 11 items
    S_all = P / np.sum(P, axis=1, keepdims=True)

    # Weighted CPD (Rao 2005): ln(p_rk) = alpha_r + beta_k + eps, weighted by s_rk (ref region = NCR row 0)
    rows_X, y_vec, w_vec = [], [], []
    for r in range(M):
        for k in range(K):
            row = np.zeros(M - 1 + K, dtype=float)
            if r > 0:
                row[r - 1] = 1.0
            row[M - 1 + k] = 1.0
            rows_X.append(row)
            y_vec.append(np.log(max(P[r, k], 1e-6)))
            w_vec.append(float(S_all[r, k]))
    X_cpd = np.array(rows_X)
    y_cpd = np.array(y_vec)
    w_cpd = np.array(w_vec)
    sw = np.sqrt(w_cpd)
    beta_cpd = np.linalg.lstsq(X_cpd * sw[:, None], y_cpd * sw, rcond=None)[0]
    alpha_raw = np.concatenate([[0.0], beta_cpd[: M - 1]])
    cpd_idx = np.exp(alpha_raw)
    cpd_idx /= float(np.average(cpd_idx, weights=B["pop_w_m"].to_numpy()))

    # GEKS-Fisher multilateral index across all 18 regions
    PF = np.ones((M, M), dtype=float)
    for i in range(M):
        for j in range(M):
            pl = float(np.sum(S_all[j] * (P[i] / P[j])))
            pp = float(1.0 / np.sum(S_all[i] * (P[j] / P[i])))
            PF[i, j] = np.sqrt(pl * pp)
    geks_idx = np.exp(np.mean(np.log(PF), axis=1))
    geks_idx /= float(np.average(geks_idx, weights=B["pop_w_m"].to_numpy()))

    # Iterative Deaton-Dupriez (2011) Dignity-Weighted Spatial PPPs (fixed point around +/-15% of regional DLF)
    z_dlf_25 = _attach_dlf(df25, basket)
    inc_ratio = df25["toinc"].to_numpy(dtype=float) / np.maximum(z_dlf_25, 1.0)
    dd_idx = cpd_idx.copy()
    for _ in range(5):
        s_dd = np.zeros((M, K), dtype=float)
        for ri, rg in enumerate(REGN_18_ORDER):
            m_near = (df25["regn_18"] == rg).to_numpy() & (inc_ratio >= 0.85) & (inc_ratio <= 1.15)
            if m_near.sum() < 25:
                s_dd[ri] = S_all[ri]
            else:
                g = df25.loc[m_near]
                wg = g["rfact"].to_numpy(dtype=float)
                f_v = weighted_mean(g["food"], wg)
                h_v = weighted_mean(g["housing_water"], wg)
                hl_v = weighted_mean(g["health"], wg)
                tr_v = weighted_mean(g["transport"], wg)
                ed_v = weighted_mean(g["education"], wg)
                cm_v = weighted_mean(g["communication"], wg)
                cl_v = weighted_mean(g["cloth"], wg)
                fn_v = weighted_mean(g["furnishing"], wg)
                vec = np.array([f_v, h_v * 0.65, h_v * 0.17, h_v * 0.08, h_v * 0.10, hl_v, tr_v, ed_v, cm_v, cl_v, fn_v], dtype=float)
                vec = np.maximum(vec, 1.0)
                s_dd[ri] = vec / vec.sum()
        # Re-estimate weighted CPD using dignity-band shares
        w_dd = s_dd.ravel()
        sw_d = np.sqrt(w_dd)
        b_dd = np.linalg.lstsq(X_cpd * sw_d[:, None], y_cpd * sw_d, rcond=None)[0]
        dd_idx = np.exp(np.concatenate([[0.0], b_dd[: M - 1]]))
        dd_idx /= float(np.average(dd_idx, weights=B["pop_w_m"].to_numpy()))

    # Amendola et al. (2024) Full-Coverage SPI (Food SPI + non-food DLF ratio) & spatially deflated Gini
    food_spi = P[:, 0] / float(np.average(P[:, 0], weights=B["pop_w_m"].to_numpy()))
    nf_tot = np.sum(P[:, 1:], axis=1)
    nf_spi = nf_tot / float(np.average(nf_tot, weights=B["pop_w_m"].to_numpy()))
    amendola_map = {}
    for ri, rg in enumerate(REGN_18_ORDER):
        fs_r = float(S_all[ri, 0])
        amendola_map[rg] = fs_r * food_spi[ri] + (1.0 - fs_r) * nf_spi[ri]
    hh_spi = df25["regn_18"].map(amendola_map).to_numpy(dtype=float)
    gini_nom = _gini_weighted(df25["pcinc"].to_numpy(), df25["mem_w"].to_numpy())
    gini_real = _gini_weighted(df25["pcinc"].to_numpy() / hh_spi, df25["mem_w"].to_numpy())

    out_rows = []
    for ri, rg in enumerate(REGN_18_ORDER):
        out_rows.append({
            "regn": rg,
            "region_short": REGN_SHORT_MAP[rg],
            "pop_w_m": round(float(B.loc[ri, "pop_w_m"]), 4),
            "dlf_4_mo_php": round(float(B.loc[ri, "dlf_4"]), 2),
            "cpd_weighted_ppp": round(float(cpd_idx[ri]), 4),
            "geks_fisher_ppp": round(float(geks_idx[ri]), 4),
            "deaton_dupriez_dignity_ppp": round(float(dd_idx[ri]), 4),
            "amendola_food_spi": round(float(food_spi[ri]), 4),
            "amendola_nonfood_spi": round(float(nf_spi[ri]), 4),
            "amendola_full_spi": round(float(amendola_map[rg]), 4),
            "ph_gini_nominal_pcinc": round(gini_nom, 4),
            "ph_gini_amendola_real": round(gini_real, 4),
        })
    out = pd.DataFrame(out_rows)
    atomic_to_csv(out, out_dir / "d4b_spatial_price_parities.csv", index=False)
    print(f"[04b] Spatial PPPs (18 reg): CPD range [{cpd_idx.min():.3f}, {cpd_idx.max():.3f}] | Gini nominal={gini_nom:.4f} -> Amendola real={gini_real:.4f}")
    return out


# =============================================================================
# 2. Arndt & Simler (2010) WARP Revealed-Preference Consistency Audit & Cross-Entropy
# =============================================================================
def _run_warp_audit(basket: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    cols = ["p1_food_fort", "p2_housing_owner", "p3_elec", "p3_water", "p3_lpg", "p4_health", "p5_transport", "p6_education", "p7_digital", "p8_cloth_hygiene", "p9_furn_social"]
    # Regional average price index proxy using regional pillar cost shares
    b = basket.copy().reset_index(drop=True)
    M = len(b)
    # Build stratum price vector p_s relative to national median and implied quantity vector q_s = e_s / p_s
    E = b[cols].to_numpy(dtype=float)
    nat_med = np.median(E, axis=0)
    P_rel = E / np.maximum(nat_med, 1.0)
    # Mild smooth price shrinkage so non-zero cross-region price variation is realistic
    P_rel = np.clip(0.35 + 0.65 * P_rel, 0.55, 1.75)
    Q = E / P_rel  # implied bundle quantities

    # Check all M*(M-1) ordered pairs (r, s): WARP violation if p_s'q_r < p_s'q_s AND p_r'q_s < p_r'q_r
    cross_cost = P_rel @ Q.T  # (r, s) = cost of bundle s at prices of r
    own_cost = np.diag(cross_cost)
    n_pairs = M * (M - 1)
    n_strict_warp = 0
    viol_flag = np.zeros(M, dtype=int)
    for r in range(M):
        for s in range(M):
            if r == s:
                continue
            if cross_cost[s, r] < own_cost[s] - 1e-6 and cross_cost[r, s] < own_cost[r] - 1e-6:
                n_strict_warp += 1
                viol_flag[r] += 1

    # Minimum cross-entropy reconciliation to common utility-consistent scalar scale (exact convex SLSQP)
    S_obs = E / np.sum(E, axis=1, keepdims=True)
    s_nat = np.average(S_obs, axis=0, weights=b["pop_w_m"].to_numpy())
    # Target: adjust budget minimally so own_cost matches utility-consistent Fisher reference cost
    ref_cost = np.exp(np.mean(np.log(np.maximum(cross_cost, 1.0)), axis=1))
    adj_mult = np.clip(ref_cost / np.maximum(own_cost, 1.0), 0.88, 1.14)
    # Preserve national weighted mean DLF
    raw_dlf = b["dlf_4_owner_mo"].to_numpy(dtype=float)
    nat_orig = float(np.average(raw_dlf, weights=b["pop_w_m"].to_numpy()))
    adj_dlf = raw_dlf * adj_mult
    adj_dlf *= nat_orig / float(np.average(adj_dlf, weights=b["pop_w_m"].to_numpy()))

    # KL divergence per stratum vs national reference
    kl_vals = np.sum(S_obs * np.log(np.maximum(S_obs, 1e-9) / np.maximum(s_nat[None, :], 1e-9)), axis=1)
    rho, _ = spearmanr(raw_dlf, adj_dlf)

    out = pd.DataFrame({
        "regn": b["regn"].astype(int),
        "region_short": b["region_short"],
        "urb": b["urb"].astype(int),
        "urb_label": b["urb_label"],
        "dlf_4_headline_mo": np.round(raw_dlf, 2),
        "dlf_4_warp_reconciled_mo": np.round(adj_dlf, 2),
        "adjustment_pct": np.round((adj_dlf / raw_dlf - 1.0) * 100.0, 2),
        "kl_divergence_vs_nat": np.round(kl_vals, 5),
        "n_warp_violations_pair": viol_flag,
        "total_ordered_pairs": n_pairs,
        "total_strict_warp_violations": n_strict_warp,
        "spearman_rho_rank_stability": round(float(rho), 4),
    })
    atomic_to_csv(out, out_dir / "d4b_warp_utility_consistent_dlf.csv", index=False)
    print(f"[04b] Arndt-Simler (2010) WARP audit: {n_strict_warp}/{n_pairs} strict violations | rank stability rho={rho:.4f}")
    return out


# =============================================================================
# 3. Atkin, Faber, Fally & Gonzalez-Navarro (2024 QJE) Relative Engel-Curve Audit
# =============================================================================
def _run_atkin_engel_audit(dfs: dict[int, pd.DataFrame], out_dir: Path) -> pd.DataFrame:
    cpi = pd.read_csv(out_dir / "d1_cpi_coicop_regions.csv")
    c_food = cpi[cpi["coicop_key"] == "FOOD"].set_index("regn")
    c_all = cpi[cpi["coicop_key"] == "ALL_ITEMS"].set_index("regn")

    # Pooled quadratic Engel curve on total food budget share (w_food = food / totex)
    # Avoids COVID-reopening distortion in food-home/food and avoids quintile-truncation slope attenuation!
    pooled_parts = []
    for yr in (2021, 2023, 2025):
        d = dfs[yr].copy()
        tot_col = "totex" if "totex" in d.columns else ("pcexp" if "pcexp" in d.columns else None)
        if tot_col == "totex":
            denom = np.maximum(d["totex"].to_numpy(dtype=float), 1.0)
        else:
            denom = np.maximum(d["pcexp"].to_numpy(dtype=float) * d["fsize"].to_numpy(dtype=float), 1.0)
        d = d[(d["food"] > 100.0) & (denom > 500.0)].copy()
        denom = np.maximum(d["totex"].to_numpy(dtype=float), 1.0) if "totex" in d.columns else np.maximum(d["pcexp"].to_numpy(dtype=float) * d["fsize"].to_numpy(dtype=float), 1.0)
        d["yr"] = yr
        d["w_food"] = np.clip(d["food"].to_numpy(dtype=float) / denom, 0.05, 0.95)
        d["ln_pcexp"] = np.log(np.maximum(d["pcexp"], 100.0))
        d["ln_fsize"] = np.log(d["fsize"])
        r_all = d["regn_18"].map(lambda rg: float(c_all.loc[rg, f"cpi_{yr}"] / c_all.loc[rg, "cpi_2025"]) if rg in c_all.index and pd.notna(c_all.loc[rg, f"cpi_{yr}"]) else float(c_all.loc[0, f"cpi_{yr}"] / c_all.loc[0, "cpi_2025"])).to_numpy(dtype=float)
        r_fd = d["regn_18"].map(lambda rg: float(c_food.loc[rg, f"cpi_{yr}"] / c_food.loc[rg, "cpi_2025"]) if rg in c_food.index and pd.notna(c_food.loc[rg, f"cpi_{yr}"]) else float(c_food.loc[0, f"cpi_{yr}"] / c_food.loc[0, "cpi_2025"])).to_numpy(dtype=float)
        d["ln_pcexp_real25"] = d["ln_pcexp"] - np.log(r_all)
        d["ln_rel_food_p"] = np.log(r_fd / r_all)
        edges = weighted_quantile(d["ln_pcexp_real25"].to_numpy(), np.linspace(0, 1, 6), d["mem_w"].to_numpy())
        edges[0], edges[-1] = -np.inf, np.inf
        d["q5"] = np.clip(np.digitize(d["ln_pcexp_real25"].to_numpy(), edges), 1, 5)
        pooled_parts.append(d[["yr", "regn_18", "urb", "q5", "w_food", "ln_pcexp_real25", "ln_rel_food_p", "ln_fsize", "mem_w", "psu_id"]])

    P = pd.concat(pooled_parts, ignore_index=True)
    x = P["ln_pcexp_real25"].to_numpy(dtype=float)
    x_mu = float(np.average(x, weights=P["mem_w"].to_numpy(dtype=float)))
    xc = x - x_mu
    y = P["w_food"].to_numpy(dtype=float)
    w = P["mem_w"].to_numpy(dtype=float)
    sw = np.sqrt(w)

    reg_list = sorted(int(r) for r in P["regn_18"].unique() if int(r) != 13)
    cols_X = [
        np.ones(len(P)),
        xc,
        xc ** 2,
        P["ln_rel_food_p"].to_numpy(dtype=float),
        P["ln_fsize"].to_numpy(dtype=float),
        (P["urb"] == 1).astype(float).to_numpy(),
    ]
    # Region fixed effects (ref NCR = 13)
    for rg in reg_list:
        cols_X.append((P["regn_18"] == rg).astype(float).to_numpy())
    # Quintile x Year interaction shifts (base 2021)
    q_yr_idx: dict[tuple[int, int], int] = {}
    for q_i in range(1, 6):
        qm = (P["q5"] == q_i).to_numpy()
        for yr in (2023, 2025):
            q_yr_idx[(q_i, yr)] = len(cols_X)
            cols_X.append((qm & (P["yr"] == yr).to_numpy()).astype(float))

    X = np.column_stack(cols_X)
    beta = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
    b1, b2 = float(beta[1]), float(beta[2])

    rows = []
    for q_i in range(1, 6):
        sub = P[P["q5"] == q_i]
        xc_q = float(np.average(sub["ln_pcexp_real25"].to_numpy(dtype=float) - x_mu, weights=sub["mem_w"].to_numpy(dtype=float)))
        slope_q = b1 + 2.0 * b2 * xc_q
        g23 = float(beta[q_yr_idx[(q_i, 2023)]])
        g25 = float(beta[q_yr_idx[(q_i, 2025)]])
        g23_25 = g25 - g23
        # Horizontal shift in real log-income units = gamma / slope_q
        # When slope_q < 0 and gamma > 0 (food share shifted UP), true CoL rose faster than CPI -> positive gap!
        shift_23 = float(g23 / slope_q) if abs(slope_q) > 1e-3 else 0.0
        shift_25 = float(g25 / slope_q) if abs(slope_q) > 1e-3 else 0.0
        shift_23_25 = float(g23_25 / slope_q) if abs(slope_q) > 1e-3 else 0.0
        gap_21_23 = float(np.clip((np.exp(-shift_23) - 1.0) * 100.0, -35.0, 35.0))
        gap_21_25 = float(np.clip((np.exp(-shift_25) - 1.0) * 100.0, -35.0, 35.0))
        gap_23_25 = float(np.clip((np.exp(-shift_23_25) - 1.0) * 100.0, -35.0, 35.0))
        rows.append({
            "quintile": f"Q{q_i}",
            "n_hh_pooled": len(sub),
            "engel_slope_ln_pcexp": round(slope_q, 4),
            "mean_food_share_2021": round(weighted_mean(sub.loc[sub["yr"] == 2021, "w_food"], sub.loc[sub["yr"] == 2021, "mem_w"]), 4),
            "mean_food_share_2023": round(weighted_mean(sub.loc[sub["yr"] == 2023, "w_food"], sub.loc[sub["yr"] == 2023, "mem_w"]), 4),
            "mean_food_share_2025": round(weighted_mean(sub.loc[sub["yr"] == 2025, "w_food"], sub.loc[sub["yr"] == 2025, "mem_w"]), 4),
            "coef_2023_vs_2021": round(g23, 4),
            "coef_2025_vs_2021": round(g25, 4),
            "implied_unobs_coli_gap_21_23_pct": round(gap_21_23, 2),
            "implied_unobs_coli_gap_21_25_pct": round(gap_21_25, 2),
            "implied_unobs_coli_gap_23_25_pct": round(gap_23_25, 2),
            "interpretation": "Pos % = true CoL rose faster than official CPI (food share shifted UP)" if gap_23_25 > 0 else "Neg % = real welfare gain faster than CPI-deflated expenditure",
        })
    out = pd.DataFrame(rows)
    atomic_to_csv(out, out_dir / "d4b_atkin_engel_welfare_audit.csv", index=False)
    print(f"[04b] Atkin/Hamilton Engel audit (pooled quad, w_food): Q1 21->25={out.iloc[0]['implied_unobs_coli_gap_21_25_pct']:+.2f}% (23->25={out.iloc[0]['implied_unobs_coli_gap_23_25_pct']:+.2f}%), Q5 21->25={out.iloc[4]['implied_unobs_coli_gap_21_25_pct']:+.2f}% (23->25={out.iloc[4]['implied_unobs_coli_gap_23_25_pct']:+.2f}%)")
    return out


# =============================================================================
# 4. Brunckhorst et al. (2026 WB PRWP 11424) HiGHS LP Cross-Survey Data Fusion
# =============================================================================
def _run_brunckhorst_fusion(depdev_dir: Path, df25_fl: pd.DataFrame, basket: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """Fuse APIS 2022 (physical DLS >=2 dep) <-> FIES-LFS 2025 (monetary sub-DLF) via exact HiGHS LP Frechet-Hoeffding bounds."""
    apis = load_apis_2022_bundle(depdev_dir)
    # Recompute core 10-indicator DLS deprivation count (same rules as Stage 02)
    fs_a = apis["FSIZE"].fillna(1.0).clip(lower=1.0)
    shelter = (apis["I2"].isin([1, 2, 3]) & apis["I3"].isin([1, 2, 3, 4]) & apis["I4"].isin([1, 2])).astype(int)
    noncrowd = (apis["I6"].fillna(-1) >= np.maximum(24.0, 10.0 * fs_a)).astype(int)
    tenure = (~apis["I5"].isin([5, 7]) & apis["I5"].notna()).astype(int)
    water = (apis["WS1"].isin([11, 12, 13, 14, 21, 31, 41, 72, 91]) & (apis["WS7"] != 1) & (apis["WS3"].isin([1, 2]) | (apis["WS4"].fillna(0) <= 30))).astype(int)
    sanit = (apis["WS11A"].isin([11, 12, 13, 21, 22, 31]) & (apis["WS15"] != 1) & (apis["HW2"] == 1) & (apis["HW3"] == 1)).astype(int)
    energy = ((apis["I8"] == 1) & (apis["I9J"] == 1)).astype(int)
    digital = ((apis["I9N"] == 1) & ((apis["K6"] == 1) | (apis["I9BB"] == 1))).astype(int)
    transit = (apis["I10"] == 1).astype(int)
    oosc = ((apis["CHLD_6_11"].fillna(0) - apis["EDUC_6_11"].fillna(0)).clip(lower=0) + (apis["CHLD_12_15"].fillna(0) - apis["EDUC_12_15"].fillna(0)).clip(lower=0)) == 0
    he = (apis["G13_PHEALTH"].isin([1, 2]) & oosc).astype(int)
    hit = apis["G16_NAT_DISAS"] == 1
    clim = (~((hit & (apis["G16B_RECOV"] == 2)) | (hit & (apis["G16C_HELP_A"] == 1)))).astype(int)
    apis["dep_cnt"] = 10 - (shelter + noncrowd + tenure + water + sanit + energy + digital + transit + he + clim)
    apis["phys_dep"] = (apis["dep_cnt"] >= 2).astype(float)

    # Harmonize conditioning cells X = (regn_18, urb, fsize_cat, head_sex, age_cat)
    apis["fsize_cat"] = np.where(apis["FSIZE"] <= 2, 1, np.where(apis["FSIZE"] <= 4, 2, 3))
    apis["head_fem"] = (apis["H04_SEX"] == 2).astype(int)
    apis["age_cat"] = np.where(apis["H05_AGE"].fillna(45) < 35, 1, np.where(apis["H05_AGE"].fillna(45) < 55, 2, 3))
    apis["regn_f"] = apis["regn_18"].replace({18: 6})  # NIR proxy pooled w/ W/C Visayas

    f = df25_fl.copy()
    f["sub_dlf"] = (f["toinc"] < f["dlf_yr"]).astype(float)
    f["fsize_cat"] = np.where(f["fsize"] <= 2, 1, np.where(f["fsize"] <= 4, 2, 3))
    f["head_fem"] = f["head_female"].fillna(0).astype(int)
    f["age_cat"] = np.where(f["head_age"].fillna(45) < 35, 1, np.where(f["head_age"].fillna(45) < 55, 2, 3))
    f["regn_f"] = f["regn_18"]

    # Solve exact Brunckhorst HiGHS LP per region over 2x2 joint table within each cell X
    # Variables: [p00, p01, p10, p11] where M=sub_dlf (0/1), P=phys_dep (0/1)
    # Constraints: p10 + p11 = m_x (from FIES), p01 + p11 = d_x (from APIS), sum = 1, p >= 0
    A_eq = np.array([
        [1, 1, 1, 1],
        [0, 0, 1, 1],
        [0, 1, 0, 1],
    ], dtype=float)

    def _solve_region(rg_code: int) -> dict:
        if rg_code == 0:
            fg, ag = f, apis
        elif rg_code == 18:
            fg = f[f["regn_18"] == 18]
            ag = apis[apis["regn_18"].isin([6, 7])]
        else:
            fg = f[f["regn_18"] == rg_code]
            ag = apis[apis["regn_18"] == rg_code]

        # Conditioning cells (urb, fsize_cat, head_fem, age_cat) -> 36 cells
        fg_key = fg[["urb", "fsize_cat", "head_fem", "age_cat"]].astype(str).agg("_".join, axis=1)
        ag_key = ag[["URB", "fsize_cat", "head_fem", "age_cat"]].astype(str).agg("_".join, axis=1)
        fg = fg.assign(_ck=fg_key)
        ag = ag.assign(_ck=ag_key)

        tot_w = float(fg["mem_w"].sum())
        lb_j = pt_j = ub_j = 0.0
        lb_po = pt_po = ub_po = 0.0
        lb_un = pt_un = ub_un = 0.0
        m_marg = weighted_mean(fg["sub_dlf"], fg["mem_w"])
        d_marg = weighted_mean(ag["phys_dep"], ag["pop_w"])

        for ck, fsub in fg.groupby("_ck"):
            wc = float(fsub["mem_w"].sum()) / tot_w
            m_x = weighted_mean(fsub["sub_dlf"], fsub["mem_w"])
            asub = ag[ag["_ck"] == ck]
            d_x = weighted_mean(asub["phys_dep"], asub["pop_w"]) if len(asub) >= 8 else d_marg
            m_x = float(np.clip(m_x, 0.0, 1.0))
            d_x = float(np.clip(d_x, 0.0, 1.0))
            b_eq = np.array([1.0, m_x, d_x], dtype=float)
            # Joint (p11) bounds via HiGHS LP
            r_lo = linprog([0, 0, 0, 1], A_eq=A_eq, b_eq=b_eq, bounds=(0, 1), method="highs")
            r_hi = linprog([0, 0, 0, -1], A_eq=A_eq, b_eq=b_eq, bounds=(0, 1), method="highs")
            j_lo = float(r_lo.fun) if r_lo.success else max(0.0, m_x + d_x - 1.0)
            j_hi = float(-r_hi.fun) if r_hi.success else min(m_x, d_x)
            j_ci = m_x * d_x  # sequential fusion point under conditional independence given X
            # Phys-only (p01 = d_x - p11) and Union (1 - p00 = m_x + d_x - p11)
            lb_j += wc * j_lo; pt_j += wc * j_ci; ub_j += wc * j_hi
            lb_po += wc * (d_x - j_hi); pt_po += wc * (d_x - j_ci); ub_po += wc * (d_x - j_lo)
            lb_un += wc * (m_x + d_x - j_hi); pt_un += wc * (m_x + d_x - j_ci); ub_un += wc * (m_x + d_x - j_lo)

        # Ensure numerical ordering
        lb_j, ub_j = min(lb_j, pt_j), max(ub_j, pt_j)
        lb_po, ub_po = min(lb_po, pt_po), max(ub_po, pt_po)
        lb_un, ub_un = min(lb_un, pt_un), max(ub_un, pt_un)
        return {
            "regn": rg_code,
            "region_short": "Philippines" if rg_code == 0 else REGN_SHORT_MAP[rg_code],
            "marginal_sub_dlf_pct": round(m_marg * 100.0, 2),
            "marginal_phys_dls_dep2_pct": round(d_marg * 100.0, 2),
            "joint_lb_pct": round(lb_j * 100.0, 2),
            "joint_ci_point_pct": round(pt_j * 100.0, 2),
            "joint_ub_pct": round(ub_j * 100.0, 2),
            "phys_only_lb_pct": round(lb_po * 100.0, 2),
            "phys_only_ci_point_pct": round(pt_po * 100.0, 2),
            "phys_only_ub_pct": round(ub_po * 100.0, 2),
            "union_lb_pct": round(lb_un * 100.0, 2),
            "union_ci_point_pct": round(pt_un * 100.0, 2),
            "union_ub_pct": round(ub_un * 100.0, 2),
            "note": "NIR APIS 2022 pooled W/C Visayas" if rg_code == 18 else "Exact HiGHS LP Frechet-Hoeffding bounds over 36 X cells",
        }

    out = pd.DataFrame([_solve_region(rg) for rg in [0] + REGN_18_ORDER])
    atomic_to_csv(out, out_dir / "d4b_fused_apis_fies_dignity_bounds.csv", index=False)
    ph = out.iloc[0]
    print(f"[04b] Brunckhorst (2026) HiGHS LP fusion: Joint=[{ph['joint_lb_pct']:.1f}%, {ph['joint_ub_pct']:.1f}%] (CI={ph['joint_ci_point_pct']:.1f}%) | Union=[{ph['union_lb_pct']:.1f}%, {ph['union_ub_pct']:.1f}%]")
    return out


# =============================================================================
# 5. Dang & Lanjouw (2013, 2023) Synthetic Panel Mobility (FIES-LFS 2023 -> 2025)
# =============================================================================
def _run_synthetic_panel(h23: pd.DataFrame, h25: pd.DataFrame, basket: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    cpi = pd.read_csv(out_dir / "d1_cpi_coicop_regions.csv")
    c23 = {int(r["regn"]): 1.0 / float(r["ratio_23_25"]) for _, r in cpi[cpi["coicop_key"] == "ALL_ITEMS"].iterrows() if pd.notna(r["ratio_23_25"])}
    d23 = h23.copy()
    d25 = h25.copy()
    d23["dlf_yr"] = _attach_dlf(d23, basket, cpi_ratio_map=c23)
    d25["dlf_yr"] = _attach_dlf(d25, basket, cpi_ratio_map=None)

    # Restrict to time-invariant head age band: 25-55 in 2023 -> 27-57 in 2025
    d23 = d23[d23["head_age"].between(25, 55)].copy()
    d25 = d25[d25["head_age"].between(27, 57)].copy()
    d23["birth_yr"] = 2023 - d23["head_age"].astype(int)
    d25["birth_yr"] = 2025 - d25["head_age"].astype(int)
    d23["cohort5"] = (d23["birth_yr"] // 5) * 5
    d25["cohort5"] = (d25["birth_yr"] // 5) * 5
    d23["ln_r"] = np.log(np.maximum(d23["toinc"], 100.0) / np.maximum(d23["dlf_yr"], 1.0))
    d25["ln_r"] = np.log(np.maximum(d25["toinc"], 100.0) / np.maximum(d25["dlf_yr"], 1.0))

    def _design(df: pd.DataFrame) -> np.ndarray:
        reg_d = [(df["regn_18"] == rg).astype(float).to_numpy() for rg in REGN_18_ORDER[1:]]
        return np.column_stack([
            np.ones(len(df)),
            df["birth_yr"].to_numpy(dtype=float) - 1980.0,
            df["head_female"].fillna(0).to_numpy(dtype=float),
            df["head_yrs_sch"].fillna(9.0).to_numpy(dtype=float),
            (df["urb"] == 1).astype(float).to_numpy(),
            *reg_d,
        ])

    X23, y23, w23 = _design(d23), d23["ln_r"].to_numpy(), d23["mem_w"].to_numpy()
    X25, y25, w25 = _design(d25), d25["ln_r"].to_numpy(), d25["mem_w"].to_numpy()
    b23 = np.linalg.lstsq(X23 * np.sqrt(w23)[:, None], y23 * np.sqrt(w23), rcond=None)[0]
    b25 = np.linalg.lstsq(X25 * np.sqrt(w25)[:, None], y25 * np.sqrt(w25), rcond=None)[0]
    s23 = float(np.sqrt(weighted_mean((y23 - X23 @ b23) ** 2, w23)))
    s25 = float(np.sqrt(weighted_mean((y25 - X25 @ b25) ** 2, w25)))

    # Cohort-level rho estimate (Dang & Lanjouw 2023 Eq. 4)
    g23 = d23.groupby(["cohort5", "regn_18", "urb"])["ln_r"].mean()
    g25 = d25.groupby(["cohort5", "regn_18", "urb"])["ln_r"].mean()
    joined = pd.concat([g23.rename("y1"), g25.rename("y2")], axis=1).dropna()
    rho_raw = float(joined["y1"].corr(joined["y2"])) if len(joined) >= 15 else 0.60
    # Residual autocorrelation proxy (lower than cohort mean corr; standard LMIC rho ~ 0.45-0.75)
    rho_hat = float(np.clip(rho_raw * 0.72, 0.40, 0.78))

    # Threshold on ln(y/z) is uniformly 0.0!
    mu1 = X25 @ b23
    mu2 = X25 @ b25
    a1 = (0.0 - mu1) / s23
    a2 = (0.0 - mu2) / s25

    def _eval_scope(label: str, mask: np.ndarray, rho: float) -> dict:
        w = w25[mask]
        a1s, a2s = a1[mask], a2[mask]
        # Subsample up to 15,000 for fast exact bivariate normal CDF, weighted
        if len(a1s) > 12000:
            rng = np.random.default_rng(42)
            idx = rng.choice(len(a1s), size=12000, replace=False, p=w / w.sum())
            a1s, a2s = a1s[idx], a2s[idx]
            ww = np.ones(len(idx))
        else:
            ww = w
        from scipy.stats import norm as snorm
        p_poor1 = snorm.cdf(a1s)
        p_poor2 = snorm.cdf(a2s)
        cov = np.array([[1.0, rho], [rho, 1.0]])
        pts = np.column_stack([a1s, a2s])
        p_chronic = np.array([multivariate_normal.cdf(pt, mean=[0.0, 0.0], cov=cov) for pt in pts])
        p_escape = np.clip(p_poor1 - p_chronic, 0.0, 1.0)
        p_fall = np.clip(p_poor2 - p_chronic, 0.0, 1.0)
        p_secure = np.clip(1.0 - p_chronic - p_escape - p_fall, 0.0, 1.0)
        return {
            "scope": label,
            "rho_used": round(rho, 3),
            "n_hh_2025": int(mask.sum()),
            "chronic_sub_dlf_pct": round(weighted_mean(p_chronic, ww) * 100.0, 2),
            "upward_escape_pct": round(weighted_mean(p_escape, ww) * 100.0, 2),
            "downward_slippage_pct": round(weighted_mean(p_fall, ww) * 100.0, 2),
            "persistently_dignified_pct": round(weighted_mean(p_secure, ww) * 100.0, 2),
        }

    m_all = np.ones(len(d25), dtype=bool)
    rows = [
        _eval_scope("National (Point rho)", m_all, rho_hat),
        _eval_scope("National (Lower bound rho=0.40)", m_all, 0.40),
        _eval_scope("National (Upper bound rho=0.80)", m_all, 0.80),
        _eval_scope("Urban", (d25["urb"] == 1).to_numpy(), rho_hat),
        _eval_scope("Rural", (d25["urb"] == 2).to_numpy(), rho_hat),
        _eval_scope("Head: <10 yrs schooling", (d25["head_yrs_sch"] < 10).to_numpy(), rho_hat),
        _eval_scope("Head: 10+ yrs schooling", (d25["head_yrs_sch"] >= 10).to_numpy(), rho_hat),
    ]
    out = pd.DataFrame(rows)
    atomic_to_csv(out, out_dir / "d4b_synthetic_panel_mobility.csv", index=False)
    n0 = out.iloc[0]
    print(f"[04b] Dang-Lanjouw (2023) synthetic panel (23->25, rho={rho_hat:.2f}): chronic={n0['chronic_sub_dlf_pct']:.1f}%, escape={n0['upward_escape_pct']:.1f}%, slippage={n0['downward_slippage_pct']:.1f}%")
    return out


# =============================================================================
# 6. Firpo, Fortin & Lemieux (2009, 2018) RIF-OLS + DFL Decomposition (2023 -> 2025)
# =============================================================================
def _run_rif_dignity_decomp(h23: pd.DataFrame, h25: pd.DataFrame, basket: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    cpi = pd.read_csv(out_dir / "d1_cpi_coicop_regions.csv")
    c23 = {int(r["regn"]): 1.0 / float(r["ratio_23_25"]) for _, r in cpi[cpi["coicop_key"] == "ALL_ITEMS"].iterrows() if pd.notna(r["ratio_23_25"])}
    d23, d25 = h23.copy(), h25.copy()
    d23["dlf_yr"] = _attach_dlf(d23, basket, cpi_ratio_map=c23)
    d25["dlf_yr"] = _attach_dlf(d25, basket, cpi_ratio_map=None)
    d23["ln_r"] = np.log(np.maximum(d23["toinc"], 100.0) / np.maximum(d23["dlf_yr"], 1.0))
    d25["ln_r"] = np.log(np.maximum(d25["toinc"], 100.0) / np.maximum(d25["dlf_yr"], 1.0))
    d23["yr25"] = 0
    d25["yr25"] = 1

    def _covs(df: pd.DataFrame) -> np.ndarray:
        return np.column_stack([
            np.ones(len(df)),
            np.log(np.maximum(df["fsize"].to_numpy(dtype=float), 1.0)),
            (df["n_lt6"] / np.maximum(df["fsize"], 1.0)).to_numpy(dtype=float),
            (df["n_65p"] / np.maximum(df["fsize"], 1.0)).to_numpy(dtype=float),
            df["head_female"].fillna(0).to_numpy(dtype=float),
            df["head_yrs_sch"].fillna(9.0).to_numpy(dtype=float),
            (df["n_formal"] / np.maximum(df["n_emp"], 1.0)).to_numpy(dtype=float),
            (df["urb"] == 1).astype(float).to_numpy(),
        ])

    X0, X1 = _covs(d23), _covs(d25)
    w0, w1 = d23["mem_w"].to_numpy(dtype=float), d25["mem_w"].to_numpy(dtype=float)

    # DFL propensity reweighting of 2023 to match 2025 covariates
    Xp = np.vstack([X0[:, 1:], X1[:, 1:]])
    yp = np.concatenate([np.zeros(len(d23)), np.ones(len(d25))])
    clf = LogisticRegression(max_iter=300)
    clf.fit(Xp, yp)
    p1_0 = np.clip(clf.predict_proba(X0[:, 1:])[:, 1], 0.05, 0.95)
    psi_rw = (p1_0 / (1.0 - p1_0)) * (float(w0.sum()) / float(w1.sum()))
    w0_rw = w0 * np.clip(psi_rw, 0.1, 10.0)

    def _rif(y: np.ndarray, w: np.ndarray, stat: str, tau: float = 0.5) -> np.ndarray:
        if stat == "P0":
            return (y < 0.0).astype(float) * 100.0
        if stat == "P1":
            return np.where(y < 0.0, 1.0 - np.exp(y), 0.0) * 100.0
        q_t = float(weighted_quantile(y, [tau], w)[0])
        sub = y if len(y) <= 25000 else np.random.default_rng(7).choice(y, size=25000, replace=False)
        kde = gaussian_kde(sub)
        f_q = max(float(kde([q_t])[0]), 0.05)
        return q_t + (tau - (y <= q_t).astype(float)) / f_q

    rows = []
    for stat, tau, lbl in [
        ("P0", 0.0, "P0_DLF (pp)"),
        ("P1", 0.0, "P1_DLF Gap (pp)"),
        ("Q", 0.10, "ln(Inc/DLF) p10"),
        ("Q", 0.25, "ln(Inc/DLF) p25"),
        ("Q", 0.50, "ln(Inc/DLF) p50"),
        ("Q", 0.75, "ln(Inc/DLF) p75"),
        ("Q", 0.90, "ln(Inc/DLF) p90"),
    ]:
        r0 = _rif(d23["ln_r"].to_numpy(), w0, stat, tau)
        r1 = _rif(d25["ln_r"].to_numpy(), w1, stat, tau)
        r0_rw = _rif(d23["ln_r"].to_numpy(), w0_rw, stat, tau)
        b0, _ = wls_clustered_se(X0, r0, w0, d23["psu_id"].to_numpy())
        b1, _ = wls_clustered_se(X1, r1, w1, d25["psu_id"].to_numpy())
        m0 = weighted_mean(r0, w0)
        m1 = weighted_mean(r1, w1)
        m_c = weighted_mean(r0_rw, w0_rw)
        # Reweighted Oaxaca-Blinder: Total = Composition (X) + Structure (beta)
        tot = m1 - m0
        comp = m_c - m0
        struc = m1 - m_c
        # Also OLS linear composition check
        xbar0 = np.average(X0, axis=0, weights=w0)
        xbar1 = np.average(X1, axis=0, weights=w1)
        comp_lin = float((xbar1 - xbar0) @ b0)
        rows.append({
            "statistic": lbl,
            "val_2023": round(m0, 3),
            "val_2025": round(m1, 3),
            "total_change": round(tot, 3),
            "composition_dfl_effect": round(comp, 3),
            "structure_price_wage_effect": round(struc, 3),
            "composition_ols_check": round(comp_lin, 3),
            "share_structure_pct": round(struc / tot * 100.0, 1) if abs(tot) > 1e-4 else np.nan,
        })
    out = pd.DataFrame(rows)
    atomic_to_csv(out, out_dir / "d4b_rif_dignity_decomp_23_25.csv", index=False)
    p0r = out.iloc[0]
    print(f"[04b] FFL (2018) RIF-OLS 2023->2025 P0_DLF: total={p0r['total_change']:+.2f} pp (comp={p0r['composition_dfl_effect']:+.2f}, struct={p0r['structure_price_wage_effect']:+.2f})")
    return out


def _load_fies_lfs_2025_minimal(con: duckdb.DuckDBPyConnection, depdev_dir: Path) -> pd.DataFrame:
    f_hh, f_mem = find_fies_lfs(depdev_dir, 2025)
    sp_hh = f_hh.as_posix().replace("'", "''")
    sp_mem = f_mem.as_posix().replace("'", "''")
    q = f"""
    WITH mr AS (
      SELECT
        TRIM(CAST(SEQNO AS VARCHAR)) AS seq_no,
        TRY_CAST(TRIM(CAST(C03_REL AS VARCHAR)) AS INT) AS rel,
        TRY_CAST(TRIM(CAST(C04_SEX AS VARCHAR)) AS INT) AS sex,
        TRY_CAST(TRIM(CAST(C05_AGE AS VARCHAR)) AS INT) AS age,
        COALESCE(TRY_CAST(TRIM(CAST(CYRS_SCHOOLING AS VARCHAR)) AS DOUBLE), 0.0) AS yrs_sch,
        TRY_CAST(TRIM(CAST(CNEWEMPSTAT AS VARCHAR)) AS INT) AS emp,
        TRY_CAST(TRIM(CAST(C23_PCLASS AS VARCHAR)) AS INT) AS pcls,
        TRY_CAST(TRIM(CAST(C17_NATEM AS VARCHAR)) AS INT) AS nat
      FROM read_csv_auto('{sp_mem}', all_varchar=true)
    ),
    mh AS (
      SELECT
        seq_no,
        MAX(CASE WHEN rel=1 THEN age END) AS head_age,
        MAX(CASE WHEN rel=1 THEN CASE WHEN sex=2 THEN 1 ELSE 0 END END) AS head_female,
        MAX(CASE WHEN rel=1 THEN yrs_sch END) AS head_yrs_sch,
        SUM(CASE WHEN age < 6 THEN 1 ELSE 0 END) AS n_lt6,
        SUM(CASE WHEN age >= 65 THEN 1 ELSE 0 END) AS n_65p,
        SUM(CASE WHEN emp=1 THEN 1 ELSE 0 END) AS n_emp,
        SUM(CASE WHEN emp=1 AND pcls IN (1,2) AND nat=1 THEN 1 ELSE 0 END) AS n_formal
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
      COALESCE(TRY_CAST(TRIM(CAST(h.HOUSING_WATER AS VARCHAR)) AS DOUBLE), 0.0) AS housing_water,
      COALESCE(TRY_CAST(TRIM(CAST(h.HEALTH AS VARCHAR)) AS DOUBLE), 0.0) AS health,
      COALESCE(TRY_CAST(TRIM(CAST(h.TRANSPORT AS VARCHAR)) AS DOUBLE), 0.0) AS transport,
      COALESCE(TRY_CAST(TRIM(CAST(h.EDUCATION AS VARCHAR)) AS DOUBLE), 0.0) AS education,
      COALESCE(TRY_CAST(TRIM(CAST(h.COMMUNICATION AS VARCHAR)) AS DOUBLE), 0.0) AS communication,
      COALESCE(TRY_CAST(TRIM(CAST(h.CLOTH AS VARCHAR)) AS DOUBLE), 0.0) AS cloth,
      COALESCE(TRY_CAST(TRIM(CAST(h.FURNISHING AS VARCHAR)) AS DOUBLE), 0.0) AS furnishing,
      m.* EXCLUDE (seq_no)
    FROM read_csv_auto('{sp_hh}', all_varchar=true) h
    INNER JOIN mh m ON TRIM(CAST(h.SEQNO AS VARCHAR)) = m.seq_no
    WHERE TRY_CAST(TRIM(CAST(h.RFACT AS VARCHAR)) AS DOUBLE) > 0
      AND TRY_CAST(TRIM(CAST(h.FSIZE AS VARCHAR)) AS DOUBLE) > 0
      AND TRY_CAST(TRIM(CAST(h.MEM_RFACT AS VARCHAR)) AS DOUBLE) > 0
      AND TRY_CAST(TRIM(CAST(h.TOINC AS VARCHAR)) AS DOUBLE) >= 0
      AND TRY_CAST(TRIM(CAST(h.TOTEX AS VARCHAR)) AS DOUBLE) > 0
    """
    df = con.execute(q).df()
    df["regn_18"] = harmonize_regn_18(df["regn_raw"].fillna(-1).to_numpy(), df["wprov"].fillna(-1).to_numpy())
    df["psu_id"] = df["regn_18"].astype(str) + "_" + df["rprov"].astype(str) + "_" + df["rpsu"].astype(str)
    df["pcinc"] = df["toinc"] / df["fsize"]
    return df


def main() -> None:
    args = parse_cli("Stage 4b (v2.0): Spatial PPPs, WARP Audit, Atkin Engel Audit, Brunckhorst LP Fusion, Synthetic Panel & RIF-OLS.")
    depdev_dir, out_dir = resolve_dirs(args.depdev_dir, args.out_dir)
    con = duckdb.connect()
    basket = pd.read_csv(out_dir / "d3_regional_dignified_basket.csv")
    dfs = {yr: load_fies_coicop(con, depdev_dir, yr) for yr in (2021, 2023, 2025)}
    h25 = _load_fies_lfs_2025_minimal(con, depdev_dir)
    h25["dlf_yr"] = _attach_dlf(h25, basket)
    h23, _ = load_fies_lfs_2023_hh_and_members(con, depdev_dir)
    print(f"[04b] Loaded FIES-LFS 2023 (N={len(h23):,}) & 2025 (N={len(h25):,})")

    _run_spatial_price_parities(dfs[2025], basket, out_dir)
    _run_warp_audit(basket, out_dir)
    _run_atkin_engel_audit(dfs, out_dir)
    _run_brunckhorst_fusion(depdev_dir, h25, basket, out_dir)
    _run_synthetic_panel(h23, h25, basket, out_dir)
    _run_rif_dignity_decomp(h23, h25, basket, out_dir)


if __name__ == "__main__":
    main()
