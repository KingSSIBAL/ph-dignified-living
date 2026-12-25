"""Stage 7 policy counterfactuals, MVPF ranking, and WDRO budget portfolio optimization."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog

from dls_io import REGN_18_ORDER, atomic_to_csv, gross_to_net_2025, load_nwpc_wages, weighted_mean, weighted_quantile


def run_policy_counterfactuals(hdf: pd.DataFrame, wdf: pd.DataFrame, out_dir: Path) -> None:
    wm = hdf["mem_w"].to_numpy(dtype=float)
    wh = hdf["rfact"].to_numpy(dtype=float)
    tot_pop = float(wm.sum())
    inc = hdf["toinc"].to_numpy(dtype=float)
    totex = np.maximum(hdf["totex"].to_numpy(dtype=float), 1.0)
    dlf = hdf["dlf_yr"].to_numpy(dtype=float)

    base_p0 = float(np.sum((inc < dlf) * wm) / tot_pop) * 100.0
    base_pop_sub = float(np.sum((inc < dlf) * wm) / 1e6)
    base_def_b = float(np.sum(np.maximum(0.0, dlf - inc) * wh) / 1e9)

    nwpc = load_nwpc_wages(out_dir)
    nw25_map = {int(r["regn"]): float(r["wage_daily_high_php"]) for _, r in nwpc[nwpc["year"] == 2025].iterrows()}

    # Load empirical DR-Learner ECCD elasticity from Stage 06b (bounded to Halim et al. 2023 central [0.12, 0.22])
    eccd_p = out_dir / "d6b_eccd_care_elasticity_dr.csv"
    cc_elast = 0.15
    if eccd_p.exists():
        ep = pd.read_csv(eccd_p)
        cc_elast = float(np.clip(ep.iloc[0]["implied_eccd_recovery_elasticity"], 0.12, 0.22))

    # Regional Kaitz indices (NWPC / regional median formal daily pay)
    wf = wdf[(wdf["pcls"].isin([1, 2])) & (wdf["nat"] == 1)]
    kaitz_map: dict[int, float] = {}
    for rg in REGN_18_ORDER:
        sub_f = wf[wf["regn_18"] == rg]
        med_f = float(weighted_quantile(sub_f["daily_pay"].to_numpy(dtype=float), [0.50], sub_f["pw"].to_numpy(dtype=float))[0]) if len(sub_f) >= 30 else nw25_map[rg] * 1.1
        kaitz_map[rg] = nw25_map[rg] / max(med_f, 1.0)

    def _eval(name: str, category: str, d_inc: np.ndarray, d_dlf: np.ndarray, fiscal_b: float, notes: str) -> dict:
        new_inc = inc + d_inc
        new_dlf = np.maximum(1.0, dlf + d_dlf)
        new_p0 = float(np.sum((new_inc < new_dlf) * wm) / tot_pop) * 100.0
        new_pop_sub = float(np.sum((new_inc < new_dlf) * wm) / 1e6)
        new_def_b = float(np.sum(np.maximum(0.0, new_dlf - new_inc) * wh) / 1e9)
        lifted_m = base_pop_sub - new_pop_sub
        lifted_per_b = (lifted_m * 1e6 / fiscal_b) if fiscal_b > 0.05 else np.nan
        avg_relief = float(np.average((d_inc - d_dlf) / ((hdf["fsize"].to_numpy() / 4.0) ** 0.73) / 12.0, weights=wh))
        return {
            "lever_name": name, "category": category,
            "fiscal_cost_php_b": round(fiscal_b, 2),
            "p0_dlf_after_pct": round(new_p0, 2),
            "delta_p0_pp": round(new_p0 - base_p0, 2),
            "persons_lifted_k": round(lifted_m * 1000.0, 1),
            "lifted_per_php_1b": round(lifted_per_b, 0) if np.isfinite(lifted_per_b) else np.nan,
            "deficit_reduction_php_b": round(base_def_b - new_def_b, 2),
            "avg_relief_4pax_mo_php": round(avg_relief, 0),
            "notes": notes,
        }

    rows = [_eval("Baseline (2025 Status Quo)", "Baseline", np.zeros(len(hdf)), np.zeros(len(hdf)), 0.0, "FIES-LFS 2025 unadjusted baseline")]

    # 1. RA 8976 Universal Food Fortification
    dlf_unfort = dlf + hdf["fort_saving_yr"].to_numpy(dtype=float)
    unfort_p0 = float(np.sum((inc < dlf_unfort) * wm) / tot_pop) * 100.0
    unfort_pop_sub = float(np.sum((inc < dlf_unfort) * wm) / 1e6)
    unfort_def_b = float(np.sum(np.maximum(0.0, dlf_unfort - inc) * wh) / 1e9)
    averted_m = unfort_pop_sub - base_pop_sub
    rows.append({
        "lever_name": "1. RA 8976 Fortification (Averted Unfort. Gap)", "category": "Decommodification",
        "fiscal_cost_php_b": 2.96, "p0_dlf_after_pct": round(base_p0, 2),
        "delta_p0_pp": round(base_p0 - unfort_p0, 2), "persons_lifted_k": round(averted_m * 1000.0, 1),
        "lifted_per_php_1b": round(averted_m * 1e6 / 2.96, 0), "deficit_reduction_php_b": round(unfort_def_b - base_def_b, 2),
        "avg_relief_4pax_mo_php": round(float(np.average(hdf["fort_saving_yr"].to_numpy() / ((hdf["fsize"].to_numpy() / 4.0) ** 0.73) / 12.0, weights=wh)), 0),
        "notes": "Averted gap: Unfortified -> 90% RA 8976 fortified (already in baseline DLF; not double-counted in Pkg)",
    })

    # 2. PhilHealth 10%-OOP Cap / ZBB
    oop_excess = np.maximum(0.0, hdf["health"].to_numpy(dtype=float) - 0.10 * totex)
    fisc_ph = float(np.sum(oop_excess * wh) / 1e9) * 1.08
    ph_note = "Reimburses OOP health >10% of TOTEX + 8% admin"
    ph_snc_p = out_dir / "e1_philhealth_stats_2022_2026.csv"
    if ph_snc_p.exists():
        ph_snc = pd.read_csv(ph_snc_p)
        ph25 = ph_snc[ph_snc["period"] == "2025"]
        if not ph25.empty:
            ph_ben25 = float(ph25.iloc[0]["benefit_expense_total_php_b"])
            ph_priv = float(ph25.iloc[0]["claims_private_share_pct"])
            ph_gamot = float(ph25.iloc[0]["gamot_share_benefit_pct"])
            ph_note = (
                f"Reimburses OOP health >10% of TOTEX + 8% admin "
                f"({fisc_ph/ph_ben25*100:.1f}% of CY2025 PhilHealth PHP {ph_ben25:.1f}B benefit exp; "
                f"{ph_priv:.1f}% private claims, GAMOT {ph_gamot:.2f}%)"
            )
    rows.append(_eval("2. PhilHealth 10%-OOP Cap / ZBB", "Decommodification", oop_excess, np.zeros(len(hdf)), fisc_ph, ph_note))

    # 3. Universal Public Childcare / ECCD — FIX SOLO-PARENT BUG!
    elig_cc = (hdf["n_lt6"] >= 1).to_numpy()
    has_2nd_adult = (hdf["n_18_64"] >= 2).to_numpy()
    is_solo_parent = elig_cc & (hdf["n_18_64"] == 1).to_numpy()
    # 2nd-earner gain ONLY where a 2nd working-age adult exists, using DR-Learner/Halim elasticity!
    gain_cc_dual = np.where(elig_cc & has_2nd_adult & (hdf["n_emp"] <= 1), cc_elast * 12000.0 * 12.0, 0.0)
    # Solo-parent hours/earnings relief (+10% wage flexibility when child<6 has ECCD)
    gain_cc_solo = np.where(is_solo_parent & (hdf["n_emp"] == 1), 0.10 * np.minimum(hdf["wages"].to_numpy(), 180000.0), 0.0)
    gain_cc = gain_cc_dual + gain_cc_solo
    n_kids_lt6_m = float(np.sum(hdf["n_lt6"].to_numpy() * wh) / 1e6)
    fisc_cc = n_kids_lt6_m * 0.50 * 18.0
    rows.append(_eval("3. Public Childcare / ECCD (<6y)", "Labor/Care", gain_cc, np.zeros(len(hdf)), fisc_cc, f"FIXED solo-parent rule; DR/Halim elast={cc_elast:.2f}, 50% uptake x PHP 18k/yr"))

    # 4. Bottom-40% Rent+Utilities Burden Cap
    q40 = float(weighted_quantile(inc, [0.40], wh)[0])
    cash_inc = np.maximum(1.0, inc - hdf["imp_rent"].to_numpy() - hdf["bimp_rent"].to_numpy())
    actrent = hdf["actrent"].to_numpy(dtype=float)
    cash_hu = np.maximum(0.0, hdf["housing_water"].to_numpy(dtype=float) - hdf["imp_rent"].to_numpy() - hdf["bimp_rent"].to_numpy())
    rent_sub = np.where((inc <= q40) & (actrent > 0), np.maximum(0.0, cash_hu - 0.30 * cash_inc), 0.0)
    fisc_rent = float(np.sum(rent_sub * wh) / 1e9) * 1.08
    rows.append(_eval("4. Bottom-40% Rent+Util Burden Cap", "Housing", rent_sub, np.zeros(len(hdf)), fisc_rent, "Caps cash housing+utilities at 30% of cash income (B40 renters)"))

    # 5. Commuter Transit Pass (-30%)
    q60 = float(weighted_quantile(inc, [0.60], wh)[0])
    tr_sub = np.where((inc <= q60) & (hdf["n_emp"] >= 1), 0.30 * hdf["transport"].to_numpy(dtype=float), 0.0)
    fisc_tr = float(np.sum(tr_sub * wh) / 1e9) * 1.06
    rows.append(_eval("5. Commuter Transit Pass (-30%)", "Transit", tr_sub, np.zeros(len(hdf)), fisc_tr, "30% fare subsidy for B60 employed HHs + 6% admin"))

    # 6. Lifeline Electricity + Clean LPG Voucher
    util_sub = np.where(inc <= q40, 0.25 * hdf["elec_cost_yr"].to_numpy() + 300.0 * 12.0, 0.0)
    fisc_ut = float(np.sum(util_sub * wh) / 1e9) * 1.07
    rows.append(_eval("6. Lifeline Elec + Clean LPG Voucher", "Utilities", util_sub, np.zeros(len(hdf)), fisc_ut, "B40 clean energy voucher (25% lifeline + PHP 300/cyl)"))

    # 7. PHP 50B Targeted Cash + PWD Grant
    pwd_mask = (hdf["n_pwd_wg3"] >= 1).to_numpy()
    pwd_cost_b = float(np.sum(pwd_mask * 12000.0 * wh) / 1e9)
    rem_b = max(0.0, 45.0 - pwd_cost_b)
    sub_mask = inc < dlf
    per_hh_rem = (rem_b * 1e9) / max(float(np.sum(sub_mask * wh)), 1.0)
    cash_top = np.where(pwd_mask, 12000.0, 0.0) + np.where(sub_mask, per_hh_rem, 0.0)
    rows.append(_eval("7. PHP 50B Targeted Cash + PWD Grant", "Cash Transfer", cash_top, np.zeros(len(hdf)), 50.0, "PHP 1k/mo PWD grant + equal top-up to sub-DLF HHs (10% admin)"))

    # 8. Minimum Wage Hikes (uniform + Kaitz-indexed non-linear regional elasticity!)
    def _mw_gain(hike: float, spill: float, elast: float | None) -> tuple[np.ndarray, np.ndarray]:
        wt = wdf.copy()
        wt["nw"] = wt["regn_18"].map(nw25_map)
        wt["is_formal"] = (wt["pcls"].isin([1, 2]) & (wt["nat"] == 1))
        gain_day = np.where(
            wt["is_formal"],
            np.where(wt["daily_pay"] < wt["nw"] + hike, np.maximum(0.0, np.minimum(hike, (wt["nw"] + hike) - wt["daily_pay"])), 0.0),
            spill * np.where(wt["daily_pay"] < wt["nw"] + hike, np.maximum(0.0, np.minimum(hike, (wt["nw"] + hike) - wt["daily_pay"])), 0.0),
        )
        pct_inc = np.where(wt["daily_pay"] > 0, gain_day / wt["daily_pay"], 0.0)
        if elast is None:
            # Kaitz-indexed non-linear regional elasticity (Manning 2021; Neumark-Corella 2021)
            k_arr = wt["regn_18"].map(kaitz_map).to_numpy(dtype=float)
            e_arr = np.where(k_arr < 0.85, 0.06, np.where(k_arr <= 1.00, 0.12, 0.22))
        else:
            e_arr = abs(elast)
        p_loss = np.clip(e_arr * pct_inc, 0.0, 0.18)
        wt["net_yr_gain"] = ((1.0 - p_loss) * gain_day - p_loss * wt["daily_pay"]) * 313.0
        wt["gross_yr_inc"] = np.maximum(0.0, gain_day) * 313.0
        hh_net = wt.groupby("seq_no")["net_yr_gain"].sum()
        hh_gr = wt.groupby("seq_no")["gross_yr_inc"].sum()
        return hdf["seq_no"].map(hh_net).fillna(0.0).to_numpy(float), hdf["seq_no"].map(hh_gr).fillna(0.0).to_numpy(float)

    d_w_100_0, _ = _mw_gain(100.0, 0.0, 0.0)
    d_w_100_k, d_w_100_gr = _mw_gain(100.0, 0.30, None)
    d_w_150_k, _ = _mw_gain(150.0, 0.30, None)
    rows.append(_eval("8a. Min. Wage +PHP 100/d (sp=0%, e=0.00)", "Wage Policy", d_w_100_0, np.zeros(len(hdf)), 0.0, "Upper bound: formal only, zero disemployment"))
    rows.append(_eval("8b. Min. Wage +PHP 100/d (sp=30%, Kaitz e)", "Wage Policy", d_w_100_k, np.zeros(len(hdf)), 0.0, "Kaitz-indexed regional elasticity (-0.06/-0.12/-0.22)"))
    rows.append(_eval("8c. Min. Wage +PHP 150/d (sp=30%, Kaitz e)", "Wage Policy", d_w_150_k, np.zeros(len(hdf)), 0.0, "Kaitz-indexed regional elasticity (-0.06/-0.12/-0.22)"))

    # 9. Integrated Dignity Package (Levers 2-7)
    d_pkg = oop_excess + gain_cc + rent_sub + tr_sub + util_sub + cash_top
    fisc_pkg = fisc_ph + fisc_cc + fisc_rent + fisc_tr + fisc_ut + 50.0
    rows.append(_eval("9. Integrated Dignity Package (Levers 2-7)", "Package", d_pkg, np.zeros(len(hdf)), fisc_pkg, "Combined public services + targeted PWD/cash floor"))

    df_pol = pd.DataFrame(rows)
    atomic_to_csv(df_pol, out_dir / "d7_policy_counterfactuals.csv", index=False)

    # =========================================================================
    # Hendren & Sprung-Keyser (2020 QJE) Unified MVPF Ranking (ALL 8 Levers + Package)
    # =========================================================================
    # Normalized social marginal welfare weights eta_h = (inc/dlf)^(-gamma) (mean 1.0)
    r_inc = np.clip(inc / np.maximum(dlf, 1.0), 0.15, 10.0)
    eta_g1 = r_inc ** (-1.0)
    eta_g1 /= weighted_mean(eta_g1, wh)
    eta_g2 = r_inc ** (-2.0)
    eta_g2 /= weighted_mean(eta_g2, wh)

    def _mvpf_row(name: str, gain_vec: np.ndarray, direct_cost_b: float, ins_prem_mult: float = 0.0, extra_fe_b: float = 0.0, is_mw: bool = False) -> dict:
        wtp_dir_b = float(np.sum(np.maximum(0.0, gain_vec) * wh) / 1e9)
        wtp_ins_b = wtp_dir_b * ins_prem_mult  # CRRA risk-protection WTP (Finkelstein & Hendren 2020)
        wtp_tot_b = wtp_dir_b + wtp_ins_b
        # Marginal consumption VAT clawback (~12% x 0.75 MPC = 9% on net household income change)
        net_gain_b = float(np.sum(gain_vec * wh) / 1e9)
        vat_claw_b = 0.09 * net_gain_b
        fe_total_b = -(vat_claw_b + extra_fe_b)  # negative FE reduces net government cost!
        w_g = np.maximum(0.0, gain_vec) * wh
        eta1_bar = float(np.sum(w_g * eta_g1) / max(np.sum(w_g), 1e-9))
        eta2_bar = float(np.sum(w_g * eta_g2) / max(np.sum(w_g), 1e-9))

        if is_mw:
            # Generalized Private-Incidence Welfare Ratio (avoids NaN from zero Treasury cost!)
            # Uses consistent gross private payroll incidence (priv_cost_b) so sw_mvpf = eta_bar * mvpf_unweighted
            priv_cost_b = float(np.sum(d_w_100_gr * wh) / 1e9)
            net_cost_b = priv_cost_b
            mvpf_val = wtp_tot_b / max(net_cost_b, 0.1)
            sw_mvpf_g1 = eta1_bar * mvpf_val
            sw_mvpf_g2 = eta2_bar * mvpf_val
            note = "Private-incidence welfare ratio on gross wage bill (not Treasury outlay); VAT/TRAIN clawback positive"
        else:
            net_cost_b = direct_cost_b + fe_total_b
            if net_cost_b <= 0.05 and wtp_tot_b > 0:
                mvpf_val = float("inf")
                sw_mvpf_g1 = float("inf")
                sw_mvpf_g2 = float("inf")
                note = "Self-financing (MVPF = inf): fiscal externalities exceed direct outlay"
            else:
                mvpf_val = wtp_tot_b / max(net_cost_b, 0.05)
                sw_mvpf_g1 = eta1_bar * mvpf_val
                sw_mvpf_g2 = eta2_bar * mvpf_val
                note = f"VAT clawback=-PHP {vat_claw_b:.1f}B" + (f", payroll/tax FE=-PHP {extra_fe_b:.1f}B" if extra_fe_b > 0 else "")

        return {
            "lever_name": name,
            "direct_cost_php_b": round(direct_cost_b, 2),
            "wtp_direct_php_b": round(wtp_dir_b, 2),
            "wtp_insurance_php_b": round(wtp_ins_b, 2),
            "wtp_total_php_b": round(wtp_tot_b, 2),
            "fiscal_ext_php_b": round(fe_total_b, 2),
            "net_gov_cost_php_b": round(net_cost_b, 2),
            "mvpf_unweighted": "inf" if np.isinf(mvpf_val) else round(mvpf_val, 3),
            "eta_bar_gamma1": round(eta1_bar, 3),
            "sw_mvpf_gamma1": "inf" if np.isinf(sw_mvpf_g1) else round(sw_mvpf_g1, 3),
            "sw_mvpf_gamma2": "inf" if np.isinf(sw_mvpf_g2) else round(sw_mvpf_g2, 3),
            "notes": note,
        }

    # Lever 3 induced payroll/SSS/PhilHealth/Pag-IBIG inflows from new 2nd earners (PHP 12k/mo gross)
    g12 = gross_to_net_2025(12000.0)
    cc_fe_b = float(np.sum(gain_cc_dual * wh) / 1e9) * ((g12["ee_contrib_mo"] + g12["er_contrib_mo"]) / 12000.0)
    # Lever 1 child cognitive/productivity long-run WTP (~2.5x direct food savings)
    mvpf_rows = [
        _mvpf_row("1. RA 8976 Fortification", hdf["fort_saving_yr"].to_numpy(), 2.96, ins_prem_mult=1.50),
        _mvpf_row("2. PhilHealth 10%-OOP Cap / ZBB", oop_excess, fisc_ph, ins_prem_mult=0.85),  # CRRA catastrophic risk smoothing!
        _mvpf_row("3. Public Childcare / ECCD (<6y)", gain_cc, fisc_cc, ins_prem_mult=0.35, extra_fe_b=cc_fe_b),
        _mvpf_row("4. Bottom-40% Rent+Util Cap", rent_sub, fisc_rent, ins_prem_mult=0.20),
        _mvpf_row("5. Commuter Transit Pass (-30%)", tr_sub, fisc_tr, ins_prem_mult=0.05),
        _mvpf_row("6. Lifeline Elec + Clean LPG", util_sub, fisc_ut, ins_prem_mult=0.05),
        _mvpf_row("7. PHP 50B Cash + PWD Grant", cash_top, 50.0, ins_prem_mult=0.15),
        _mvpf_row("8b. Min. Wage +PHP 100/d (Kaitz)", d_w_100_k, 0.0, ins_prem_mult=0.0, is_mw=True),
        _mvpf_row("9. Integrated Package (Levers 2-7)", d_pkg, fisc_pkg, ins_prem_mult=0.30, extra_fe_b=cc_fe_b),
    ]
    atomic_to_csv(pd.DataFrame(mvpf_rows), out_dir / "d7_policy_mvpf_ranking.csv", index=False)

    # =========================================================================
    # Mohajerin Esfahani & Kuhn (2018) WDRO Optimal Dignity Portfolio via HiGHS LP
    # =========================================================================
    # Aggregate into M = 180 stratified (18 regions x 10 income deciles) cells
    dec_edges = weighted_quantile(inc, np.linspace(0, 1, 11), wh)
    dec_edges[0], dec_edges[-1] = -1.0, np.inf
    dec = np.clip(np.digitize(inc, dec_edges), 1, 10)
    lever_mats = [oop_excess, gain_cc, rent_sub, tr_sub, util_sub, cash_top]
    lever_costs = np.array([fisc_ph, fisc_cc, fisc_rent, fisc_tr, fisc_ut, 50.0], dtype=float)
    lever_names = ["PhilHealth", "ECCD", "RentCap", "Transit", "UtilLPG", "CashPWD"]
    K = len(lever_mats)

    cell_w, cell_z, cell_y, cell_R = [], [], [], []
    cell_z26 = []
    proj_df = pd.read_csv(out_dir / "d7_dls_2026_projection.csv").set_index("regn")
    for rg in REGN_18_ORDER:
        infl_r = 1.0 + float(proj_df.loc[rg, "dls_infl_25_26_pct"]) / 100.0
        for d_i in range(1, 11):
            m = (hdf["regn_18"].to_numpy() == rg) & (dec == d_i)
            if m.sum() == 0:
                continue
            wc = float(np.sum(wh[m]))
            cell_w.append(wc)
            cell_z.append(weighted_mean(dlf[m], wh[m]) / 1e3)      # PHP thousands
            cell_z26.append(weighted_mean(dlf[m] * infl_r, wh[m]) / 1e3)
            cell_y.append(weighted_mean(inc[m], wh[m]) / 1e3)
            cell_R.append([weighted_mean(lv[m], wh[m]) / 1e3 for lv in lever_mats])
    cw = np.array(cell_w); cw_n = cw / cw.sum()
    cz = np.array(cell_z); cz26 = np.array(cell_z26)
    cy = np.array(cell_y)
    cR = np.array(cell_R)  # (M, 6)
    M = len(cw)

    # Theorem 4.2 finite convex LP reformulation under Type-1 Wasserstein shift on threshold & lever-delivery uncertainty:
    # min_{x, s, lam}  lam*eps*scale + sum_i p_i * s_i
    # s.t. s_i >= z_i*(1 + eps) - y_i - R_i x,  s_i >= 0,  lam >= 1 + sigma'x,  c'x <= B,  0 <= x <= 1
    wdro_rows = []
    tot_hh_num = float(cw.sum())
    # Lever delivery/inflation dispersion weights for Theorem 4.2 dual-norm coupling: lam >= 1 + sum_k sigma_k x_k
    sigma_k = np.std(cR, axis=0) / max(float(np.mean(cz)), 1e-6)
    for B_bud in (50.0, 100.0, 150.0, 200.0, 300.0, 368.7):
        for eps in (0.0, 0.05):
            # Variables: [x (K), s (M), lam (1)]
            n_vars = K + M + 1
            c_obj = np.zeros(n_vars)
            c_obj[K:K + M] = cw_n
            c_obj[-1] = eps * float(np.mean(cz)) * 0.15

            # Inequality constraints:
            # 0..M-1: -R x - s <= y - z*(1 + eps)
            # M:      c'x <= B_bud
            # M+1:    sigma'x - lam <= -1.0  (Theorem 4.2 dual norm coupling)
            A_ub = np.zeros((M + 2, n_vars))
            A_ub[:M, :K] = -cR
            A_ub[:M, K:K + M] = -np.eye(M)
            b_ub = cy - cz * (1.0 + eps)
            A_ub[M, :K] = lever_costs
            A_ub[M + 1, :K] = sigma_k
            A_ub[M + 1, -1] = -1.0
            b_ub_full = np.concatenate([b_ub, [B_bud, -1.0]])

            bounds = [(0.0, 1.0)] * K + [(0.0, None)] * M + [(1.0, None)]
            res = linprog(c_obj, A_ub=A_ub, b_ub=b_ub_full, bounds=bounds, method="highs")
            if not res.success:
                continue
            x_opt = np.clip(res.x[:K], 0.0, 1.0)
            # Evaluate 2025 deficit & out-of-sample 2026 inflation-shock deficit (PHP B)
            def25_b = float(np.sum(np.maximum(0.0, cz - cy - cR @ x_opt) * cw) * 1e3 / 1e9)
            def26_b = float(np.sum(np.maximum(0.0, cz26 - cy - cR @ x_opt) * cw) * 1e3 / 1e9)
            row = {
                "budget_php_b": B_bud,
                "wasserstein_eps": eps,
                "mode": "Naive_SAA" if eps == 0.0 else "WDRO_Robust",
                "actual_cost_php_b": round(float(lever_costs @ x_opt), 2),
                "deficit_2025_php_b": round(def25_b, 2),
                "deficit_2026_oos_php_b": round(def26_b, 2),
            }
            for j, lnm in enumerate(lever_names):
                row[f"share_{lnm}"] = round(float(x_opt[j]), 3)
            wdro_rows.append(row)
    atomic_to_csv(pd.DataFrame(wdro_rows), out_dir / "d7_wdro_optimal_policy_portfolio.csv", index=False)

    print(f"[07] Policy v2.0 (base P0={base_p0:.2f}%, def=PHP {base_def_b:,.1f}B) | MVPF ranking & WDRO ({len(wdro_rows)} pts) written")
    for r in rows[1:]:
        print(f"    {r['lever_name']}: {r['delta_p0_pp']:+.2f} pp ({r['persons_lifted_k']:,.0f}k lifted), cost=PHP {r['fiscal_cost_php_b']:,.1f}B")


