# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "pandas>=2.2",
#   "numpy>=1.26",
# ]
# ///
"""Stage 2: APIS 2019-2022 Rao-Min 10-Indicator DLS Scorecard, PAVA Capability Curves, and Climate Coping Audit."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dls_io import (
    REGN_18_ORDER,
    REGN_SHORT_MAP,
    WPROV_TO_ATOMIC_DOMAIN,
    atomic_to_csv,
    load_apis_2022_bundle,
    parse_cli,
    pava_isotonic,
    resolve_dirs,
    taylor_se_ratio,
    weighted_mean,
    weighted_quantile,
)

DLS_INDICATORS = [
    ("dls_shelter_mat", "Durable Shelter Materials (Roof/Wall/Floor)"),
    ("dls_noncrowded", "Adequate Living Space (>=max(24, 10*FSIZE) sqm)"),
    ("dls_secure_tenure", "Secure Tenure (Not Informal w/o Consent)"),
    ("dls_safe_water", "Safely Managed Water (Improved, Sufficient, <=30m)"),
    ("dls_sanitation_hygiene", "Private Improved Toilet + Water & Soap"),
    ("dls_energy_appliance", "Electricity + Refrigerator"),
    ("dls_digital", "Smartphone + Internet Connectivity"),
    ("dls_transit", "Public Transport Access"),
    ("dls_health_educ", "PhilHealth Coverage + Zero OOSC (6-15)"),
    ("dls_climate_resilient", "Climate-Resilient (No Unrecovered/Debt Shock)"),
]


def _score_apis_2022(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    fsize = d["FSIZE"].fillna(1.0).clip(lower=1.0)
    # 1. Strong roof, outer wall, and floor materials
    d["dls_shelter_mat"] = (
        d["I2"].isin([1, 2, 3]) & d["I3"].isin([1, 2, 3, 4]) & d["I4"].isin([1, 2])
    ).astype(float)
    # 2. Adequate space (Rao & Min 2018: 10 sqm/person, min 24 sqm floor for tiny households)
    area_req = np.maximum(24.0, 10.0 * fsize)
    d["dls_noncrowded"] = (d["I6"].fillna(-1) >= area_req).astype(float)
    d["dls_bed_density_ok"] = (fsize / d["I7"].fillna(0).clip(lower=1.0) <= 3.0).astype(float)
    # 3. Secure tenure (not rent-free without consent: codes 5, 7)
    d["dls_secure_tenure"] = (~d["I5"].isin([5, 7]) & d["I5"].notna()).astype(float)
    # 4. Safe drinking water (improved source, sufficient, <=30 min or on premises)
    imp_w = d["WS1"].isin([11, 12, 13, 14, 21, 31, 41, 72, 91])
    suff_w = d["WS7"] != 1
    time_w = d["WS3"].isin([1, 2]) | (d["WS4"].fillna(0) <= 30)
    d["dls_safe_water"] = (imp_w & suff_w & time_w).astype(float)
    # 5. Improved unshared toilet + handwashing water & soap
    imp_t = d["WS11A"].isin([11, 12, 13, 21, 22, 31])
    unshared_t = d["WS15"] != 1
    hw_ok = (d["HW2"] == 1) & (d["HW3"] == 1)
    d["dls_sanitation_hygiene"] = (imp_t & unshared_t & hw_ok).astype(float)
    # 6. Electricity + refrigerator (food preservation)
    d["dls_energy_appliance"] = ((d["I8"] == 1) & (d["I9J"] == 1)).astype(float)
    # 7. Digital connectivity (smartphone + internet use or broadband)
    d["dls_digital"] = ((d["I9N"] == 1) & ((d["K6"] == 1) | (d["I9BB"] == 1))).astype(float)
    # 8. Public transport access
    d["dls_transit"] = (d["I10"] == 1).astype(float)
    # 9. PhilHealth coverage + zero out-of-school children 6-15
    oosc_6_11 = (d["CHLD_6_11"].fillna(0) - d["EDUC_6_11"].fillna(0)).clip(lower=0)
    oosc_12_15 = (d["CHLD_12_15"].fillna(0) - d["EDUC_12_15"].fillna(0)).clip(lower=0)
    d["dls_health_educ"] = (d["G13_PHEALTH"].isin([1, 2]) & ((oosc_6_11 + oosc_12_15) == 0)).astype(float)
    # 10. Climate shock resilience (no unrecovered disaster & no debt coping)
    hit = d["G16_NAT_DISAS"] == 1
    unrec = hit & (d["G16B_RECOV"] == 2)
    debt = hit & (d["G16C_HELP_A"] == 1)
    d["dls_climate_resilient"] = (~(unrec | debt)).astype(float)

    ind_cols = [k for k, _ in DLS_INDICATORS]
    d["dls_met_count"] = d[ind_cols].sum(axis=1)
    d["dls_dep_count"] = len(ind_cols) - d["dls_met_count"]
    d["dls_core_ok"] = (
        (d["dls_shelter_mat"] == 1)
        & (d["dls_safe_water"] == 1)
        & (d["dls_sanitation_hygiene"] == 1)
        & (d["I8"] == 1)
    ).astype(float)
    d["dls_all_10_ok"] = (d["dls_dep_count"] == 0).astype(float)
    d["dls_dep_le1"] = (d["dls_dep_count"] <= 1).astype(float)
    return d


def _load_22_25_cpi_map(out_dir: Path) -> dict[int, float]:
    cpi = pd.read_csv(out_dir / "d1_cpi_coicop_regions.csv")
    sub = cpi[cpi["coicop_key"] == "ALL_ITEMS"]
    return {int(r["regn"]): float(r["ratio_22_25"]) for _, r in sub.iterrows() if pd.notna(r["ratio_22_25"])}


def _build_scorecards(d: pd.DataFrame, out_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    w_pop = d["pop_w"].to_numpy(dtype=float)
    w_hh = d["RFACT"].to_numpy(dtype=float)
    st = d["REG"].astype(int).to_numpy()
    cl = d["psu_id"].to_numpy()

    nat_rows = []
    for k, label in DLS_INDICATORS + [
        ("dls_core_ok", "All 4 Core Physical Pillars Met (Shelter+Water+Sanitation+Elec)"),
        ("dls_dep_le1", "At Most 1 of 10 DLS Deprivations"),
        ("dls_all_10_ok", "Zero DLS Deprivations (10/10 Met)"),
    ]:
        v = d[k].to_numpy(dtype=float)
        p_pop = weighted_mean(v, w_pop) * 100.0
        se_pop = taylor_se_ratio(v * w_pop, w_pop, st, cl) * 100.0
        p_hh = weighted_mean(v, w_hh) * 100.0
        p_urb = weighted_mean(v[d["URB"] == 1], w_pop[d["URB"] == 1]) * 100.0
        p_rur = weighted_mean(v[d["URB"] == 2], w_pop[d["URB"] == 2]) * 100.0
        nat_rows.append({
            "indicator": k,
            "label": label,
            "n_hh": len(d),
            "achieved_pop_pct": round(p_pop, 2),
            "deprived_pop_pct": round(100.0 - p_pop, 2),
            "se_pop_pp": round(se_pop, 2),
            "achieved_hh_pct": round(p_hh, 2),
            "achieved_urban_pct": round(p_urb, 2),
            "achieved_rural_pct": round(p_rur, 2),
        })
    nat_rows.append({
        "indicator": "mean_dep_count",
        "label": "Mean DLS Deprivation Count (0-10)",
        "n_hh": len(d),
        "achieved_pop_pct": round(weighted_mean(d["dls_met_count"], w_pop), 3),
        "deprived_pop_pct": round(weighted_mean(d["dls_dep_count"], w_pop), 3),
        "se_pop_pp": round(taylor_se_ratio(d["dls_dep_count"].to_numpy() * w_pop, w_pop, st, cl), 3),
        "achieved_hh_pct": round(weighted_mean(d["dls_met_count"], w_hh), 3),
        "achieved_urban_pct": round(weighted_mean(d["dls_met_count"][d["URB"] == 1], w_pop[d["URB"] == 1]), 3),
        "achieved_rural_pct": round(weighted_mean(d["dls_met_count"][d["URB"] == 2], w_pop[d["URB"] == 2]), 3),
    })
    # Alkire & Foster (2011) multidimensional DLS headcount H, intensity A, and adjusted headcount M0 = H * A
    c_frac = d["dls_dep_count"].to_numpy(dtype=float) / 10.0
    for k_cut in (2, 3):
        poor_k = (d["dls_dep_count"].to_numpy(dtype=float) >= k_cut).astype(float)
        H_k = weighted_mean(poor_k, w_pop)
        A_k = weighted_mean(c_frac[poor_k == 1], w_pop[poor_k == 1]) if np.any(poor_k == 1) else 0.0
        M0_k = H_k * A_k
        H_u = weighted_mean(poor_k[d["URB"] == 1], w_pop[d["URB"] == 1])
        H_r = weighted_mean(poor_k[d["URB"] == 2], w_pop[d["URB"] == 2])
        se_M0 = taylor_se_ratio((poor_k * c_frac) * w_pop, w_pop, st, cl)
        nat_rows.append({
            "indicator": f"af_m0_k{k_cut}",
            "label": f"Alkire-Foster M0 (k={k_cut}/10, H={H_k*100:.1f}%, A={A_k*100:.1f}%)",
            "n_hh": len(d),
            "achieved_pop_pct": round((1.0 - H_k) * 100.0, 2),
            "deprived_pop_pct": round(M0_k * 100.0, 2),
            "se_pop_pp": round(se_M0 * 100.0, 2),
            "achieved_hh_pct": round(weighted_mean(poor_k * c_frac, w_hh) * 100.0, 2),
            "achieved_urban_pct": round(H_u * 100.0, 2),
            "achieved_rural_pct": round(H_r * 100.0, 2),
        })
    df_nat = pd.DataFrame(nat_rows)
    atomic_to_csv(df_nat, out_dir / "d2_apis_dls_national.csv", index=False)

    # Regional scorecard (APIS 2022 has 17 regions; NIR=18 constructed as Reg 6+7 pop-weighted mean)
    reg_rows = []
    for rg in REGN_18_ORDER:
        if rg == 18:
            sub = d[d["regn_18"].isin([6, 7])]
            note = "Proxy: Mean of W. Visayas & C. Visayas (pre-RA 12000 APIS)"
        else:
            sub = d[d["regn_18"] == rg]
            note = "Direct APIS 2022"
        wp = sub["pop_w"].to_numpy(dtype=float)
        cf_s = sub["dls_dep_count"].to_numpy(dtype=float) / 10.0
        p2 = (sub["dls_dep_count"].to_numpy(dtype=float) >= 2).astype(float)
        p3 = (sub["dls_dep_count"].to_numpy(dtype=float) >= 3).astype(float)
        H2 = weighted_mean(p2, wp)
        A2 = weighted_mean(cf_s[p2 == 1], wp[p2 == 1]) if np.any(p2 == 1) else 0.0
        H3 = weighted_mean(p3, wp)
        A3 = weighted_mean(cf_s[p3 == 1], wp[p3 == 1]) if np.any(p3 == 1) else 0.0
        row = {
            "regn": rg,
            "region_short": REGN_SHORT_MAP[rg],
            "n_hh": len(sub),
            "mean_dls_dep": round(weighted_mean(sub["dls_dep_count"], wp), 3),
            "af_H_k2_pct": round(H2 * 100.0, 2),
            "af_A_k2_pct": round(A2 * 100.0, 2),
            "af_M0_k2": round(H2 * A2, 4),
            "af_H_k3_pct": round(H3 * 100.0, 2),
            "af_A_k3_pct": round(A3 * 100.0, 2),
            "af_M0_k3": round(H3 * A3, 4),
            "pct_core_ok": round(weighted_mean(sub["dls_core_ok"], wp) * 100.0, 2),
            "pct_dep_le1": round(weighted_mean(sub["dls_dep_le1"], wp) * 100.0, 2),
            "pct_all_10_ok": round(weighted_mean(sub["dls_all_10_ok"], wp) * 100.0, 2),
            "pct_shelter_ok": round(weighted_mean(sub["dls_shelter_mat"], wp) * 100.0, 2),
            "pct_noncrowded": round(weighted_mean(sub["dls_noncrowded"], wp) * 100.0, 2),
            "pct_safe_water": round(weighted_mean(sub["dls_safe_water"], wp) * 100.0, 2),
            "pct_sanitation_ok": round(weighted_mean(sub["dls_sanitation_hygiene"], wp) * 100.0, 2),
            "pct_energy_fridge": round(weighted_mean(sub["dls_energy_appliance"], wp) * 100.0, 2),
            "pct_digital": round(weighted_mean(sub["dls_digital"], wp) * 100.0, 2),
            "pct_philhealth_educ": round(weighted_mean(sub["dls_health_educ"], wp) * 100.0, 2),
            "pct_chronic_hh": round(weighted_mean(sub["hh_any_chronic"].fillna(0), wp) * 100.0, 2),
            "p_dls_ref_pct": round(float(np.clip(100.0 - weighted_mean(sub["dls_core_ok"], wp) * 100.0, 15.0, 65.0)), 1),
            "note": note,
        }
        reg_rows.append(row)
    df_reg = pd.DataFrame(reg_rows)
    atomic_to_csv(df_reg, out_dir / "d2_apis_dls_regional.csv", index=False)
    return df_nat, df_reg


def _build_capability_curves(d: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    cpi_22_25 = _load_22_25_cpi_map(out_dir)
    nat_r = cpi_22_25.get(0, 1.112)
    infl = d["regn_18"].map(lambda r: cpi_22_25.get(int(r), nat_r)).to_numpy(dtype=float)
    d = d.copy()
    d["pc_inc_2025_mo"] = (d["K5"].to_numpy(dtype=float) / d["FSIZE"].to_numpy(dtype=float)) * infl

    rows = []
    for scope, mask in [("National", np.ones(len(d), dtype=bool)), ("Urban", d["URB"] == 1), ("Rural", d["URB"] == 2)]:
        sub = d.loc[mask].copy()
        w = sub["pop_w"].to_numpy(dtype=float)
        x = sub["pc_inc_2025_mo"].to_numpy(dtype=float)
        qs = np.linspace(0.0, 1.0, 26)
        edges = weighted_quantile(x, qs, w)
        edges[0] = -1.0
        edges[-1] = np.inf
        b_idx = np.clip(np.digitize(x, edges) - 1, 0, 24)
        bin_rows = []
        for b in range(25):
            m = b_idx == b
            if m.sum() == 0:
                continue
            wb = w[m]
            bin_rows.append({
                "scope": scope,
                "ventile_25": b + 1,
                "n_hh": int(m.sum()),
                "w_sum": float(wb.sum()),
                "pc_inc_2025_mo": weighted_mean(x[m], wb),
                "fam4_inc_2025_mo": weighted_mean(x[m], wb) * 4.0,
                "mean_dep_raw": weighted_mean(sub["dls_dep_count"].to_numpy()[m], wb),
                "pct_core_ok_raw": weighted_mean(sub["dls_core_ok"].to_numpy()[m], wb) * 100.0,
                "pct_all10_ok_raw": weighted_mean(sub["dls_all_10_ok"].to_numpy()[m], wb) * 100.0,
                "pct_dep_le1_raw": weighted_mean(sub["dls_dep_le1"].to_numpy()[m], wb) * 100.0,
            })
        bdf = pd.DataFrame(bin_rows)
        wb_all = bdf["w_sum"].to_numpy()
        bdf["mean_dep_pava"] = np.round(pava_isotonic(bdf["mean_dep_raw"].to_numpy(), wb_all, increasing=False), 3)
        bdf["pct_core_ok_pava"] = np.round(pava_isotonic(bdf["pct_core_ok_raw"].to_numpy(), wb_all, increasing=True), 2)
        bdf["pct_all10_ok_pava"] = np.round(pava_isotonic(bdf["pct_all10_ok_raw"].to_numpy(), wb_all, increasing=True), 2)
        bdf["pct_dep_le1_pava"] = np.round(pava_isotonic(bdf["pct_dep_le1_raw"].to_numpy(), wb_all, increasing=True), 2)
        bdf["pc_inc_2025_mo"] = bdf["pc_inc_2025_mo"].round(0)
        bdf["fam4_inc_2025_mo"] = bdf["fam4_inc_2025_mo"].round(0)
        bdf["mean_dep_raw"] = bdf["mean_dep_raw"].round(3)
        bdf["pct_core_ok_raw"] = bdf["pct_core_ok_raw"].round(2)
        bdf["pct_all10_ok_raw"] = bdf["pct_all10_ok_raw"].round(2)
        bdf["pct_dep_le1_raw"] = bdf["pct_dep_le1_raw"].round(2)
        rows.append(bdf.drop(columns=["w_sum"]))

    out = pd.concat(rows, ignore_index=True)
    atomic_to_csv(out, out_dir / "d2_apis_capability_curve.csv", index=False)
    # Log capability thresholds
    nat_c = out[out["scope"] == "National"]
    for label, cond in [
        ("E[dep] <= 1.0", nat_c["mean_dep_pava"] <= 1.0),
        ("Core 4-pillar >= 75%", nat_c["pct_core_ok_pava"] >= 75.0),
        ("Dep <= 1 >= 75%", nat_c["pct_dep_le1_pava"] >= 75.0),
    ]:
        hit = nat_c[cond]
        if not hit.empty:
            r0 = hit.iloc[0]
            print(f"  [02] Capability floor ({label}): PHP {r0['pc_inc_2025_mo']:,.0f}/pc/mo (PHP {r0['fam4_inc_2025_mo']:,.0f} 4-pax/mo)")
    return out


def _load_regional_ibtracs_hazard(out_dir: Path) -> dict[int, dict[str, float]]:
    """Aggregate 30-year IBTrACS typhoon hazard from atomic domains to 18 regions (pop-weighted if Census 2024 available)."""
    ib_path = out_dir / "e1_ibtracs_30yr_hazard_112dom.csv"
    if not ib_path.exists():
        return {}
    ib = pd.read_csv(ib_path)
    # Build atomic_domain -> regn_18 lookup from WPROV_TO_ATOMIC_DOMAIN
    dom_to_regn: dict[str, int] = {}
    for code, nm in WPROV_TO_ATOMIC_DOMAIN.items():
        if code in (39, 74, 75, 76, 99, 901, 999):
            continue
        if code in range(801, 818):
            rg = 13
        elif code in (45, 46, 61, 302):
            rg = 18
        elif code == 66:
            rg = 9
        elif code in (7, 36, 38, 70, 87, 88, 98):
            rg = 19
        else:
            # Map via provincial anchors from PSA topology
            prov_regn = {
                28: 1, 29: 1, 33: 1, 55: 1,
                9: 2, 15: 2, 31: 2, 50: 2, 57: 2,
                8: 3, 14: 3, 49: 3, 54: 3, 301: 3, 69: 3, 71: 3, 314: 3, 77: 3,
                10: 4, 21: 4, 34: 4, 56: 4, 312: 4, 58: 4,
                40: 17, 51: 17, 52: 17, 53: 17, 315: 17, 59: 17,
                5: 5, 16: 5, 17: 5, 20: 5, 41: 5, 62: 5,
                4: 6, 6: 6, 19: 6, 30: 6, 310: 6, 79: 6,
                12: 7, 22: 7, 306: 7, 311: 7, 313: 7,
                26: 8, 37: 8, 316: 8, 48: 8, 60: 8, 64: 8, 78: 8,
                72: 9, 73: 9, 317: 9, 83: 9, 97: 9,
                13: 10, 18: 10, 35: 10, 309: 10, 42: 10, 43: 10, 305: 10,
                23: 11, 24: 11, 307: 11, 25: 11, 82: 11, 86: 11,
                47: 12, 63: 12, 308: 12, 65: 12, 80: 12,
                2: 16, 304: 16, 3: 16, 67: 16, 68: 16, 85: 16,
                1: 14, 11: 14, 303: 14, 27: 14, 32: 14, 44: 14, 81: 14,
            }
            rg = prov_regn.get(code, -1)
        if rg > 0:
            dom_to_regn[nm] = rg
            if nm == "NCR":
                dom_to_regn["NCR"] = 13

    ib["regn_18"] = ib["atomic_domain"].map(lambda x: dom_to_regn.get(str(x).upper().strip(), -1))
    ib = ib[ib["regn_18"] > 0].copy()
    if ib.empty:
        return {}
    out: dict[int, dict[str, float]] = {}
    for rg, grp in ib.groupby("regn_18"):
        out[int(rg)] = {
            "tc_hits_30yr": float(grp["tc_hits_30yr"].mean()),
            "typhoon_hits_30yr": float(grp["typhoon_hits_30yr"].mean()),
            "wind_energy_idx": float(grp["wind_energy_idx"].mean()),
        }
    return out


def _build_disaster_coping(d: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    ib_reg = _load_regional_ibtracs_hazard(out_dir)
    has_ib = len(ib_reg) >= 15
    max_we = max((v["wind_energy_idx"] for v in ib_reg.values()), default=1.0)
    max_we = max(max_we, 1e-6)

    # First pass collects raw APIS metrics so we can normalize coping vulnerability cleanly
    pre = []
    for rg in [0] + REGN_18_ORDER:
        if rg == 0:
            sub = d
            nm = "Philippines"
        elif rg == 18:
            sub = d[d["regn_18"].isin([6, 7])]
            nm = REGN_SHORT_MAP[rg]
        else:
            sub = d[d["regn_18"] == rg]
            nm = REGN_SHORT_MAP[rg]
        wp = sub["pop_w"].to_numpy(dtype=float)
        hit = (sub["G16_NAT_DISAS"] == 1).to_numpy(dtype=float)
        evac = (sub["G16A_EVAC"] == 1).to_numpy(dtype=float)
        kit = (sub["G15_KIT"] == 1).to_numpy(dtype=float)
        hit_mask = sub["G16_NAT_DISAS"] == 1
        if hit_mask.sum() >= 10:
            wh = wp[hit_mask]
            unrec = weighted_mean((sub.loc[hit_mask, "G16B_RECOV"] == 2).astype(float), wh) * 100.0
            debt = weighted_mean((sub.loc[hit_mask, "G16C_HELP_A"] == 1).astype(float), wh) * 100.0
            sav = weighted_mean((sub.loc[hit_mask, "G16C_HELP_B"] == 1).astype(float), wh) * 100.0
            kin = weighted_mean((sub.loc[hit_mask, "G16C_HELP_C"] == 1).astype(float), wh) * 100.0
            govt = weighted_mean((sub.loc[hit_mask, "G16C_HELP_D"] == 1).astype(float), wh) * 100.0
        else:
            unrec = debt = sav = kin = govt = np.nan

        pct_hit = weighted_mean(hit, wp) * 100.0
        pct_evac = weighted_mean(evac, wp) * 100.0
        pct_debt_all = weighted_mean(((sub["G16_NAT_DISAS"] == 1) & (sub["G16C_HELP_A"] == 1)).astype(float), wp) * 100.0
        pct_unrec_all = weighted_mean(((sub["G16_NAT_DISAS"] == 1) & (sub["G16B_RECOV"] == 2)).astype(float), wp) * 100.0
        risk_idx_apis = 0.04 * pct_hit + 0.08 * pct_evac + 0.12 * pct_unrec_all + 0.10 * pct_debt_all
        apis_sur = float(np.clip(risk_idx_apis, 0.5, 4.5))
        ib_v = ib_reg.get(rg)
        pre.append({
            "regn": rg, "nm": nm, "n_hh": len(sub), "pct_hit": pct_hit, "pct_evac": pct_evac,
            "pct_kit": weighted_mean(kit, wp) * 100.0, "unrec": unrec, "debt": debt, "sav": sav,
            "kin": kin, "govt": govt, "pct_debt_all": pct_debt_all, "pct_unrec_all": pct_unrec_all,
            "apis_sur": apis_sur,
            "ib_tc": ib_v["tc_hits_30yr"] if ib_v else np.nan,
            "ib_ty": ib_v["typhoon_hits_30yr"] if ib_v else np.nan,
            "ib_we": ib_v["wind_energy_idx"] if ib_v else np.nan,
        })

    # National IBTrACS mean across regions
    reg_wes = [x["ib_we"] for x in pre if x["regn"] != 0 and np.isfinite(x["ib_we"])]
    nat_we = float(np.mean(reg_wes)) if reg_wes else np.nan
    nat_tc = float(np.mean([x["ib_tc"] for x in pre if x["regn"] != 0 and np.isfinite(x["ib_tc"])])) if reg_wes else np.nan
    nat_ty = float(np.mean([x["ib_ty"] for x in pre if x["regn"] != 0 and np.isfinite(x["ib_ty"])])) if reg_wes else np.nan

    rows = []
    for x in pre:
        we = nat_we if x["regn"] == 0 else x["ib_we"]
        tc = nat_tc if x["regn"] == 0 else x["ib_tc"]
        ty = nat_ty if x["regn"] == 0 else x["ib_ty"]
        if has_ib and np.isfinite(we):
            # v2.0 Multi-Hazard Climate Surcharge: 65% 30-yr IBTrACS wind energy + 35% APIS 2022 coping vulnerability
            # (mitigates single-year Typhoon Odette outlier bias while retaining socio-economic fragility!)
            we_norm = float(np.clip(we / max_we, 0.0, 1.0))
            apis_norm = float(np.clip(x["apis_sur"] / 4.5, 0.0, 1.0))
            composite = 0.65 * we_norm + 0.35 * apis_norm
            surcharge_v2 = float(np.clip(0.8 + 3.7 * composite, 0.8, 4.5))
            hazard_src = "IBTrACS_30yr_65pct+APIS22_35pct"
        else:
            surcharge_v2 = x["apis_sur"]
            hazard_src = "APIS22_only_fallback"
        rows.append({
            "regn": x["regn"],
            "region_short": x["nm"],
            "n_hh": x["n_hh"],
            "pct_disaster_hit": round(x["pct_hit"], 2),
            "pct_evacuated": round(x["pct_evac"], 2),
            "pct_has_go_bag": round(x["pct_kit"], 2),
            "pct_unrecovered_given_hit": round(x["unrec"], 2) if np.isfinite(x["unrec"]) else np.nan,
            "pct_debt_coping_given_hit": round(x["debt"], 2) if np.isfinite(x["debt"]) else np.nan,
            "pct_savings_coping_given_hit": round(x["sav"], 2) if np.isfinite(x["sav"]) else np.nan,
            "pct_kin_help_given_hit": round(x["kin"], 2) if np.isfinite(x["kin"]) else np.nan,
            "pct_govt_aid_given_hit": round(x["govt"], 2) if np.isfinite(x["govt"]) else np.nan,
            "pct_debt_shock_all_pop": round(x["pct_debt_all"], 2),
            "pct_unrec_shock_all_pop": round(x["pct_unrec_all"], 2),
            "ibtracs_tc_hits_30yr": round(tc, 1) if np.isfinite(tc) else np.nan,
            "ibtracs_typhoon_hits_30yr": round(ty, 1) if np.isfinite(ty) else np.nan,
            "ibtracs_wind_energy_idx": round(we, 2) if np.isfinite(we) else np.nan,
            "climate_surcharge_apis22_pct": round(x["apis_sur"], 2),
            "climate_surcharge_pct": round(surcharge_v2, 2),
            "hazard_source": hazard_src,
        })
    out = pd.DataFrame(rows)
    atomic_to_csv(out, out_dir / "d2_apis_disaster_coping.csv", index=False)
    print(f"  [02] Disaster coping / climate surcharge: source={out.iloc[0]['hazard_source']} (Bicol={out.loc[out['regn']==5,'climate_surcharge_pct'].iloc[0]:.2f}%, C.Visayas={out.loc[out['regn']==7,'climate_surcharge_pct'].iloc[0]:.2f}%)")
    return out


def _build_trends_19_22(depdev_dir: Path, d22: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    d_root = Path(depdev_dir)
    rows = []

    def _safe_read(p: Path, cols: list[str]) -> pd.DataFrame:
        avail = pd.read_csv(p, nrows=1).columns.tolist()
        cmap = {c.upper(): c for c in avail}
        use = [cmap[c.upper()] for c in cols if c.upper() in cmap]
        df = pd.read_csv(p, usecols=use, low_memory=False)
        df.columns = [c.upper() for c in df.columns]
        for c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        return df

    # 2019 (RTJ uses JQ2/JQ3/JQ6; RTK uses WSQ1/WSQ11A/WSQ15)
    h19 = _safe_read(d_root / "APIS PUF 2019 Household.CSV", ["REG", "HHID", "RFACT", "FSIZE", "CHLD_6_11", "CHLD_12_15", "EDUC_6_11", "EDUC_12_15"])
    j19 = _safe_read(d_root / "APIS PUF 2019 RTJ - Housing.CSV", ["REG", "HHID", "JQ2", "JQ3", "JQ6"])
    k19 = _safe_read(d_root / "APIS PUF 2019 RTK - Water and Sanitation.CSV", ["REG", "HHID", "WSQ1", "WSQ11A", "WSQ15"])
    m19 = h19.merge(j19, on=["REG", "HHID"], how="left").merge(k19, on=["REG", "HHID"], how="left")
    w19 = (m19["RFACT"] * m19["FSIZE"]).to_numpy(dtype=float)
    oosc19 = ((m19["CHLD_6_11"].fillna(0) - m19["EDUC_6_11"].fillna(0)).clip(lower=0) + (m19["CHLD_12_15"].fillna(0) - m19["EDUC_12_15"].fillna(0)).clip(lower=0)) == 0
    rows.append({
        "year": 2019,
        "n_hh": len(m19),
        "pct_strong_shelter": round(weighted_mean((m19["JQ2"].isin([1, 2, 3]) & m19["JQ3"].isin([1, 2, 3, 4])).astype(float), w19) * 100.0, 2),
        "pct_electricity": round(weighted_mean((m19["JQ6"] == 1).astype(float), w19) * 100.0, 2),
        "pct_improved_water": round(weighted_mean(m19["WSQ1"].isin([11, 12, 13, 14, 21, 31, 41, 72, 91]).astype(float), w19) * 100.0, 2),
        "pct_private_improved_toilet": round(weighted_mean((m19["WSQ11A"].isin([11, 12, 13, 21, 22, 31]) & (m19["WSQ15"] != 1)).astype(float), w19) * 100.0, 2),
        "pct_zero_oosc_6_15": round(weighted_mean(oosc19.astype(float), w19) * 100.0, 2),
    })

    # 2020 (RTI uses I2/I3/I7 for electricity)
    h20 = _safe_read(d_root / "APIS PUF 2020 Household.CSV", ["REG", "HHID", "RFACT", "FSIZE", "CHLD_6_11", "CHLD_12_15", "EDUC_6_11", "EDUC_12_15"])
    i20 = _safe_read(d_root / "APIS PUF 2020 RTI - Housing.CSV", ["REG", "HHID", "I2", "I3", "I7"])
    j20 = _safe_read(d_root / "APIS PUF 2020 RTJ - Water Sanitation and Hygiene.CSV", ["REG", "HHID", "WS1", "WS11A", "WS15"])
    m20 = h20.merge(i20, on=["REG", "HHID"], how="left").merge(j20, on=["REG", "HHID"], how="left")
    w20 = (m20["RFACT"] * m20["FSIZE"]).to_numpy(dtype=float)
    oosc20 = ((m20["CHLD_6_11"].fillna(0) - m20["EDUC_6_11"].fillna(0)).clip(lower=0) + (m20["CHLD_12_15"].fillna(0) - m20["EDUC_12_15"].fillna(0)).clip(lower=0)) == 0
    rows.append({
        "year": 2020,
        "n_hh": len(m20),
        "pct_strong_shelter": round(weighted_mean((m20["I2"].isin([1, 2, 3]) & m20["I3"].isin([1, 2, 3, 4])).astype(float), w20) * 100.0, 2),
        "pct_electricity": round(weighted_mean((m20["I7"] == 1).astype(float), w20) * 100.0, 2),
        "pct_improved_water": round(weighted_mean(m20["WS1"].isin([11, 12, 13, 14, 21, 31, 41, 72, 91]).astype(float), w20) * 100.0, 2),
        "pct_private_improved_toilet": round(weighted_mean((m20["WS11A"].isin([11, 12, 13, 21, 22, 31]) & (m20["WS15"] != 1)).astype(float), w20) * 100.0, 2),
        "pct_zero_oosc_6_15": round(weighted_mean(oosc20.astype(float), w20) * 100.0, 2),
    })

    # 2022
    w22 = d22["pop_w"].to_numpy(dtype=float)
    oosc22 = ((d22["CHLD_6_11"].fillna(0) - d22["EDUC_6_11"].fillna(0)).clip(lower=0) + (d22["CHLD_12_15"].fillna(0) - d22["EDUC_12_15"].fillna(0)).clip(lower=0)) == 0
    rows.append({
        "year": 2022,
        "n_hh": len(d22),
        "pct_strong_shelter": round(weighted_mean((d22["I2"].isin([1, 2, 3]) & d22["I3"].isin([1, 2, 3, 4])).astype(float), w22) * 100.0, 2),
        "pct_electricity": round(weighted_mean((d22["I8"] == 1).astype(float), w22) * 100.0, 2),
        "pct_improved_water": round(weighted_mean(d22["WS1"].isin([11, 12, 13, 14, 21, 31, 41, 72, 91]).astype(float), w22) * 100.0, 2),
        "pct_private_improved_toilet": round(weighted_mean((d22["WS11A"].isin([11, 12, 13, 21, 22, 31]) & (d22["WS15"] != 1)).astype(float), w22) * 100.0, 2),
        "pct_zero_oosc_6_15": round(weighted_mean(oosc22.astype(float), w22) * 100.0, 2),
    })
    out = pd.DataFrame(rows)
    atomic_to_csv(out, out_dir / "d2_apis_dls_trends_19_22.csv", index=False)
    return out


def _write_jmp_wash_calibration(out_dir: Path, df_nat: pd.DataFrame) -> None:
    """Cross-calibrate APIS 2022 WASH indicators against live WHO/UNICEF JMP & nutrition series (WB WDI API)."""
    jmp_p = out_dir / "e1_wb_jmp_wash_nutrition_phl.csv"
    if not jmp_p.exists():
        return
    jmp = pd.read_csv(jmp_p)
    nat_map = {str(r["indicator"]): r for _, r in df_nat.iterrows()}

    def _latest(ind: str, yr_pref: int | None = None) -> tuple[int | None, float | None]:
        sub = jmp[jmp["indicator_id"] == ind].sort_values("year", ascending=False)
        if sub.empty:
            return None, None
        if yr_pref is not None:
            m = sub[sub["year"] == yr_pref]
            if not m.empty:
                return int(m.iloc[0]["year"]), float(m.iloc[0]["value_pct"])
        return int(sub.iloc[0]["year"]), float(sub.iloc[0]["value_pct"])

    specs = [
        ("Safely Managed Water (National)", "dls_safe_water", "achieved_pop_pct", "SH.H2O.SMDW.ZS", 2022),
        ("Safely Managed Water (Urban)", "dls_safe_water", "achieved_urban_pct", "SH.H2O.SMDW.UR.ZS", 2022),
        ("Safely Managed Water (Rural)", "dls_safe_water", "achieved_rural_pct", "SH.H2O.SMDW.RU.ZS", 2022),
        ("Safely Managed Sanitation (National)", "dls_sanitation_hygiene", "achieved_pop_pct", "SH.STA.SMSS.ZS", 2022),
        ("Safely Managed Sanitation (Urban)", "dls_sanitation_hygiene", "achieved_urban_pct", "SH.STA.SMSS.UR.ZS", 2022),
        ("Safely Managed Sanitation (Rural)", "dls_sanitation_hygiene", "achieved_rural_pct", "SH.STA.SMSS.RU.ZS", 2022),
        ("Basic Hygiene Access (National)", "dls_sanitation_hygiene", "achieved_pop_pct", "SH.STA.HYGN.ZS", 2022),
        ("Child Stunting Under-5 (Context)", None, None, "SH.STA.STNT.ZS", None),
        ("Child Wasting Under-5 (Context)", None, None, "SH.STA.WAST.ZS", None),
        ("Anemia Women 15-49 (Context)", None, None, "SH.ANM.ALLW.ZS", None),
    ]
    rows = []
    for label, apis_key, apis_col, wb_ind, yr_pref in specs:
        yr_22, val_22 = _latest(wb_ind, yr_pref)
        yr_lat, val_lat = _latest(wb_ind, None)
        apis_val = float(nat_map[apis_key][apis_col]) if (apis_key and apis_key in nat_map and apis_col in nat_map[apis_key]) else np.nan
        gap_pp = round(apis_val - val_22, 2) if (np.isfinite(apis_val) and val_22 is not None) else np.nan
        rows.append({
            "indicator_label": label,
            "wb_indicator_id": wb_ind,
            "apis_2022_pct": round(apis_val, 2) if np.isfinite(apis_val) else np.nan,
            "jmp_match_year": yr_22 if yr_22 is not None else np.nan,
            "jmp_match_pct": round(val_22, 2) if val_22 is not None else np.nan,
            "apis_minus_jmp_pp": gap_pp,
            "wb_latest_year": yr_lat if yr_lat is not None else np.nan,
            "wb_latest_pct": round(val_lat, 2) if val_lat is not None else np.nan,
        })
    out = pd.DataFrame(rows)
    atomic_to_csv(out, out_dir / "d2_jmp_wash_calibration.csv", index=False)
    print(f"[02] Wrote d2_jmp_wash_calibration.csv ({len(out)} rows vs live WB/JMP PHL)")


def _write_ndhs_crosscheck(out_dir: Path, d: pd.DataFrame) -> None:
    """Cross-validate APIS 2022 DLS pillars against NDHS 2022 (DHS Program) weighted aggregates, national + 18 regions."""
    nd_p = out_dir / "e1_ndhs_2022_regional_indicators.csv"
    if not nd_p.exists():
        return
    nd = pd.read_csv(nd_p)
    nd = nd[nd["area"] == "Total"].set_index(["indicator", "regn"])
    pairs = [
        ("Durable shelter materials", "dls_shelter_mat", d["dls_shelter_mat"], "finished_all3", ""),
        ("Safe/basic water", "dls_safe_water", d["dls_safe_water"], "water_basic", "APIS also requires sufficiency; NDHS basic = improved and <=30 min"),
        ("Sanitation + hygiene", "dls_sanitation_hygiene", d["dls_sanitation_hygiene"], "sanitation_hygiene", ""),
        ("Electricity", "I8_electricity", (d["I8"] == 1).astype(float), "electricity", ""),
        ("Electricity + fridge", "dls_energy_appliance", d["dls_energy_appliance"], "elec_fridge", ""),
        ("Sleeping density", "dls_bed_density_ok", d["dls_bed_density_ok"], "sleeping_density_ok", ""),
        ("PhilHealth coverage", "G13_PHEALTH_covered", d["G13_PHEALTH"].isin([1, 2]).astype(float), "philhealth_covered", "unit differs: APIS household vs NDHS persons"),
    ]
    w_all = d["pop_w"].to_numpy(dtype=float)
    st_all = d["REG"].astype(int).to_numpy()
    cl_all = d["psu_id"].to_numpy()
    regn_all = d["regn_18"].to_numpy()
    rows = []
    for pillar, a_key, a_ser, n_key, note in pairs:
        v_all = a_ser.to_numpy(dtype=float)
        for rg in [0] + list(REGN_18_ORDER):
            if rg == 0:
                m = np.ones(len(d), dtype=bool)
            elif rg == 18:
                m = np.isin(regn_all, [6, 7])
            else:
                m = regn_all == rg
            ok = m & np.isfinite(v_all) & np.isfinite(w_all) & (w_all > 0)
            if not ok.any() or (n_key, rg) not in nd.index:
                continue
            a_val = weighted_mean(v_all[ok], w_all[ok]) * 100.0
            a_se = taylor_se_ratio(v_all[ok] * w_all[ok], w_all[ok], st_all[ok], cl_all[ok]) * 100.0
            nr = nd.loc[(n_key, rg)]
            n_val, n_se = float(nr["value_pct"]), float(nr["se_pp"])
            gap = a_val - n_val
            se_gap = float(np.sqrt(a_se ** 2 + n_se ** 2)) if np.isfinite(n_se) else np.nan
            z = gap / se_gap if (np.isfinite(se_gap) and se_gap > 0) else np.nan
            rows.append({
                "pillar": pillar, "apis_indicator": a_key, "ndhs_indicator": n_key, "regn": rg,
                "region_short": "Philippines" if rg == 0 else REGN_SHORT_MAP[rg],
                "apis_2022_pct": round(a_val, 2), "apis_se_pp": round(a_se, 2),
                "ndhs_2022_pct": round(n_val, 2) if np.isfinite(n_val) else np.nan, "ndhs_se_pp": round(n_se, 2) if np.isfinite(n_se) else np.nan,
                "gap_pp": round(gap, 2) if np.isfinite(gap) else np.nan,
                "z_gap": round(z, 2) if np.isfinite(z) else np.nan,
                "significant_5pct": int(abs(z) > 1.96) if np.isfinite(z) else 0,
                "region_rank_spearman": np.nan, "note": note,
            })
    out = pd.DataFrame(rows)
    for pillar in out["pillar"].unique():
        sub = out[(out["pillar"] == pillar) & (out["regn"] != 0)]
        rho = sub["apis_2022_pct"].corr(sub["ndhs_2022_pct"], method="spearman") if len(sub) >= 5 else np.nan
        out.loc[out["pillar"] == pillar, "region_rank_spearman"] = round(float(rho), 3) if np.isfinite(rho) else np.nan
        nat = out[(out["pillar"] == pillar) & (out["regn"] == 0)].iloc[0]
        print(f"[02] NDHS vs APIS {pillar}: APIS {nat['apis_2022_pct']:.1f}% vs NDHS {nat['ndhs_2022_pct']:.1f}% (gap {nat['gap_pp']:+.1f} pp), regional Spearman {rho:.2f}")
    atomic_to_csv(out, out_dir / "d2_ndhs_apis_crosscheck.csv", index=False)
    print(f"[02] Wrote d2_ndhs_apis_crosscheck.csv ({len(out)} rows)")


def _write_nea_electrification_crosscheck(out_dir: Path, d: pd.DataFrame) -> None:
    """Cross-check NEA 2025 121-EC electrification status against APIS 2022 and NDHS 2022 electricity access."""
    nea_p = out_dir / "e1_nea_ec_2024_2025.csv"
    if not nea_p.exists():
        return
    nea = pd.read_csv(nea_p)
    # Direct APIS 2022 electricity access (I8 == 1), harmonized to 18 regions (NIR = pooled W/C Visayas)
    elec_v = (d["I8"] == 1).astype(float).to_numpy()
    w_all = d["pop_w"].to_numpy(dtype=float)
    rg_all = d["regn_18"].to_numpy()
    apis_map: dict[int, float] = {}
    for rg in [0] + list(REGN_18_ORDER):
        m = np.ones(len(d), dtype=bool) if rg == 0 else (np.isin(rg_all, [6, 7]) if rg == 18 else (rg_all == rg))
        ok = m & np.isfinite(elec_v) & np.isfinite(w_all) & (w_all > 0)
        if ok.any():
            apis_map[rg] = weighted_mean(elec_v[ok], w_all[ok]) * 100.0

    ndhs_map: dict[int, float] = {}
    nd_p = out_dir / "e1_ndhs_2022_regional_indicators.csv"
    if nd_p.exists():
        nd = pd.read_csv(nd_p)
        nd_e = nd[(nd["indicator"] == "electricity") & (nd["area"] == "Total")]
        ndhs_map = {int(r["regn"]): float(r["value_pct"]) for _, r in nd_e.iterrows()}

    rows = []
    for _, r in nea.iterrows():
        rg = int(r["regn"])
        nea_pct = float(r["energization_pct_2025"])
        a_val = apis_map.get(rg, np.nan)
        n_val = ndhs_map.get(rg, np.nan)
        if rg == 0:
            scope_note = "NEA 121 rural ECs (excl. NCR/Meralco & private DUs) vs all-Philippines APIS/NDHS"
        elif rg == 9:
            scope_note = "NEA 2025 includes Sulu/Siasi ECs (post-2024 SC ruling); 2022 APIS/NDHS kept Sulu in BARMM"
        elif rg == 19:
            scope_note = "2022 APIS/NDHS included Sulu; NEA 2025 excludes Sulu/Siasi ECs"
        elif rg == 18:
            scope_note = "APIS/NDHS 2022 NIR = pooled W. & C. Visayas proxy (pre-RA 12000)"
        else:
            scope_note = "NEA EC franchise subset of region (excludes private DUs)"
        rows.append({
            "regn": rg,
            "region_short": str(r["region_short"]),
            "island_group": str(r["island_group"]),
            "n_ecs": int(r["n_ecs"]),
            "potential_conn_2025": int(r["potential_conn_2025"]),
            "served_conn_2025": int(r["served_conn_2025"]),
            "unserved_conn_2025": int(r["unserved_conn_2025"]),
            "nea_2025_energization_pct": round(nea_pct, 2),
            "apis_2022_elec_pct": round(a_val, 2) if np.isfinite(a_val) else np.nan,
            "ndhs_2022_elec_pct": round(n_val, 2) if np.isfinite(n_val) else np.nan,
            "gap_apis_minus_nea_pp": round(a_val - nea_pct, 2) if np.isfinite(a_val) else np.nan,
            "gap_ndhs_minus_nea_pp": round(n_val - nea_pct, 2) if np.isfinite(n_val) else np.nan,
            "spearman_nea_apis": np.nan,
            "spearman_nea_ndhs": np.nan,
            "scope_note": scope_note,
        })
    out = pd.DataFrame(rows)
    r_sub = out[out["regn"] != 0]
    rho_a = r_sub["nea_2025_energization_pct"].corr(r_sub["apis_2022_elec_pct"], method="spearman") if r_sub["apis_2022_elec_pct"].notna().sum() >= 5 else np.nan
    rho_n = r_sub["nea_2025_energization_pct"].corr(r_sub["ndhs_2022_elec_pct"], method="spearman") if r_sub["ndhs_2022_elec_pct"].notna().sum() >= 5 else np.nan
    out["spearman_nea_apis"] = round(float(rho_a), 3) if np.isfinite(rho_a) else np.nan
    out["spearman_nea_ndhs"] = round(float(rho_n), 3) if np.isfinite(rho_n) else np.nan
    atomic_to_csv(out, out_dir / "d2_nea_electrification_crosscheck.csv", index=False)
    barmm = out.loc[out["regn"] == 19].iloc[0]
    zamb = out.loc[out["regn"] == 9].iloc[0]
    tot = out.loc[out["regn"] == 0].iloc[0]
    print(f"[02] NEA 121-EC vs APIS/NDHS: {tot['unserved_conn_2025']/1e6:.2f}M unserved EC conns (91.51% served); BARMM={barmm['nea_2025_energization_pct']:.2f}%, Zamboanga={zamb['nea_2025_energization_pct']:.2f}%; Spearman(NEA,APIS)={rho_a:.2f}, Spearman(NEA,NDHS)={rho_n:.2f}")


def main() -> None:
    args = parse_cli("Stage 2: APIS 2019-2022 Rao-Min DLS Scorecard, PAVA Capability Curves & Disaster Audit.")
    depdev_dir, out_dir = resolve_dirs(args.depdev_dir, args.out_dir)
    df22 = load_apis_2022_bundle(depdev_dir)
    print(f"[02] Loaded APIS 2022 bundle: N={len(df22):,} HHs, K5 valid={df22['K5'].notna().sum():,}")
    d = _score_apis_2022(df22)
    df_nat, df_reg = _build_scorecards(d, out_dir)
    _build_capability_curves(d, out_dir)
    df_dis = _build_disaster_coping(d, out_dir)
    _build_trends_19_22(depdev_dir, d, out_dir)
    _write_jmp_wash_calibration(out_dir, df_nat)
    _write_ndhs_crosscheck(out_dir, d)
    _write_nea_electrification_crosscheck(out_dir, d)
    print("[02] National DLS core ok:", df_nat.loc[df_nat["indicator"] == "dls_core_ok", "achieved_pop_pct"].iloc[0], "%")
    print("[02] National disaster hit:", df_dis.loc[df_dis["regn"] == 0, "pct_disaster_hit"].iloc[0], "%, climate surcharge:", df_dis.loc[df_dis["regn"] == 0, "climate_surcharge_pct"].iloc[0], "%")


if __name__ == "__main__":
    main()
