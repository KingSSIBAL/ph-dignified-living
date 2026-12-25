# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "pandas>=2.2",
#   "numpy>=1.26",
#   "matplotlib>=3.8",
# ]
# ///
"""Stage 8 (v2.0): Render all 16 300-DPI figures directly from data/fetched/*.csv & simplified GeoJSON."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dls_io import atomic_path, external_cache_dir, parse_cli, resolve_dirs

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Segoe UI", "Arial", "DejaVu Sans"],
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#cbd5e1",
    "axes.axisbelow": True,
    "axes.grid": True,
    "grid.color": "#e2e8f0",
    "grid.linestyle": "--",
    "grid.alpha": 0.7,
    "figure.facecolor": "white",
})

NAVY, BLUE, TEAL, AMBER, CORAL, SLATE, PURPLE = "#0f172a", "#0284c7", "#0d9488", "#d97706", "#dc2626", "#64748b", "#7c3aed"
HALO = [pe.withStroke(linewidth=2.5, foreground="white")]


def _save(fig, fig_dir: Path, name: str) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    out = fig_dir / name
    with atomic_path(out) as tmp:
        fig.savefig(tmp, format="png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"  [08] Rendered {name}")


def fig1_ladder(d: Path, fd: Path) -> None:
    df = pd.read_csv(d / "d4_living_standards_ladder.csv")
    r_df = pd.read_csv(d / "d4_regional_dignity_shortfall.csv").sort_values("p0_dlf_inc_pct", ascending=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.6), gridspec_kw={"width_ratios": [1.05, 1.2]})
    inc = df[df["metric"] == "PCINC"]
    yrs = [2021, 2023, 2025]
    x = np.arange(len(yrs))
    rungs = [
        ("R1_Subsistence", "Below PSA Food Line", CORAL),
        ("R2_Official_Poor", "PSA FT to Poverty Line", "#f97316"),
        ("R3_Sub_Dignity", "Sub-Dignity (PSA PT to DLF)", AMBER),
        ("R4_Dignified_Exposed", "Dignified but Shock-Exposed", BLUE),
        ("R5_Shock_Resilient", "Shock-Resilient / Secure Middle+", TEAL),
    ]
    bot = np.zeros(len(yrs))
    for rk, lbl, col in rungs:
        vals = np.array([float(inc[(inc["year"] == y) & (inc["rung"] == rk)]["share_pop_pct"].iloc[0]) for y in yrs])
        ax1.bar(x, vals, bottom=bot, width=0.58, color=col, edgecolor="white", linewidth=0.8, label=lbl)
        for i, v in enumerate(vals):
            if v >= 5.5:
                ax1.text(x[i], bot[i] + v / 2.0, f"{v:.1f}%", ha="center", va="center", fontsize=8.3, fontweight="bold", color="white")
        bot += vals
    ax1.set_xticks(x); ax1.set_xticklabels([str(y) for y in yrs], fontweight="bold")
    ax1.set_ylim(0, 104); ax1.set_ylabel("Share of Population (%)", fontweight="bold")
    ax1.set_title("A. 5-Rung Living Standards Ladder (PCINC)", loc="left", fontsize=10.8, fontweight="bold", pad=10)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False, fontsize=7.8)

    y_pos = np.arange(len(r_df))
    ax2.barh(y_pos, r_df["p0_srl_inc_pct"], color="#cbd5e1", height=0.68, label="Below Shock-Resilient Line")
    ax2.barh(y_pos, r_df["p0_dlf_inc_pct"], color=BLUE, height=0.68, label="Below Dignified Living Floor")
    ax2.barh(y_pos, r_df["p0_psa_inc_pct"], color=CORAL, height=0.68, label="Below Official PSA PT")
    ax2.set_yticks(y_pos); ax2.set_yticklabels(r_df["region_short"], fontsize=8.1)
    ax2.set_xlabel("Population Share (%)", fontweight="bold", labelpad=4)
    ax2.set_title("B. 2025 Regional Dignity Shortfall vs Official Poverty", loc="left", fontsize=10.8, fontweight="bold", pad=10)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, frameon=False, fontsize=7.6)

    fig.suptitle("Philippine Living Standards Ladder (v2.0): Official Poverty vs. Dignified Living Shortfalls", x=0.02, y=1.02, ha="left", fontsize=12.4, fontweight="bold", color=NAVY)
    fig.text(0.02, 0.965, "FIES 2021-2025 (N = 499,213 HHs, MEM_RFACT-weighted, theta = 0.73). Exact PSA tab16 anchor: 9.73% (2025). Includes MWSS-RO 2025 tariffs.", fontsize=8.4, color=SLATE)
    fig.tight_layout(rect=[0, 0.04, 1, 0.95])
    _save(fig, fd, "fig1_living_standards_ladder.png")


def fig2_pillars(d: Path, fd: Path) -> None:
    ns = pd.read_csv(d / "d3_national_pillar_summary.csv")
    ak = pd.read_csv(d / "d3_anker_vs_bottomup_crosscheck.csv")
    pil = ns[ns["pillar_key"].str.startswith("p")].sort_values("national_4pax_mo", ascending=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.5), gridspec_kw={"width_ratios": [1.25, 1.0]})
    y = np.arange(len(pil)); h = 0.36
    ax1.barh(y + h / 2, pil["urban_4pax_mo"], height=h, color=BLUE, label="Urban (4-pax)")
    ax1.barh(y - h / 2, pil["rural_4pax_mo"], height=h, color=TEAL, label="Rural (4-pax)")
    for i, (_, r) in enumerate(pil.iterrows()):
        ax1.text(max(r["urban_4pax_mo"], r["rural_4pax_mo"]) + 120, y[i], f"PHP {r['national_4pax_mo']:,.0f} ({r['share_of_dlf_pct']:.1f}%)", va="center", fontsize=7.6, color=NAVY, path_effects=HALO)
    ax1.set_yticks(y); ax1.set_yticklabels([lbl.split(". ", 1)[1] for lbl in pil["pillar_label"]], fontsize=8.1)
    ax1.set_xlim(0, pil["urban_4pax_mo"].max() * 1.30)
    ax1.set_xlabel("Monthly Cost (2025 PHP, 4-Person Family)", fontweight="bold")
    ax1.set_title("A. 10-Pillar Dignified Living Floor Composition", loc="left", fontsize=10.8, fontweight="bold", pad=10)
    ax1.legend(loc="lower right", frameon=False, fontsize=8.2)

    ak_r = ak.groupby(["regn", "region_short"], as_index=False).apply(
        lambda g: pd.Series({"bu": np.average(g["bottomup_dlf_4_mo"], weights=g["pop_w_m"]), "an": np.average(g["anker_dlf_4_mo"], weights=g["pop_w_m"])}),
        include_groups=False,
    ).sort_values("bu", ascending=True)
    yr = np.arange(len(ak_r))
    ax2.scatter(ak_r["an"], yr, color=AMBER, s=50, zorder=4, label="Strict Anker NFNH Cross-Check")
    ax2.scatter(ak_r["bu"], yr, color=NAVY, s=50, zorder=5, label="10-Pillar Bottom-Up DLF")
    for i, (_, r) in enumerate(ak_r.iterrows()):
        ax2.plot([r["an"], r["bu"]], [yr[i], yr[i]], color=SLATE, linewidth=1.2, alpha=0.6)
    ax2.set_yticks(yr); ax2.set_yticklabels(ak_r["region_short"], fontsize=8.0)
    ax2.set_xlabel("Monthly 4-Pax Budget (2025 PHP)", fontweight="bold")
    ax2.set_title("B. Bottom-Up DLF vs Strict Anker Cross-Check", loc="left", fontsize=10.8, fontweight="bold", pad=10)
    ax2.legend(loc="lower right", frameon=False, fontsize=8.0)

    nat_tot = float(ns.loc[ns["pillar_key"] == "dlf_4_owner_mo", "national_4pax_mo"].iloc[0])
    fig.suptitle(f"Monthly Dignified Budget Breakdown: PHP {nat_tot:,.0f}/mo Nationally (4-Person Family, 2025)", x=0.02, y=1.02, ha="left", fontsize=12.4, fontweight="bold", color=NAVY)
    fig.text(0.02, 0.965, "2025 regional utility & signed MWSS-RO water tariffs, LTFRB multimodal/RA 11314 fares, and RA 8976 PDRI-2018 food costs.", fontsize=8.4, color=SLATE)
    fig.tight_layout(rect=[0, 0.02, 1, 0.95])
    _save(fig, fd, "fig2_dignified_basket_10pillars.png")


def fig3_apis_dls(d: Path, fd: Path) -> None:
    nat = pd.read_csv(d / "d2_apis_dls_national.csv")
    cv = pd.read_csv(d / "d2_apis_capability_curve.csv")
    ind = nat[nat["indicator"].str.startswith("dls_") & (~nat["indicator"].isin(["dls_core_ok", "dls_dep_le1", "dls_all_10_ok"]))].sort_values("achieved_pop_pct")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), gridspec_kw={"width_ratios": [1.1, 1.0]})
    y = np.arange(len(ind))
    ax1.barh(y, ind["achieved_pop_pct"], color=TEAL, height=0.62, label="Achieved (%)")
    ax1.barh(y, ind["deprived_pop_pct"], left=ind["achieved_pop_pct"], color="#fee2e2", edgecolor=CORAL, linewidth=0.5, height=0.62, label="Deprived (%)")
    for i, (_, r) in enumerate(ind.iterrows()):
        ax1.text(r["achieved_pop_pct"] - 2.0, y[i], f"{r['achieved_pop_pct']:.1f}%", va="center", ha="right", fontsize=7.8, fontweight="bold", color="white")
    ax1.set_yticks(y); ax1.set_yticklabels([l.split(" (")[0] for l in ind["label"]], fontsize=8.1)
    ax1.set_xlim(0, 102); ax1.set_xlabel("Share of Population (%)", fontweight="bold")
    ax1.set_title("A. 10-Indicator Rao-Min DLS Scorecard (APIS 2022)", loc="left", fontsize=10.8, fontweight="bold", pad=10)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False, fontsize=8.0)

    for sc, col, ls in [("National", NAVY, "-"), ("Urban", BLUE, "--"), ("Rural", CORAL, "-.")]:
        sub = cv[cv["scope"] == sc]
        ax2.plot(sub["fam4_inc_2025_mo"] / 1000.0, sub["pct_dep_le1_pava"], color=col, linestyle=ls, linewidth=2.2, label=f"{sc} (<=1 of 10 Deprivations)")
    ax2.axhline(75.0, color=AMBER, linestyle=":", linewidth=1.4, label="75% Dignity Capability Target")
    ax2.set_xlim(0, 65); ax2.set_ylim(0, 90)
    ax2.set_xlabel("Monthly 4-Pax Equivalent Income (PHP Thousands, 2025)", fontweight="bold")
    ax2.set_ylabel("Pop. Achieving <=1 DLS Deprivation (%)", fontweight="bold")
    ax2.set_title("B. Monotone PAVA Deprivation-Free Capability Curve", loc="left", fontsize=10.8, fontweight="bold", pad=10)
    ax2.legend(loc="lower right", frameon=False, fontsize=8.0)

    fig.suptitle("Material Deprivation in APIS 2022: Only 16.7% Meet All 10 DLS Indicators", x=0.02, y=1.02, ha="left", fontsize=12.4, fontweight="bold", color=NAVY)
    fig.text(0.02, 0.965, "APIS 2022 (N = 43,517 HHs). Companion outputs include Alkire-Foster (2011) multidimensional M0 headcount-intensity indices.", fontsize=8.4, color=SLATE)
    fig.tight_layout(rect=[0, 0.02, 1, 0.95])
    _save(fig, fd, "fig3_apis_dls_capability_curves.png")


def fig4_living_wage(d: Path, fd: Path) -> None:
    lw = pd.read_csv(d / "d6_regional_living_wage.csv").sort_values("daily_lw_emp_fte_26d", ascending=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.8), gridspec_kw={"width_ratios": [1.3, 0.95]})
    y = np.arange(len(lw))
    ax1.barh(y, lw["daily_lw_1fte_26d"], height=0.66, color="#e2e8f0", label="Single-Earner Gross LW (1.0 FTE)")
    ax1.barh(y, lw["daily_lw_emp_fte_26d"], height=0.66, color=BLUE, label="Empirical-FTE Gross LW (Anker)")
    ax1.scatter(lw["nwpc_2025_daily_php"], y, color=CORAL, marker="D", s=46, zorder=5, label="2025 NWPC Min. Wage (High Tier)")
    ax1.set_yticks(y); ax1.set_yticklabels(lw["region_short"], fontsize=8.1)
    ax1.set_xlabel("Daily Wage (2025 PHP, 26.08 Workdays/Month)", fontweight="bold")
    ax1.set_title("A. Regional Gross Living Wage vs NWPC Minimum", loc="left", fontsize=10.8, fontweight="bold", pad=10)
    ax1.legend(loc="lower right", frameon=False, fontsize=7.8)

    tot_w = lw["pop_w_m"].to_numpy()
    nat_emp = {c: np.average(lw[c], weights=tot_w) for c in ["net_dlf_4_mo_php", "empirical_fte_workers", "sss_ee_mo", "philhealth_ee_mo", "pagibig_ee_mo", "train_tax_mo", "employer_cost_emp_fte_mo", "gross_lw_emp_fte_mo"]}
    net_per_w = nat_emp["net_dlf_4_mo_php"] / nat_emp["empirical_fte_workers"]
    cats = ["Take-Home\n(Dignified Net)", "SSS EE\n(5% MSC)", "PhilHealth EE\n(2.5%)", "Pag-IBIG EE\n(Cap 200)", "TRAIN Tax\n(2023+)", "Employer\nStatutory"]
    vals = [net_per_w, nat_emp["sss_ee_mo"], nat_emp["philhealth_ee_mo"], nat_emp["pagibig_ee_mo"], nat_emp["train_tax_mo"], nat_emp["employer_cost_emp_fte_mo"] - nat_emp["gross_lw_emp_fte_mo"]]
    bars = ax2.bar(np.arange(len(cats)), vals, color=[TEAL, BLUE, PURPLE, AMBER, CORAL, SLATE], width=0.62)
    for b, v in zip(bars, vals):
        ax2.text(b.get_x() + b.get_width() / 2, v + 220, f"PHP {v:,.0f}", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=NAVY)
    ax2.set_xticks(np.arange(len(cats))); ax2.set_xticklabels(cats, fontsize=7.5)
    ax2.set_ylim(0, max(vals) * 1.18); ax2.set_ylabel("Monthly Amount per Worker (2025 PHP)", fontweight="bold")
    ax2.set_title("B. 2025 Statutory Tax & Social Contribution Wedge", loc="left", fontsize=10.8, fontweight="bold", pad=10)

    fig.suptitle("Regional Living Wages vs Official Minimum Wages (2025 RA 11199 / 11223 / HDMF 460 / TRAIN)", x=0.02, y=1.02, ha="left", fontsize=12.4, fontweight="bold", color=NAVY)
    fig.text(0.02, 0.965, "Cross-validated against PSA 2024 OWS & Anker/GLWC June 2026 Rural Ilocos Sur benchmark (Gross LW PHP 19,066/mo).", fontsize=8.4, color=SLATE)
    fig.tight_layout(rect=[0, 0.02, 1, 0.95])
    _save(fig, fd, "fig4_living_wage_vs_nwpc.png")


def fig5_earnings(d: Path, fd: Path) -> None:
    wa = pd.read_csv(d / "d6_wage_audit_by_sector_occ.csv")
    occ = wa[wa["panel"] == "Occupation"].sort_values("pct_below_lw_emp_fte", ascending=True)
    reg = wa[wa["panel"] == "Region"].sort_values("pct_below_lw_emp_fte", ascending=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.6))
    y1 = np.arange(len(occ))
    ax1.barh(y1, occ["pct_below_lw_emp_fte"], color=BLUE, height=0.62, label="< Empirical-FTE Living Wage")
    ax1.barh(y1, occ["pct_below_nwpc"], color=CORAL, height=0.62, label="< Regional NWPC Min. Wage")
    for i, (_, r) in enumerate(occ.iterrows()):
        ax1.text(r["pct_below_lw_emp_fte"] + 1.2, y1[i], f"{r['pct_below_lw_emp_fte']:.1f}%", va="center", fontsize=7.6, color=NAVY)
    ax1.set_yticks(y1); ax1.set_yticklabels(occ["group_key"], fontsize=8.1)
    ax1.set_xlim(0, 108); ax1.set_xlabel("Share of Wage Earners (%)", fontweight="bold")
    ax1.set_title("A. By Major Occupation (PSOC)", loc="left", fontsize=10.8, fontweight="bold", pad=10)
    ax1.legend(loc="lower right", frameon=False, fontsize=7.8)

    y2 = np.arange(len(reg))
    ax2.barh(y2, reg["pct_below_lw_emp_fte"], color=AMBER, height=0.62, label="< Empirical-FTE Living Wage")
    ax2.barh(y2, reg["pct_below_nwpc"], color=CORAL, height=0.62, label="< Regional NWPC Min. Wage")
    ax2.set_yticks(y2); ax2.set_yticklabels(reg["group_key"], fontsize=8.0)
    ax2.set_xlim(0, 100); ax2.set_xlabel("Share of Wage Earners (%)", fontweight="bold")
    ax2.set_title("B. By Region (All Paid Wage Earners)", loc="left", fontsize=10.8, fontweight="bold", pad=10)
    ax2.legend(loc="lower right", frameon=False, fontsize=7.8)

    fig.suptitle("More Than Half of Philippine Wage Earners Fall Short of the Empirical-FTE Living Wage", x=0.02, y=1.02, ha="left", fontsize=12.4, fontweight="bold", color=NAVY)
    fig.text(0.02, 0.965, "Merged FIES-LFS 2025 (n = 154,119 paid wage earners, CPWGTPRV-weighted). RIF-OLS decomposition in Stage 06b.", fontsize=8.4, color=SLATE)
    fig.tight_layout(rect=[0, 0.02, 1, 0.95])
    _save(fig, fd, "fig5_actual_earnings_and_sectors.png")


def fig6_housing(d: Path, fd: Path) -> None:
    df = pd.read_csv(d / "d5_housing_burden_and_4ph.csv")
    reg = df[(df["panel"] == "Regional_Burden") & (df["regn"] != 0)].sort_values("renter_rim_shelter_poor_pct", ascending=True)
    dec = df[df["panel"] == "JMC_2025_001_Decile"].sort_values("decile")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.5))
    x = np.arange(len(dec))
    ax1.plot(x, dec["pmt_h950k_300_pct_inc"], marker="s", color=TEAL, linewidth=2.0, label="Horiz. 950k @ 3.0% (4PH Sub.)")
    ax1.plot(x, dec["pmt_v1800k_300_pct_inc"], marker="o", color=BLUE, linewidth=2.0, label="Vert. 1.8M @ 3.0% (No HOA)")
    ax1.plot(x, dec["pmt_v1800k_300_hoa_pct_inc"], marker="^", color=CORAL, linewidth=2.0, label="Vert. 1.8M @ 3.0% (+PHP 1,750 HOA)")
    ax1.plot(x, dec["pmt_v2000k_ncr_300_hoa_pct_inc"], marker="D", color=PURPLE, linewidth=1.9, linestyle="--", label="NCR Vert. 2.0M @ 3.0% (+HOA)")
    ax1.axhline(30.0, color=NAVY, linestyle=":", linewidth=1.4, label="30% Ratio Cap")
    ax1.set_xticks(x); ax1.set_xticklabels([f"D{int(i)}" for i in dec["decile"]], fontweight="bold")
    ax1.set_ylim(0, 165); ax1.set_ylabel("30-Yr Monthly Cost / Income (%)", fontweight="bold")
    ax1.set_title("A. JMC 2025-001 4PH Affordability (incl. HOA Dues)", loc="left", fontsize=10.6, fontweight="bold", pad=10)
    ax1.legend(loc="upper right", frameon=False, fontsize=7.4)

    y = np.arange(len(reg))
    ax2.barh(y, reg["renter_rim_shelter_poor_pct"], color=BLUE, height=0.62, label="Stone/Ballesteros RIM Shelter Poor (%)")
    ax2.barh(y, reg["renter_over_30pct_income"], color=CORAL, height=0.62, label="Naive 30% Rent-to-Income Rule (%)")
    ax2.set_yticks(y); ax2.set_yticklabels(reg["region_short"], fontsize=8.0)
    ax2.set_xlabel("Share of Cash-Renter Population (%)", fontweight="bold")
    ax2.set_title("B. Shelter Poverty: RIM vs Naive 30% Ratio", loc="left", fontsize=10.6, fontweight="bold", pad=10)
    ax2.legend(loc="lower right", frameon=False, fontsize=7.6)

    fig.suptitle("Housing Affordability (v2.0): Residual-Income Shelter Poverty & Vertical 4PH HOA Burden", x=0.02, y=1.02, ha="left", fontsize=12.2, fontweight="bold", color=NAVY)
    sub_h = "Stone (2006) / Ballesteros, Ramos & Ancheta (2024 PJD) Residual Income Measure + Dimalanta et al. (2025) HOA fees."
    bm_p = d / "d5_external_housing_disaster_benchmarks.csv"
    if bm_p.exists():
        bmd = pd.read_csv(bm_p)
        ncr_r = bmd[(bmd["source"] == "BSP_RREPI") & (bmd["category"].str.contains("NCR"))]
        ao_r = bmd[(bmd["source"] == "BSP_RREPI") & (bmd["category"].str.contains("AONCR"))]
        cm_r = bmd[(bmd["source"] == "OpenSTAT_CMRPI_NCR") & (bmd["category"] == "ALL ITEMS")]
        if not ncr_r.empty and not ao_r.empty and not cm_r.empty:
            sub_h += f"  |  BSP RREPI 21-24: NCR +{ncr_r.iloc[0]['pct_change']:.1f}%, AONCR +{ao_r.iloc[0]['pct_change']:.1f}% | NCR CMRPI 21-25: +{cm_r.iloc[0]['pct_change']:.1f}%."
    fig.text(0.02, 0.965, sub_h, fontsize=8.0, color=SLATE)
    fig.tight_layout(rect=[0, 0.02, 1, 0.95])
    _save(fig, fd, "fig6_housing_burden_and_4ph.png")


def fig7_health_climate(d: Path, fd: Path) -> None:
    hr = pd.read_csv(d / "d5_health_impoverishment_regions.csv").sort_values("sdg382_2025_pop_pct", ascending=True)
    dc = pd.read_csv(d / "d5_disaster_and_savings_resilience.csv")
    dr = dc[(dc["panel"] == "Region") & (dc["regn"] != 0)].sort_values("climate_surcharge_pct", ascending=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.6))
    y1 = np.arange(len(hr))
    ax1.barh(y1, hr["sdg382_2025_pop_pct"], color="#fecaca", edgecolor=CORAL, height=0.66, label="Revised 2025 SDG 3.8.2 (Net of SPL, %)")
    ax1.barh(y1, hr["che10_pop_pct"], color=CORAL, height=0.66, label="Legacy CHE >10% TOTEX (%)")
    ax1.scatter(hr["dropped_below_dlf_pp"], y1, color=NAVY, marker="o", s=34, zorder=5, label="Pushed < DLF (pp)")
    ax1.set_yticks(y1); ax1.set_yticklabels(hr["region_short"], fontsize=8.0)
    ax1.set_xlabel("Share of Population (% / pp)", fontweight="bold")
    ax1.set_title("A. 2025 Revised SDG 3.8.2 vs Legacy CHE >10%", loc="left", fontsize=10.6, fontweight="bold", pad=10)
    ax1.legend(loc="lower right", frameon=False, fontsize=7.5)

    y2 = np.arange(len(dr))
    ax2.barh(y2, dr["climate_surcharge_pct"], color=TEAL, height=0.64, label="v2.0 Surcharge (65% 30-yr IBTrACS + 35% APIS)")
    if "ibtracs_typhoon_hits_30yr" in dr.columns and dr["ibtracs_typhoon_hits_30yr"].notna().any():
        for i, (_, r) in enumerate(dr.iterrows()):
            if pd.notna(r["ibtracs_typhoon_hits_30yr"]):
                ax2.text(r["climate_surcharge_pct"] + 0.06, y2[i], f"{r['ibtracs_typhoon_hits_30yr']:.0f} typh.", va="center", fontsize=7.0, color=SLATE)
    ax2.set_yticks(y2); ax2.set_yticklabels(dr["label"], fontsize=8.0)
    ax2.set_xlim(0, 5.4)
    ax2.set_xlabel("Regional Climate-Resilience Surcharge (% of Core Budget)", fontweight="bold")
    ax2.set_title("B. Multi-Hazard Climate Surcharge (1995-2025 IBTrACS)", loc="left", fontsize=10.6, fontweight="bold", pad=10)
    ax2.legend(loc="lower right", frameon=False, fontsize=7.5)

    fig.suptitle("Health Financial Hardship (2025 SDG 3.8.2) & 30-Year Typhoon Corridor Surcharges", x=0.02, y=1.02, ha="left", fontsize=12.4, fontweight="bold", color=NAVY)
    fig.text(0.02, 0.965, "WHO/World Bank (2025) SDG 3.8.2 + NOAA IBTrACS v04r01 (1995-2025 WP tracks, 150km buffer) smoothing single-year Typhoon Odette spikes.", fontsize=8.4, color=SLATE)
    fig.tight_layout(rect=[0, 0.02, 1, 0.95])
    _save(fig, fd, "fig7_catastrophic_health_and_climate.png")


def fig8_archetypes_pwd(d: Path, fd: Path) -> None:
    arch = pd.read_csv(d / "d6_household_archetypes_18reg.csv")
    nat = arch[arch["regn"] == 0].sort_values("net_dlf_owner_mo", ascending=True)
    pwd = pd.read_csv(d / "d6_disability_extra_cost.csv")
    specs = pwd[pwd["sol_proxy"].isin(["sol_composite", "sol_engel_inv", "sol_asset_housing", "sol_engel_incl_health", "normative_gsr_benchmark"])].copy()
    specs = specs.drop_duplicates(subset=["spec_label"]).iloc[:8]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.6), gridspec_kw={"width_ratios": [1.08, 1.15]})
    y1 = np.arange(len(nat))
    ax1.barh(y1, nat["net_dlf_with_childcare_mo"], color="#bae6fd", height=0.62, label="+ MIT Working-Parent Childcare")
    ax1.barh(y1, nat["net_dlf_owner_mo"], color=BLUE, height=0.62, label="Net Monthly DLF (Owner)")
    for i, (_, r) in enumerate(nat.iterrows()):
        ax1.text(r["net_dlf_with_childcare_mo"] + 300, y1[i], f"PHP {r['net_dlf_owner_mo']:,.0f}", va="center", fontsize=7.8, fontweight="bold", color=NAVY)
    ax1.set_yticks(y1); ax1.set_yticklabels(nat["archetype_label"], fontsize=8.0)
    ax1.set_xlim(0, nat["net_dlf_with_childcare_mo"].max() * 1.25)
    ax1.set_xlabel("Monthly Dignified Budget (2025 PHP)", fontweight="bold")
    ax1.set_title("A. 7 Household Archetypes (+MIT Childcare)", loc="left", fontsize=10.6, fontweight="bold", pad=10)
    ax1.legend(loc="lower right", frameon=False, fontsize=7.5)

    y2 = np.arange(len(specs))
    cols_p = [AMBER if s == "normative_gsr_benchmark" else PURPLE for s in specs["sol_proxy"]]
    ax2.barh(y2, specs["extra_cost_pct"], color=cols_p, height=0.60, alpha=0.88)
    ax2.axvline(0.0, color=CORAL, linestyle="--", linewidth=1.1)
    ax2.set_yticks(y2)
    ax2.set_yticklabels([s.replace("Track 1b: ", "").replace("Track 1c: ", "").replace("Track 2 GSR: ", "GSR: ").replace(" (WG-SS >=3)", "")[:34] for s in specs["spec_label"]], fontsize=7.5)
    ax2.set_xlabel("Disability Extra Cost (% of Income)", fontweight="bold")
    ax2.set_title("B. Dual-Track PWD: Observed SoL vs GSR Adequacy", loc="left", fontsize=10.6, fontweight="bold", pad=10)

    fig.suptitle("Household Archetypes, Childcare Costs & Dual-Track PWD Extra Costs (2025)", x=0.02, y=1.02, ha="left", fontsize=12.4, fontweight="bold", color=NAVY)
    fig.text(0.02, 0.965, "Purple = Track 1 empirical SoL lower bounds (FIES-LFS 2025); Amber = Track 2 normative GSR adequacy (UNICEF/DSWD 2022; Carraro 2023).", fontsize=8.3, color=SLATE)
    fig.tight_layout(rect=[0, 0.02, 1, 0.95])
    _save(fig, fd, "fig8_household_archetypes_and_pwd.png")


def fig9_sae(d: Path, fd: Path) -> None:
    sae = pd.read_csv(d / "d7_sae_112_provinces.csv")
    ssum = pd.read_csv(d / "d7_sae_summary.csv").iloc[0]
    top20 = sae.head(20).sort_values("p_eblup_pct", ascending=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.8), gridspec_kw={"width_ratios": [1.0, 1.15]})
    sc = ax1.scatter(sae["cv_direct_pct"], sae["cv_eblup_pct"], c=sae["se_reduction_pct"], cmap="viridis", s=34, alpha=0.88, edgecolors="white", linewidth=0.4)
    lim = max(sae["cv_direct_pct"].max(), sae["cv_eblup_pct"].max()) * 1.05
    ax1.plot([0, lim], [0, lim], color=CORAL, linestyle="--", linewidth=1.2, label="No Improvement (y = x)")
    ax1.set_xlim(0, lim); ax1.set_ylim(0, lim)
    ax1.set_xlabel("Direct Design CV (%)", fontweight="bold")
    ax1.set_ylabel("Spatial EBLUP Bootstrap CV (%)", fontweight="bold")
    ax1.set_title(f"A. CV Reduction ({int(ssum['n_se_reduced'])}/{int(ssum['n_domains'])} Domains Improved)", loc="left", fontsize=10.6, fontweight="bold", pad=10)
    ax1.legend(loc="upper left", frameon=False, fontsize=8.0)
    plt.colorbar(sc, ax=ax1, shrink=0.75, label="SE Reduction (%)")

    y = np.arange(len(top20))
    ax2.barh(y, top20["p_eblup_pct"], color=CORAL, height=0.66, alpha=0.88, label="Spatial EBLUP Sub-Dignity (%)")
    ax2.scatter(top20["p_direct_pct"], y, color=NAVY, s=22, zorder=5, label="Direct Estimate (%)")
    ax2.set_yticks(y); ax2.set_yticklabels([f"{r['atomic_domain']} ({r['region_short']})" for _, r in top20.iterrows()], fontsize=7.5)
    ax2.set_xlabel("Population Below Dignified Living Floor (%)", fontweight="bold")
    ax2.set_title("B. Top 20 Highest-Shortfall Provinces / HUCs", loc="left", fontsize=10.6, fontweight="bold", pad=10)
    ax2.legend(loc="lower right", frameon=False, fontsize=7.8)

    fig.suptitle("Small-Area Estimation Across 112 Atomic Provinces & HUCs (2025)", x=0.02, y=1.02, ha="left", fontsize=12.4, fontweight="bold", color=NAVY)
    fig.text(0.02, 0.965, f"{ssum['model_selected']}: external Census 2024 + Meta RWI + BIR Zonal covariates, GVF smoothing, Gauss-Hermite + Bootstrap MSE. Med CV {ssum['median_cv_direct_pct']:.2f}% -> {ssum['median_cv_eblup_pct']:.2f}%.", fontsize=8.2, color=SLATE)
    fig.tight_layout(rect=[0, 0.02, 1, 0.95])
    _save(fig, fd, "fig9_sae_112_provinces.png")


def fig10_inflation(d: Path, fd: Path) -> None:
    m = pd.read_csv(d / "d7_dls_inflation_monthly.csv")
    proj = pd.read_csv(d / "d7_dls_2026_projection.csv").sort_values("nwpc_2025_cov_pct", ascending=True)
    yoy = m.dropna(subset=["yoy_dls_pct"]).reset_index(drop=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4), gridspec_kw={"width_ratios": [1.2, 1.0]})
    x = np.arange(len(yoy))
    ax1.plot(x, yoy["yoy_dls_pct"], color=NAVY, linewidth=2.2, label="Dignified-Basket CPI (YoY %)")
    ax1.plot(x, yoy["yoy_democratic_pct"], color=TEAL, linewidth=1.6, linestyle="-.", label="Democratic CPI (Prais 1959)")
    ax1.plot(x, yoy["yoy_plutocratic_pct"], color=PURPLE, linewidth=1.5, linestyle=":", label="Plutocratic CPI (Prais 1959)")
    ax1.plot(x, yoy["yoy_headline_pct"], color=BLUE, linewidth=1.4, linestyle="--", label="Official Headline CPI")
    ticks = np.arange(0, len(yoy), 10)
    ax1.set_xticks(ticks); ax1.set_xticklabels([yoy.loc[i, "month"] for i in ticks], fontsize=7.8, rotation=20)
    ax1.axhline(0, color=SLATE, linewidth=0.8)
    ax1.set_ylabel("Year-on-Year Inflation (%)", fontweight="bold")
    ax1.set_title("A. DLS-CPI, Democratic vs Plutocratic CPI", loc="left", fontsize=10.6, fontweight="bold", pad=10)
    ax1.legend(loc="upper center", ncol=2, frameon=False, fontsize=7.4)

    y = np.arange(len(proj))
    ax2.barh(y, proj["nwpc_2025_cov_pct"], color=TEAL, height=0.62, label="2025 NWPC / Emp-FTE LW (%)")
    ax2.scatter(proj["nwpc_2021_cov_pct"], y, color=AMBER, marker="D", s=34, zorder=5, label="2021 NWPC / Emp-FTE LW (%)")
    ax2.axvline(100.0, color=CORAL, linestyle="--", linewidth=1.2)
    ax2.set_yticks(y); ax2.set_yticklabels(proj["region_short"], fontsize=8.0)
    ax2.set_xlabel("NWPC Minimum Wage Coverage of Living Wage (%)", fontweight="bold")
    ax2.set_title("B. Real Minimum-Wage Adequacy: 2021 vs 2025", loc="left", fontsize=10.6, fontweight="bold", pad=10)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=2, frameon=False, fontsize=7.6)

    fig.suptitle("Dignified Living Cost Inflation Inequality (2021-2026) & Minimum-Wage Adequacy", x=0.02, y=1.02, ha="left", fontsize=12.4, fontweight="bold", color=NAVY)
    fig.text(0.02, 0.965, "Live PSA OpenSTAT COICOP CPI (Jan 2021 - Nov 2026) w/ Prais (1959) democratic vs plutocratic weighting & regional basket shares.", fontsize=8.3, color=SLATE)
    fig.tight_layout(rect=[0, 0.02, 1, 0.95])
    _save(fig, fd, "fig10_dls_inflation_2021_2026.png")


def fig11_policy(d: Path, fd: Path) -> None:
    pol = pd.read_csv(d / "d7_policy_counterfactuals.csv")
    sub = pol[pol["category"] != "Baseline"].sort_values("delta_p0_pp", ascending=True)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.8), gridspec_kw={"width_ratios": [1.3, 0.95]})
    y = np.arange(len(sub))
    cols = [CORAL if c == "Package" else (TEAL if c == "Wage Policy" else BLUE) for c in sub["category"]]
    ax1.barh(y, -sub["delta_p0_pp"], color=cols, height=0.64)
    for i, (_, r) in enumerate(sub.iterrows()):
        ax1.text(-r["delta_p0_pp"] + 0.15, y[i], f"{r['delta_p0_pp']:.2f} pp ({r['persons_lifted_k']:,.0f}k)", va="center", fontsize=7.4, color=NAVY, path_effects=HALO)
    ax1.set_yticks(y); ax1.set_yticklabels([n.replace(" (sp=", "\n(sp=") for n in sub["lever_name"]], fontsize=7.6)
    ax1.set_xlim(0, max(-sub["delta_p0_pp"]) * 1.34)
    ax1.set_xlabel("Reduction in Sub-Dignity Population Share (pp)", fontweight="bold")
    ax1.set_title("A. Impact of Individual Levers & Integrated Package", loc="left", fontsize=10.6, fontweight="bold", pad=10)

    fisc = sub[sub["fiscal_cost_php_b"] > 0.1].sort_values("lifted_per_php_1b", ascending=True)
    y2 = np.arange(len(fisc))
    ax2.barh(y2, fisc["lifted_per_php_1b"] / 1000.0, color=AMBER, height=0.60)
    for i, (_, r) in enumerate(fisc.iterrows()):
        vk = r["lifted_per_php_1b"] / 1000.0
        ax2.text(vk + max(fisc["lifted_per_php_1b"] / 1000.0) * 0.015, y2[i], f"{r['lifted_per_php_1b']:,.0f}", va="center", fontsize=7.4, color=NAVY)
    ax2.set_yticks(y2); ax2.set_yticklabels([n.split(". ", 1)[-1] for n in fisc["lever_name"]], fontsize=7.4)
    ax2.set_xlim(0, max(fisc["lifted_per_php_1b"] / 1000.0) * 1.24)
    ax2.set_xlabel("Persons Lifted Above DLF per PHP 1B (Thousands)", fontweight="bold")
    ax2.set_title("B. Fiscal Headcount Efficiency (see Fig 15 for MVPF)", loc="left", fontsize=10.6, fontweight="bold", pad=10)

    fig.suptitle("Simulated Policy Counterfactuals (v2.0): Subsidies, ECCD Relief & Minimum Wages", x=0.02, y=1.02, ha="left", fontsize=12.4, fontweight="bold", color=NAVY)
    fig.text(0.02, 0.965, "FIES-LFS 2025 microsimulation (N = 170,916 HHs), using DR-Learner ECCD care elasticity and Kaitz-indexed minimum-wage rules.", fontsize=8.4, color=SLATE)
    fig.tight_layout(rect=[0, 0.02, 1, 0.95])
    _save(fig, fd, "fig11_policy_counterfactuals.png")


def fig12_multiverse(d: Path, fd: Path) -> None:
    mv = pd.read_csv(d / "d4_multiverse_sensitivity.csv").sort_values("p0_pct").reset_index(drop=True)
    inf = pd.read_csv(d / "d4_spec_curve_joint_inference.csv").iloc[0]
    fig, ax = plt.subplots(figsize=(11.0, 5.8))
    x = np.arange(len(mv))
    colors = [CORAL if r["is_headline_baseline"] == 1 else (BLUE if r["welfare"] == "PCINC" else AMBER) for _, r in mv.iterrows()]
    ax.bar(x, mv["p0_pct"], color=colors, width=0.85, edgecolor="none")
    bl = mv[mv["is_headline_baseline"] == 1].iloc[0]
    bl_x = int(mv[mv["is_headline_baseline"] == 1].index[0])
    ax.annotate(
        f"Headline Baseline\n{bl['p0_pct']:.2f}% (PHP {bl['nat_dlf_4pax_mo_php']:,.0f}/mo)",
        xy=(bl_x, bl["p0_pct"]), xytext=(max(2, bl_x - 24), bl["p0_pct"] + 13),
        arrowprops={"arrowstyle": "->", "color": CORAL, "lw": 1.3},
        fontsize=8.0, fontweight="bold", color=CORAL, bbox={"boxstyle": "round,pad=0.3", "fc": "#fef2f2", "ec": CORAL},
    )
    med = float(mv["p0_pct"].median())
    ax.axhline(med, color=NAVY, linestyle="--", linewidth=1.2, label=f"128-Fork Median: {med:.2f}% (joint p={inf['joint_p_median']:.4f})")
    ax.axhline(9.73, color=TEAL, linestyle=":", linewidth=1.4, label="Official PSA tab16 PT: 9.73%")
    ax.set_xticks(x[::16]); ax.set_xticklabels([f"#{i+1}" for i in x[::16]], fontsize=8.0)
    ax.set_ylim(0, max(mv["p0_pct"]) + 14)
    ax.set_xlabel("Methodological Fork Rank (Sorted Low -> High across 128 Specifications)", fontweight="bold")
    ax.set_ylabel("2025 Share Below Dignified Line (%)", fontweight="bold")
    ax.set_title("128-Fork Simonsohn (2020) Specification Curve (2025 Dignified Living Cost)", loc="left", fontsize=12.0, fontweight="bold", pad=22)
    ax.text(0, 1.03, f"Range: {mv['p0_pct'].min():.2f}% to {mv['p0_pct'].max():.2f}% ({int(inf['n_distinct'])}/128 distinct). Blue = PCINC, Amber = PCEXP, Red = Headline.", transform=ax.transAxes, fontsize=8.4, color=SLATE)
    ax.legend(loc="upper left", frameon=False, fontsize=8.3)
    fig.tight_layout()
    _save(fig, fd, "fig12_multiverse_sensitivity.png")


# =============================================================================
# 4 ADDITIONAL v2.0 FIGURES (fig13 - fig16)
# =============================================================================
def fig13_sae_choropleth(d: Path, fd: Path) -> None:
    gj_path = external_cache_dir() / "phl_adm2_simplified.geojson"
    if not gj_path.exists():
        print("  [08] SKIP fig13: missing phl_adm2_simplified.geojson")
        return
    sae = pd.read_csv(d / "d7_sae_112_provinces.csv")
    val_map = dict(zip(sae["atomic_domain"].astype(str).str.upper().str.strip(), sae["p_eblup_pct"].astype(float)))
    gj = json.loads(gj_path.read_text(encoding="utf-8"))

    fig = plt.figure(figsize=(10.5, 11.2), facecolor="white")
    ax = fig.add_axes([0.04, 0.06, 0.80, 0.84])
    ax_ncr = fig.add_axes([0.11, 0.44, 0.22, 0.22])
    cmap = plt.cm.YlOrRd
    norm = plt.Normalize(vmin=max(0.0, float(sae["p_eblup_pct"].min()) - 2.0), vmax=min(100.0, float(sae["p_eblup_pct"].max()) + 2.0))

    ncr_names = {
        "CITY OF MANILA", "CITY OF MANDALUYONG", "CITY OF MARIKINA", "CITY OF PASIG", "QUEZON CITY",
        "CITY OF SAN JUAN", "CITY OF CALOOCAN", "CITY OF MALABON", "CITY OF NAVOTAS", "CITY OF VALENZUELA",
        "CITY OF LAS PINAS", "CITY OF MAKATI", "CITY OF MUNTINLUPA", "CITY OF PARANAQUE", "PASAY CITY",
        "PATEROS", "CITY OF TAGUIG",
    }

    def _draw_features(target_ax, only_ncr: bool = False):
        patches, face_cols = [], []
        for feat in gj["features"]:
            dom = str(feat["properties"].get("atomic_domain", "")).upper().strip()
            if only_ncr and dom not in ncr_names:
                continue
            val = val_map.get(dom)
            col = cmap(norm(val)) if (val is not None and np.isfinite(val)) else "#e2e8f0"
            g = feat["geometry"]
            polys = [g["coordinates"]] if g["type"] == "Polygon" else (g["coordinates"] if g["type"] == "MultiPolygon" else [])
            for poly in polys:
                if not poly or len(poly[0]) < 3:
                    continue
                arr = np.asarray(poly[0], dtype=float)
                patches.append(Polygon(arr, closed=True))
                face_cols.append(col)
        pc = PatchCollection(patches, facecolors=face_cols, edgecolors="#475569", linewidths=0.35 if not only_ncr else 0.7)
        target_ax.add_collection(pc)

    _draw_features(ax, only_ncr=False)
    ax.set_xlim(116.5, 127.0); ax.set_ylim(4.4, 21.3)
    ax.set_aspect(1.0 / np.cos(np.radians(12.8)))
    ax.axis("off")

    _draw_features(ax_ncr, only_ncr=True)
    ax_ncr.set_xlim(120.90, 121.15); ax_ncr.set_ylim(14.34, 14.80)
    ax_ncr.set_aspect(1.0 / np.cos(np.radians(14.58)))
    ax_ncr.set_xticks([]); ax_ncr.set_yticks([])
    for sp in ax_ncr.spines.values():
        sp.set_visible(True); sp.set_edgecolor(NAVY); sp.set_linewidth(1.1)
    ax_ncr.set_title("Metro Manila (NCR) Inset", fontsize=8.4, fontweight="bold", color=NAVY, pad=4)

    cax = fig.add_axes([0.85, 0.22, 0.025, 0.48])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm); sm.set_array([])
    cb = fig.colorbar(sm, cax=cax)
    cb.set_label("Spatial EBLUP Population Below DLF (%)", fontweight="bold", fontsize=9.2)

    ssum = pd.read_csv(d / "d7_sae_summary.csv").iloc[0]
    fig.text(0.05, 0.945, "Sub-Dignity Geography of the Philippines (2025): 112 Atomic Provinces & HUCs", fontsize=13.5, fontweight="bold", color=NAVY)
    fig.text(0.05, 0.915, f"Spatial Arcsin-REML Fay-Herriot SAE (external Census 2024 + Meta RWI + BIR Zonal covariates). Matched {len(val_map)} domains; gray = unmapped island/gap.", fontsize=8.4, color=SLATE)
    fig.text(0.05, 0.025, f"Sources: HDX COD-AB PHL (2025/2026 PSGC), FIES-LFS 2025, PSA OpenSTAT PO_2024, Meta RWI, BIR Zonal Values, NDHS 2022 GIS. rho={ssum['spatial_rho']:.3f}.", fontsize=7.8, color=SLATE)
    _save(fig, fd, "fig13_sae_choropleth_map.png")


def fig14_fusion_panel_intrahh(d: Path, fd: Path) -> None:
    fus_p = d / "d4b_fused_apis_fies_dignity_bounds.csv"
    syn_p = d / "d4b_synthetic_panel_mobility.csv"
    lpw_p = d / "d6b_intrahousehold_resource_shares.csv"
    if not (fus_p.exists() and syn_p.exists() and lpw_p.exists()):
        print("  [08] SKIP fig14: missing 04b/06b CSVs")
        return
    fus = pd.read_csv(fus_p)
    syn = pd.read_csv(syn_p)
    lpw = pd.read_csv(lpw_p)

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.4, 5.4), gridspec_kw={"width_ratios": [1.25, 1.0, 1.0]})

    # A. Brunckhorst LP bounds (regional top/bottom 10 + PH)
    fr = fus[fus["regn"] != 0].sort_values("joint_ci_point_pct", ascending=True)
    y = np.arange(len(fr))
    ax1.hlines(y, fr["joint_lb_pct"], fr["joint_ub_pct"], color="#93c5fd", linewidth=4.2, label="Frechet-Hoeffding LP Bound")
    ax1.scatter(fr["joint_ci_point_pct"], y, color=NAVY, s=26, zorder=5, label="CI Point Estimate")
    ax1.set_yticks(y); ax1.set_yticklabels(fr["region_short"], fontsize=7.2)
    ax1.set_xlabel("Joint Sub-DLF & >=2 DLS Deprivations (%)", fontweight="bold", fontsize=8.4)
    ax1.set_title("A. Brunckhorst (2026) APIS<->FIES Bounds", loc="left", fontsize=9.8, fontweight="bold", pad=8)
    ax1.legend(loc="lower right", frameon=False, fontsize=7.1)

    # B. Dang-Lanjouw (2023) synthetic panel flows
    s_sub = syn[syn["scope"].isin(["National (Point rho)", "Urban", "Rural", "Head: <10 yrs schooling", "Head: 10+ yrs schooling"])].copy()
    x2 = np.arange(len(s_sub))
    b = np.zeros(len(s_sub))
    for col, lbl, c in [
        ("chronic_sub_dlf_pct", "Chronic Sub-DLF", CORAL),
        ("downward_slippage_pct", "Slippage (23->25)", AMBER),
        ("upward_escape_pct", "Escape (23->25)", BLUE),
        ("persistently_dignified_pct", "Secure Both Yrs", TEAL),
    ]:
        v = s_sub[col].to_numpy(float)
        ax2.bar(x2, v, bottom=b, width=0.60, color=c, edgecolor="white", linewidth=0.6, label=lbl)
        b += v
    ax2.set_xticks(x2); ax2.set_xticklabels(["Nat.", "Urban", "Rural", "<10y\nEduc", "10+y\nEduc"], fontsize=7.6)
    ax2.set_ylim(0, 105); ax2.set_ylabel("Share (%)", fontweight="bold", fontsize=8.4)
    ax2.set_title("B. Synthetic Panel Mobility (2023->2025)", loc="left", fontsize=9.8, fontweight="bold", pad=8)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False, fontsize=7.1)

    # C. LPW (2022) intrahousehold resource shares vs equal share
    l_all = lpw[lpw["panel"] == "All Nuclear/Multi-Adult w/ Kids"]
    l_ow = lpw[lpw["panel"] == "Calvi (2020) HHs w/ Older Women (50+)"]
    x3 = np.arange(3); w = 0.26
    ax3.bar(x3 - w, l_all["equal_pop_share"] * 100.0, width=w, color="#cbd5e1", label="Equal Pop. Share")
    ax3.bar(x3, l_all["lpw_resource_share"] * 100.0, width=w, color=BLUE, label="LPW Share (All HHs)")
    if len(l_ow) == 3:
        ax3.bar(x3 + w, l_ow["lpw_resource_share"] * 100.0, width=w, color=PURPLE, label="Calvi (HHs w/ 50+ W)")
    ax3.set_xticks(x3); ax3.set_xticklabels(["Men\n(15+)", "Women\n(15+)", "Children\n(<15)"], fontsize=8.0)
    ax3.set_ylabel("Within-Household Share (%)", fontweight="bold", fontsize=8.4)
    ax3.set_title("C. LPW (2022 JPE) Intrahousehold Shares", loc="left", fontsize=9.8, fontweight="bold", pad=8)
    ax3.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=1, frameon=False, fontsize=7.1)

    fig.suptitle("Cross-Survey Fusion, Synthetic Panel Mobility & Intrahousehold Resource Shares", x=0.02, y=1.02, ha="left", fontsize=12.4, fontweight="bold", color=NAVY)
    fig.text(0.02, 0.965, "HiGHS LP partial identification (Brunckhorst 2026), synthetic panels (Dang & Lanjouw 2023), and FIES 2023 Vol. 2 assignable clothing (LPW 2022 JPE).", fontsize=8.3, color=SLATE)
    fig.tight_layout(rect=[0, 0.05, 1, 0.94])
    _save(fig, fd, "fig14_fusion_synthetic_panel_intrahousehold.png")


def fig15_mvpf_wdro(d: Path, fd: Path) -> None:
    mv_p = d / "d7_policy_mvpf_ranking.csv"
    wd_p = d / "d7_wdro_optimal_policy_portfolio.csv"
    if not (mv_p.exists() and wd_p.exists()):
        print("  [08] SKIP fig15: missing MVPF/WDRO CSVs")
        return
    mv = pd.read_csv(mv_p)
    wd = pd.read_csv(wd_p)

    # Convert inf to capped visual marker with label
    mv["mvpf_num"] = pd.to_numeric(mv["mvpf_unweighted"], errors="coerce").fillna(5.0)
    mv["sw_num"] = pd.to_numeric(mv["sw_mvpf_gamma1"], errors="coerce").fillna(5.0)
    mv_plot = mv.sort_values("sw_num", ascending=True).reset_index(drop=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.6), gridspec_kw={"width_ratios": [1.2, 1.0]})
    y = np.arange(len(mv_plot))
    ax1.barh(y - 0.19, mv_plot["mvpf_num"].clip(0, 5.5), height=0.36, color="#94a3b8", label="Unweighted MVPF (WTP / Net Cost)")
    ax1.barh(y + 0.19, mv_plot["sw_num"].clip(0, 5.5), height=0.36, color=TEAL, label="Social-Welfare MVPF (gamma = 1)")
    for i, (_, r) in enumerate(mv_plot.iterrows()):
        lbl_s = "inf" if str(r["sw_mvpf_gamma1"]) == "inf" else f"{float(r['sw_mvpf_gamma1']):.2f}"
        ax1.text(min(float(r["sw_num"]), 5.5) + 0.08, y[i] + 0.19, lbl_s, va="center", fontsize=7.4, fontweight="bold", color=NAVY)
    ax1.axvline(1.0, color=CORAL, linestyle="--", linewidth=1.1, label="Break-Even (MVPF = 1.0)")
    ax1.set_yticks(y); ax1.set_yticklabels([n[:38] for n in mv_plot["lever_name"]], fontsize=7.6)
    ax1.set_xlim(0, 6.2)
    ax1.set_xlabel("Marginal Value of Public Funds (Ratio; capped at 5.5)", fontweight="bold")
    ax1.set_title("A. Unified MVPF Ranking (Hendren & Sprung-Keyser 2020)", loc="left", fontsize=10.4, fontweight="bold", pad=10)
    ax1.legend(loc="lower right", frameon=False, fontsize=7.4)

    saa = wd[wd["mode"] == "Naive_SAA"].sort_values("budget_php_b")
    rob = wd[wd["mode"] == "WDRO_Robust"].sort_values("budget_php_b")
    ax2.plot(saa["budget_php_b"], saa["deficit_2025_php_b"], marker="o", color=BLUE, linewidth=2.0, label="2025 Deficit (Naive SAA, eps=0)")
    ax2.plot(saa["budget_php_b"], saa["deficit_2026_oos_php_b"], marker="s", color=CORAL, linestyle="--", linewidth=1.8, label="2026 OOS Shock (Naive SAA)")
    ax2.plot(rob["budget_php_b"], rob["deficit_2026_oos_php_b"], marker="^", color=TEAL, linewidth=2.1, label="2026 OOS Shock (WDRO, eps=0.05)")
    ax2.set_xlabel("Annual Treasury Budget Envelope (PHP Billions)", fontweight="bold")
    ax2.set_ylabel("Remaining Aggregate Dignity Deficit (PHP B/yr)", fontweight="bold")
    ax2.set_title("B. WDRO Optimal Policy Allocation by Budget (HiGHS LP)", loc="left", fontsize=10.4, fontweight="bold", pad=10)
    ax2.legend(loc="upper right", frameon=False, fontsize=7.6)

    fig.suptitle("Policy Welfare Ranking (MVPF) & Distributionally Robust Budget Allocation", x=0.02, y=1.02, ha="left", fontsize=12.4, fontweight="bold", color=NAVY)
    fig.text(0.02, 0.965, "Incorporates CRRA insurance WTP (PhilHealth/Rent Cap), 12% VAT & payroll fiscal externalities, and Mohajerin Esfahani & Kuhn (2018) WDRO.", fontsize=8.2, color=SLATE)
    fig.tight_layout(rect=[0, 0.02, 1, 0.95])
    _save(fig, fd, "fig15_mvpf_wdro_policy_portfolio.png")


def fig16_spec_var_and_pwd_cate(d: Path, fd: Path) -> None:
    vd_p = d / "d4_spec_curve_variance_decomp.csv"
    dr_p = d / "d6b_pwd_dml_dr_cate.csv"
    if not (vd_p.exists() and dr_p.exists()):
        print("  [08] SKIP fig16: missing variance decomp / DR-CATE CSVs")
        return
    vd = pd.read_csv(vd_p).sort_values("variance_share_pct", ascending=True)
    dr = pd.read_csv(dr_p)
    q_sub = dr[dr["subgroup"].str.startswith("Q") | dr["subgroup"].str.contains("National")].copy()

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.4), gridspec_kw={"width_ratios": [1.05, 1.15]})
    y1 = np.arange(len(vd))
    ax1.barh(y1, vd["variance_share_pct"], color=BLUE, height=0.62)
    for i, (_, r) in enumerate(vd.iterrows()):
        ax1.text(r["variance_share_pct"] + 0.8, y1[i], f"{r['variance_share_pct']:.1f}%", va="center", fontsize=8.0, fontweight="bold", color=NAVY)
    ax1.set_yticks(y1); ax1.set_yticklabels(vd["axis_label"], fontsize=8.0)
    ax1.set_xlim(0, max(vd["variance_share_pct"]) * 1.24)
    ax1.set_xlabel("Share of 128-Fork Variance Explained (%)", fontweight="bold")
    ax1.set_title("A. ANOVA Decomposition of 128-Fork Spec Curve", loc="left", fontsize=10.5, fontweight="bold", pad=10)

    y2 = np.arange(len(q_sub))
    ax2.errorbar(q_sub["extra_cost_pct"], y2, xerr=1.96 * q_sub["se_extra_cost_pct"], fmt="o", color=PURPLE, ecolor=SLATE, capsize=4, markersize=7, linewidth=1.8, label="DML / DR-Learner (Asset/Housing SoL)")
    ax2.axvline(0.0, color=SLATE, linestyle="-", linewidth=0.9)
    ax2.axvline(25.0, color=AMBER, linestyle="--", linewidth=1.4, label="Track 2 GSR Moderate (+25%)")
    ax2.set_yticks(y2); ax2.set_yticklabels([s.replace(" (All HHs, Asset/Housing SoL)", "\n(All HHs, DML)") for s in q_sub["subgroup"]], fontsize=8.0)
    ax2.set_xlabel("Estimated PWD Extra Cost (% of Income, 95% CI)", fontweight="bold")
    ax2.set_title("B. Heterogeneous PWD Extra Costs (DML & DR-Learner)", loc="left", fontsize=10.5, fontweight="bold", pad=10)
    ax2.legend(loc="lower right", frameon=False, fontsize=7.6)

    fig.suptitle("Uncertainty Drivers & Heterogeneous Causal Disability Costs (FIES-LFS 2025)", x=0.02, y=1.02, ha="left", fontsize=12.4, fontweight="bold", color=NAVY)
    fig.text(0.02, 0.965, "Orthogonal ANOVA on 128 forks (Simonsohn 2020) & 5-fold PSU-grouped cross-fitted DML/DR-Learner (Chernozhukov 2018; Kennedy 2023).", fontsize=8.2, color=SLATE)
    fig.tight_layout(rect=[0, 0.02, 1, 0.95])
    _save(fig, fd, "fig16_spec_curve_128forks_and_pwd_cate.png")


def main() -> None:
    args = parse_cli(
        "Stage 8 (v2.0): Render 16 300-DPI figures from frozen CSVs.",
        extra_flags=[(["--fig-dir"], {"default": None, "help": "Output directory for PNGs (default: docs/figures)"})],
    )
    _, out_dir = resolve_dirs(args.depdev_dir, args.out_dir)
    fig_dir = Path(args.fig_dir).resolve() if args.fig_dir else (Path(__file__).resolve().parent / "docs" / "figures")
    fig_dir.mkdir(parents=True, exist_ok=True)
    for fn in [
        fig1_ladder, fig2_pillars, fig3_apis_dls, fig4_living_wage,
        fig5_earnings, fig6_housing, fig7_health_climate, fig8_archetypes_pwd,
        fig9_sae, fig10_inflation, fig11_policy, fig12_multiverse,
        fig13_sae_choropleth, fig14_fusion_panel_intrahh, fig15_mvpf_wdro, fig16_spec_var_and_pwd_cate,
    ]:
        fn(out_dir, fig_dir)
    print(f"[08] Rendered all figures to {fig_dir}")


if __name__ == "__main__":
    main()
