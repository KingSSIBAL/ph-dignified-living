"""Stage 9 compact plain-English summary page builder (docs/summary.html)."""
from __future__ import annotations

import html as html_mod
import re
from pathlib import Path

import numpy as np
import pandas as pd

from stage09_calculator import FAVICON_LINK, to_ascii

DEFAULT_SITE_URL = "https://kingssibal.github.io/ph-dignified-living"
DEFAULT_REPO_URL = "https://github.com/KingSSIBAL/ph-dignified-living"

_PILLAR_PLAIN = [
    ("p1_food_fort", "Food (everyday nutritious meals)", "#0284c7"),
    ("p3_utilities", "Electricity, clean water & cooking gas", "#0d9488"),
    ("p2_housing_owner", "Safe housing (rent or equivalent)", "#0f172a"),
    ("p5_transport", "Public transit & commuting", "#d97706"),
    ("p7_digital", "Internet & mobile phones", "#2563eb"),
    ("p8_cloth_hygiene", "Clothes, shoes & hygiene", "#db2777"),
    ("p10_anker_5pct", "Emergency buffer (5%)", "#94a3b8"),
    ("p9_furn_social", "Home upkeep & social life", "#64748b"),
    ("p6_education", "Schooling (2 kids)", "#7c3aed"),
    ("p4_health", "Routine health & medicine", "#dc2626"),
]

_SUMMARY_CSS = """
    header { padding:2.2rem 1.5rem 1.7rem; }
    .wrap { max-width:960px; }
    main { padding:1.7rem 1.5rem 3rem; }
    .kpi-grid { grid-template-columns:repeat(4,1fr); gap:0.85rem; margin:-0.6rem 0 1.6rem; }
    @media (max-width:780px) { .kpi-grid { grid-template-columns:repeat(2,1fr); } }
    @media (max-width:480px) { .kpi-grid { grid-template-columns:1fr; } }
    .kpi { padding:0.85rem 0.95rem; }
    .kpi-val { font-size:1.35rem; }
    .kpi-note { font-size:0.78rem; line-height:1.4; }
    h2 { font-size:1.28rem; margin:1.85rem 0 0.6rem; }
    .card-box { background:#fff; border:1px solid var(--border); border-radius:8px; padding:1rem 1.15rem; }
    .bar-stack { display:flex; height:24px; width:100%; border-radius:6px; overflow:hidden; margin:0.2rem 0 0.95rem; border:1px solid var(--border); }
    .bar-seg { height:100%; }
    .budget-grid { display:grid; grid-template-columns:1fr 1fr; gap:0.4rem 1.8rem; }
    @media (max-width:640px) { .budget-grid { grid-template-columns:1fr; } }
    .brow { display:flex; align-items:center; justify-content:space-between; gap:0.5rem; font-size:0.86rem; padding:0.28rem 0; border-bottom:1px solid var(--border); }
    .brow-lbl { display:flex; align-items:center; gap:0.5rem; color:var(--ink); }
    .sw { display:inline-block; width:10px; height:10px; border-radius:2px; flex:0 0 10px; }
    .brow-val { font-weight:700; color:var(--navy); white-space:nowrap; font-variant-numeric:tabular-nums; }
    .brow-pct { color:var(--muted); font-weight:400; font-size:0.8rem; }
    .pill-strip { display:flex; flex-wrap:wrap; gap:0.55rem; margin-top:0.9rem; }
    .pill { background:var(--tint); border:1px solid var(--border); border-radius:6px; padding:0.42rem 0.72rem; font-size:0.82rem; color:var(--ink); }
    .pill strong { color:var(--navy); font-variant-numeric:tabular-nums; }
    .takeaway-grid { display:grid; grid-template-columns:repeat(3,1fr); gap:0.85rem; }
    @media (max-width:780px) { .takeaway-grid { grid-template-columns:repeat(2,1fr); } }
    @media (max-width:520px) { .takeaway-grid { grid-template-columns:1fr; } }
    .tcard { background:var(--tint); border:1px solid var(--border); border-top:3px solid var(--blue); border-radius:6px; padding:0.85rem 0.95rem; }
    .tcard.coral { border-top-color:var(--coral); }
    .tcard.teal { border-top-color:var(--teal); }
    .tcard.amber { border-top-color:var(--amber); }
    .tcard.purple { border-top-color:var(--purple); }
    .tcard h3 { margin:0 0 0.35rem; font-size:0.94rem; color:var(--navy); line-height:1.3; }
    .tcard p { margin:0; font-size:0.84rem; color:var(--ink); line-height:1.5; }
    .tnum { display:inline-block; font-size:0.7rem; font-weight:800; color:var(--muted); text-transform:uppercase; letter-spacing:0.06em; margin-bottom:0.25rem; }
    .cta-row { display:flex; flex-wrap:wrap; gap:0.65rem; align-items:center; }
    .btn-ghost { display:inline-block; border:1px solid #0f766e; color:#0f766e !important; background:#fff; padding:0.42rem 0.9rem; border-radius:6px; font-weight:700; text-decoration:none !important; font-size:0.86rem; }
    .btn-ghost:hover { background:#f0fdfa; }
    .tbl-grp td { text-align:left; background:#f1f5f9; color:var(--navy); font-weight:700; font-size:0.76rem; text-transform:uppercase; letter-spacing:0.04em; padding:0.42rem 0.6rem; }
    .tbl-total td { background:#f0fdfa; font-weight:600; border-top:1.5px solid var(--teal); border-bottom:1.5px solid var(--navy); }
    th.txt, td.txt { text-align:left; }
    details.dls-list { margin-top:0.45rem; font-size:0.8rem; color:var(--muted); border-top:1px dashed var(--border); padding-top:0.35rem; }
    details.dls-list summary { cursor:pointer; color:var(--blue); font-weight:600; list-style-position:inside; }
    details.dls-list summary:focus-visible { outline:2px solid var(--blue); outline-offset:2px; border-radius:3px; }
    details.dls-list p { margin:0.3rem 0 0; font-size:0.78rem; color:var(--ink); line-height:1.45; }
    @media print {
      .skip-link { display:none; }
      header { background:#fff; color:#000; border-bottom:2px solid #000; }
      header .kicker { color:#0369a1; }
      header .subtitle, header .meta { color:#334155; }
      header .meta a { color:#0369a1; }
      header .meta a[aria-current="page"] { color:#000; }
      header .btn-cta { background:transparent; color:#0f766e !important; border:1px solid #0f766e; }
      h1, h2, h3 { break-after:avoid; page-break-after:avoid; }
      figure, .kpi, .callout, .tcard, .card-box, details.dls-list { break-inside:avoid; page-break-inside:avoid; }
      .takeaway-grid { grid-template-columns:repeat(2,1fr); }
      .table-wrap { overflow:visible; }
      table { font-size:0.68rem; }
      thead { display:table-header-group; }
      tr { break-inside:avoid; page-break-inside:avoid; }
      th, td { padding:0.24rem 0.3rem; }
      th { white-space:normal; }
    }
"""


def _strip_media_print(css: str) -> str:
    """Remove @media print { ... } blocks while respecting nested braces."""
    out: list[str] = []
    i = 0
    n = len(css)
    while i < n:
        m = re.search(r"@media\s+print\s*\{", css[i:])
        if not m:
            out.append(css[i:])
            break
        start = i + m.start()
        out.append(css[i:start])
        brace_pos = i + m.end() - 1
        depth = 0
        j = brace_pos
        while j < n:
            if css[j] == "{":
                depth += 1
            elif css[j] == "}":
                depth -= 1
                if depth == 0:
                    j += 1
                    break
            j += 1
        i = j
    return "".join(out)


def _fmt_people(k_val: float) -> str:
    if k_val >= 1000.0:
        return f"{k_val / 1000.0:.1f}M"
    return f"{k_val:,.0f}k"


def _fmt_cost(b_val: float) -> str:
    if b_val <= 0.05:
        return "Employer-paid (excl. public payroll & price pass-through)"
    return f"PHP {b_val:,.1f}B"


def build_summary_html(out_dir: Path, base_css: str, date_str: str, site_url: str = DEFAULT_SITE_URL) -> str:
    ns = pd.read_csv(out_dir / "d3_national_pillar_summary.csv").set_index("pillar_key")
    bk = pd.read_csv(out_dir / "d3_regional_dignified_basket.csv")
    lad = pd.read_csv(out_dir / "d4_living_standards_ladder.csv")
    mv = pd.read_csv(out_dir / "d4_multiverse_sensitivity.csv")
    scj = pd.read_csv(out_dir / "d4_spec_curve_joint_inference.csv").iloc[0]
    sf = pd.read_csv(out_dir / "d4_regional_dignity_shortfall.csv")
    dls_n = pd.read_csv(out_dir / "d2_apis_dls_national.csv").set_index("indicator")
    hph = pd.read_csv(out_dir / "d5_housing_burden_and_4ph.csv").query("regn == 0").iloc[0]
    che25 = pd.read_csv(out_dir / "d5_catastrophic_health_che.csv").query("year == 2025").iloc[0]
    che_v2 = pd.read_csv(out_dir / "d5_che_vol2_decomposition.csv")
    che_hi = che_v2[che_v2["group"].str.contains("CHE >10%")].iloc[0]
    lw = pd.read_csv(out_dir / "d6_regional_living_wage.csv")
    wa = pd.read_csv(out_dir / "d6_wage_audit_by_sector_occ.csv")
    wa_all = wa.query("group_key == 'All Wage Earners'").iloc[0]
    wa_ncr = wa.query("panel == 'Region' and group_key == 'NCR'").iloc[0]
    arch = pd.read_csv(out_dir / "d6_household_archetypes_18reg.csv").query("regn == 0")
    dml_pwd = float(pd.read_csv(out_dir / "d6b_pwd_dml_dr_cate.csv").iloc[0]["extra_cost_pct"])
    tod_nat = pd.read_csv(out_dir / "d6_time_overwork_dignity.csv").set_index("group").loc["National"]
    sae = pd.read_csv(out_dir / "d7_sae_112_provinces.csv")
    m26 = pd.read_csv(out_dir / "d7_2026_col_crisis_microsim.csv").iloc[0]
    pol = pd.read_csv(out_dir / "d7_policy_counterfactuals.csv")
    mvpf = pd.read_csv(out_dir / "d7_policy_mvpf_ranking.csv")

    dlf4 = float(ns.loc["dlf_4_owner_mo", "national_4pax_mo"])
    dlf4_u = float(ns.loc["dlf_4_owner_mo", "urban_4pax_mo"])
    dlf4_r = float(ns.loc["dlf_4_owner_mo", "rural_4pax_mo"])
    srl4 = float(ns.loc["srl_4_owner_mo", "national_4pax_mo"])
    srl_diff = srl4 - dlf4
    h_nat = float(ns.loc["p2_housing_owner", "national_4pax_mo"])
    h_min = float(bk["p2_housing_owner"].min())
    h_ncr = float(bk.loc[bk["regn"] == 13, "p2_housing_owner"].iloc[0])
    hl_nat = float(ns.loc["p4_health", "national_4pax_mo"])
    mv_p0_min = float(mv["p0_pct"].min())
    mv_p0_max = float(mv["p0_pct"].max())
    mv_p0_med = float(scj["obs_median_p0_pct"])

    inc25 = lad[(lad["year"] == 2025) & (lad["metric"] == "PCINC")].iloc[0]
    psa_p0 = float(inc25["cum_p0_psa_pct"])
    dlf_p0 = float(inc25["p0_dlf_eoscale_pct"])
    mid_gap = dlf_p0 - psa_p0
    pop_k_2025 = float(inc25["pop_m_total"]) * 1000.0
    tot_pp = float(m26["delta_p0_statutory_vs_base_pp"])
    infl_pp = float(m26["delta_p0_hh_specific_pp"])
    tot_26_k = tot_pp / 100.0 * pop_k_2025
    infl_26_k = infl_pp / 100.0 * pop_k_2025
    stat_26_k = float(m26["extra_persons_statutory_shock_k"])

    all10_pct = float(dls_n.loc["dls_all_10_ok", "achieved_pop_pct"])
    core_pct = float(dls_n.loc["dls_core_ok", "achieved_pop_pct"])

    w_pop = lw["pop_w_m"].to_numpy(dtype=float)
    nat_lw_mo = float(np.average(lw["gross_lw_emp_fte_mo"], weights=w_pop))
    nat_lw_d = float(np.average(lw["daily_lw_emp_fte_26d"], weights=w_pop))
    nat_fte = float(np.average(lw["empirical_fte_workers"], weights=w_pop))
    ncr_lw = lw[lw["regn"] == 13].iloc[0]
    bicol_lw = lw[lw["region_short"] == "Bicol"].iloc[0]
    barmm_lw = lw[lw["region_short"] == "BARMM"].iloc[0]

    sf_hi = sf.sort_values("p0_dlf_inc_pct", ascending=False).head(3)
    sf_lo = sf.sort_values("p0_dlf_inc_pct", ascending=True).head(2)
    prov_hi = sae.iloc[0]
    prov_lo = sae.iloc[-1]

    # Visual budget bar + 2-column plain breakdown
    segs = []
    brows = []
    for key, plain, col in _PILLAR_PLAIN:
        amt = float(ns.loc[key, "national_4pax_mo"])
        pct = float(ns.loc[key, "share_of_dlf_pct"])
        segs.append(
            f'<div class="bar-seg" style="width:{pct:.2f}%;background:{col};" '
            f'title="{html_mod.escape(plain, quote=True)}: PHP {amt:,.0f} ({pct:.1f}%)"></div>'
        )
        brows.append(
            f'<div class="brow"><span class="brow-lbl"><span class="sw" style="background:{col};"></span>'
            f'{html_mod.escape(plain, quote=True)}</span>'
            f'<span class="brow-val">PHP {amt:,.0f} <span class="brow-pct">({pct:.1f}%)</span></span></div>'
        )

    # Compact household-size pill strip
    arch_map = {
        "Single Adult (1A)": "Single adult",
        "Solo Parent + 1 Child (1A+1C)": "Solo parent + 1 kid",
        "Elderly Couple (2 Seniors 65+)": "Senior couple",
        "Reference Family (2A+2C)": "Family of 4",
        "PSA/DEPDev Family (2A+3C)": "Family of 5",
    }
    pills = []
    for raw_lbl, short_lbl in arch_map.items():
        hit = arch[arch["archetype_label"] == raw_lbl]
        if not hit.empty:
            val = float(hit.iloc[0]["net_dlf_owner_mo"])
            pills.append(f'<span class="pill">{html_mod.escape(short_lbl, quote=True)}: <strong>PHP {val:,.0f}/mo</strong></span>')

    # Policy lookup helper
    pol_by_k = {str(r["lever_name"]).split(".")[0]: r for _, r in pol.iterrows()}
    mv_by_k = {str(r["lever_name"]).split(".")[0]: r for _, r in mvpf.iterrows()}

    line_sum = sum(round(float(ns.loc[k, "national_4pax_mo"])) for k, _, _ in _PILLAR_PLAIN)
    base_p0 = float(pol[pol["category"] == "Baseline"].iloc[0]["p0_dlf_after_pct"])
    lev27_cost_sum_b = sum(float(pol_by_k[k]["fiscal_cost_php_b"]) for k in ("2", "3", "4", "5", "6", "7"))
    lev27_lifted_sum_k = sum(float(pol_by_k[k]["persons_lifted_k"]) for k in ("2", "3", "4", "5", "6", "7"))

    def _pol_row(
        key: str,
        plain_name: str,
        why: str,
        *,
        is_employer_paid: bool = False,
        is_baseline_averted: bool = False,
        row_class: str = "",
    ) -> str:
        pr = pol_by_k[key]
        mr = mv_by_k.get(key)
        cost_txt = _fmt_cost(float(pr["fiscal_cost_php_b"]))
        p0_after = float(pr["p0_dlf_after_pct"])
        if is_baseline_averted:
            after_txt = f"{p0_after:.2f}% (baseline)"
            lifted_txt = f"{_fmt_people(float(pr['persons_lifted_k']))} kept above floor (averted; already in baseline)"
            unfort_p0 = p0_after - float(pr["delta_p0_pp"])
            val_txt = (
                f"Already built into the {p0_after:.2f}% baseline (without fortification, shortfall would be "
                f"{unfort_p0:.2f}%). Modeled diet-cost gap avoided (~PHP {float(pr['deficit_reduction_php_b']):,.1f}B/yr "
                f"on PHP {float(pr['fiscal_cost_php_b']):,.1f}B/yr outlay) far exceeds program cost."
            )
        else:
            after_txt = f"{p0_after:.2f}%"
            lifted_txt = _fmt_people(float(pr["persons_lifted_k"]))
            if mr is not None:
                sv = str(mr["sw_mvpf_gamma1"])
                if sv == "inf":
                    val_txt = "Modeled benefits far exceed program outlay."
                elif is_employer_paid:
                    val_txt = f"{why} (~PHP {float(sv):.2f} in family value per PHP 1 of employer/economic cost)."
                else:
                    val_txt = f"{why} (~PHP {float(sv):.2f} in family value per PHP 1 of net public cost)."
            else:
                val_txt = why
        cls_attr = f' class="{html_mod.escape(row_class, quote=True)}"' if row_class else ""
        return (
            f"<tr{cls_attr}><td><strong>{html_mod.escape(plain_name, quote=True)}</strong></td>"
            f"<td>{html_mod.escape(cost_txt, quote=True)}</td>"
            f"<td>{html_mod.escape(after_txt, quote=True)}</td>"
            f"<td>{html_mod.escape(lifted_txt, quote=True)}</td>"
            f'<td class="txt">{html_mod.escape(val_txt, quote=True)}</td></tr>'
        )

    pol_html = "\n".join([
        f'<tr class="tbl-grp"><td colspan="5">Direct Public-Service Programs (Levers 2-7: incremental drops below the {base_p0:.2f}% baseline)</td></tr>',
        _pol_row("2", "PhilHealth 10%-OOP health cap (Lever 2)", "Caps family medical bills at 10% of spending"),
        _pol_row("3", "Public childcare / ECCD for kids under 6 (Lever 3)", "Helps second earners and solo parents work more"),
        _pol_row("4", "Bottom-40% rent & utility cap (Lever 4)", "Caps cash rent and utilities at 30% of cash income for low-income renters"),
        _pol_row("5", "Commuter fare discount (-30%) (Lever 5)", "Cuts daily travel costs for working families"),
        _pol_row("6", "Electricity lifeline + PHP 300 cooking gas voucher (Lever 6)", "Direct bill relief for lower-income homes"),
        _pol_row("7", "PHP 50B targeted cash + disability grant (Lever 7)", "Extra PHP 1,000/mo for disability homes plus cash top-up"),
        _pol_row(
            "9",
            "Combined public services package (Levers 2-7)",
            "Combines all 6 public-service programs above (Levers 2-7; excludes fortification and wage hike)",
            row_class="tbl-total",
        ),
        '<tr class="tbl-grp"><td colspan="5">Employer-Paid Wage Policy (separate from the public-services package)</td></tr>',
        _pol_row(
            "8b",
            "+PHP 100/day minimum wage hike (Lever 8b)",
            "Strongest single lift without public fiscal spending; assumes 30% informal spillover and includes modeled job-loss risk",
            is_employer_paid=True,
        ),
        f'<tr class="tbl-grp"><td colspan="5">Baseline Protection Already Built Into the {base_p0:.2f}% Floor (Not an Additional Drop)</td></tr>',
        _pol_row(
            "1",
            "Enriching staple food: rice, flour, oil (Lever 1, RA 8976)",
            "",
            is_baseline_averted=True,
        ),
    ])

    base_url = (site_url.strip() if site_url.strip().startswith(("http://", "https://")) else DEFAULT_SITE_URL).rstrip("/")
    og_title = "Plain-English Summary: What Does a Decent Life Cost in the Philippines?"
    og_desc = (
        f"A decent budget for a Filipino family of 4 costs PHP {dlf4:,.0f}/mo in 2025 "
        f"({dlf_p0:.1f}% below floor vs. {psa_p0:.1f}% official poverty; "
        f"{m26['p0_dlf_2026_statutory_shock_pct']:.1f}% in 2026 constant-income stress test). "
        "Plain-English takeaways from 499,213 PSA households."
    )
    og_url = f"{base_url}/summary.html"
    og_img = f"{base_url}/figures/fig1_living_standards_ladder.png"

    combined_css = _strip_media_print(base_css) + _SUMMARY_CSS
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="description" content="{html_mod.escape(og_desc, quote=True)}">
<link rel="canonical" href="{html_mod.escape(og_url, quote=True)}">
{FAVICON_LINK}
<meta property="og:type" content="article">
<meta property="og:title" content="{html_mod.escape(og_title, quote=True)}">
<meta property="og:description" content="{html_mod.escape(og_desc, quote=True)}">
<meta property="og:url" content="{html_mod.escape(og_url, quote=True)}">
<meta property="og:image" content="{html_mod.escape(og_img, quote=True)}">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="{html_mod.escape(og_title, quote=True)}">
<meta name="twitter:description" content="{html_mod.escape(og_desc, quote=True)}">
<meta name="twitter:image" content="{html_mod.escape(og_img, quote=True)}">
<title>Plain-English Summary | Philippine Dignified Living Cost</title>
<style>{combined_css}</style></head>
<body>
<a class="skip-link" href="#main-content">Skip to main content</a>
<header><div class="wrap">
  <div class="kicker">Quick Guide &middot; Plain-English Summary</div>
  <h1>What Does a Decent Life Cost in the Philippines?</h1>
  <p class="subtitle">Findings from our 2021-2026 study of nearly 500,000 Filipino households, in plain language.</p>
  <nav class="meta" aria-label="Primary">
    <span>Updated {html_mod.escape(date_str, quote=True)}</span>
    <a href="summary.html" aria-current="page">Plain-English Summary</a>
    <a href="calculator.html" class="btn-cta">Open Calculator</a>
    <a href="index.html">Full Report (16 Charts)</a>
    <a href="methodology.html">Methodology</a>
    <a href="data-policy.html">Data Policy</a>
    <a href="{DEFAULT_REPO_URL}" target="_blank" rel="noopener noreferrer">GitHub Repo</a>
  </nav>
</div></header>

<main id="main-content" tabindex="-1"><div class="wrap">
  <div class="kpi-grid">
    <div class="kpi">
      <div class="kpi-label">Decent Monthly Budget (4 People)</div>
      <div class="kpi-val">PHP {dlf4:,.0f}/mo</div>
      <div class="kpi-note">City: PHP {dlf4_u:,.0f} &middot; Rural: PHP {dlf4_r:,.0f}. Shock-resilient tier: PHP {srl4:,.0f}/mo (+PHP {srl_diff:,.0f} for typhoon recovery, health-shock reserve &amp; emergency savings).</div>
    </div>
    <div class="kpi coral">
      <div class="kpi-label">Living Below a Decent Floor</div>
      <div class="kpi-val">{dlf_p0:.1f}%</div>
      <div class="kpi-note">Official poverty counts only {psa_p0:.1f}% (bare survival), leaving out {mid_gap:.1f}% who still fall short.</div>
    </div>
    <div class="kpi teal">
      <div class="kpi-label">Needed Wage Per Worker</div>
      <div class="kpi-val">PHP {nat_lw_d:,.0f}/day</div>
      <div class="kpi-note">PHP {nat_lw_mo:,.0f}/mo gross (if {nat_fte:.2f} workers share bills). {wa_all['pct_below_lw_emp_fte']:.1f}% of paid workers earn less.</div>
    </div>
    <div class="kpi amber">
      <div class="kpi-label">2026 Stress-Test Shortfall</div>
      <div class="kpi-val">{m26['p0_dlf_2026_statutory_shock_pct']:.1f}%</div>
      <div class="kpi-note">Constant-income stress test holding 2025 nominal incomes flat (ignoring 2026 wage growth and consumer substitution): +{tot_pp:.1f} pp (~{_fmt_people(tot_26_k)} more people) vs. 2025 using 2026 prices/tariffs (2026 FIES unreleased).</div>
    </div>
  </div>

  <h2 id="where-every-peso-goes">Where Every Peso Goes (Family of 4, 2025)</h2>
  <div class="card-box">
    <div class="bar-stack">{"".join(segs)}</div>
    <div class="budget-grid">{"".join(brows)}</div>
    <div class="pill-strip">{"".join(pills)}</div>
    <p class="s-note">Note: Safe housing (PHP {h_nat:,.0f}/mo) is a national average blending owner-equivalent rent and rural floors (PHP {h_min:,.0f}/mo), whereas NCR starts at PHP {h_ncr:,.0f}/mo. Routine health (PHP {hl_nat:,.0f}/mo) is a non-catastrophic baseline excluding major illness or hospitalization. Across 128 methodological specifications, the 2025 national shortfall spans {mv_p0_min:.1f}%-{mv_p0_max:.1f}% (median {mv_p0_med:.1f}%; the {dlf_p0:.1f}% headline sits below the {mv_p0_med:.1f}% median because it uses the fortified diet and owner-equivalent housing baseline). Displayed integers and 1-decimal percentages across cards and charts are independently rounded from exact values (e.g., budget items sum to PHP {line_sum:,} vs. PHP {dlf4:,.0f} exact total; official poverty {psa_p0:.2f}% + gap {mid_gap:.2f} pp = {dlf_p0:.2f}% below floor).</p>
  </div>

  <h2 id="key-findings">Six Key Findings</h2>
  <div class="takeaway-grid">
    <div class="tcard coral">
      <div class="tnum">Takeaway 1</div>
      <h3>Official poverty only counts survival</h3>
      <p>PSA's line covers only bare minimum food and basics, putting poverty at {psa_p0:.1f}%. Add decent housing, clean water, transit, and internet, and {dlf_p0:.1f}% fall short. In APIS 2022 (the latest available PSA wave), only {all10_pct:.1f}% met all 10 basic home standards ({core_pct:.1f}% met the 4 core basics: durable shelter, safe water, private sanitation, and electricity).</p>
      <details class="dls-list"><summary>all 10 basic home standards</summary><p>(1) durable shelter, (2) non-crowded space, (3) secure tenure, (4) safe water, (5) private sanitation + soap, (6) electricity + fridge, (7) smartphone + internet, (8) public transit, (9) PhilHealth + zero out-of-school kids 6-15, (10) climate shock resilience. <a href="methodology.html#apis-dls">Full definitions in Methodology</a>.</p></details>
    </div>
    <div class="tcard teal">
      <div class="tnum">Takeaway 2</div>
      <h3>Minimum wages lag outside Manila</h3>
      <p>In Metro Manila, the PHP {ncr_lw['nwpc_2025_daily_php']:,.0f}/day minimum nearly matches a shared living wage (PHP {ncr_lw['daily_lw_emp_fte_26d']:,.0f}/day). Outside Manila, gaps are wide: Bicol pays PHP {bicol_lw['nwpc_2025_daily_php']:,.0f} vs PHP {bicol_lw['daily_lw_emp_fte_26d']:,.0f} needed; BARMM pays PHP {barmm_lw['nwpc_2025_daily_php']:,.0f} vs PHP {barmm_lw['daily_lw_emp_fte_26d']:,.0f}. Supporting a family of 4 on one paycheck needs PHP {ncr_lw['daily_lw_1fte_26d']:,.0f}/day in NCR ({wa_ncr['pct_below_lw_1fte']:.1f}% of NCR paid workers earn less); nationwide, {wa_all['pct_below_lw_1fte']:.1f}% of paid workers earn below their regional single-earner living wage.</p>
    </div>
    <div class="tcard">
      <div class="tnum">Takeaway 3</div>
      <h3>Your province shapes the odds</h3>
      <p>Shortfalls are highest in {sf_hi.iloc[0]['region_short']} ({sf_hi.iloc[0]['p0_dlf_inc_pct']:.1f}%), {sf_hi.iloc[1]['region_short']} ({sf_hi.iloc[1]['p0_dlf_inc_pct']:.1f}%), and {sf_hi.iloc[2]['region_short']} ({sf_hi.iloc[2]['p0_dlf_inc_pct']:.1f}%), compared with {sf_lo.iloc[1]['region_short']} ({sf_lo.iloc[1]['p0_dlf_inc_pct']:.1f}%) and {sf_lo.iloc[0]['region_short']} ({sf_lo.iloc[0]['p0_dlf_inc_pct']:.1f}%). Across 112 provinces and major cities, small-area modeled estimates range from {prov_lo['p_eblup_pct']:.1f}% ({prov_lo['atomic_domain'].title()}, model-smoothed with a very wide margin of error; 95% CI {prov_lo['ci95_low_pct']:.1f}%-{prov_lo['ci95_high_pct']:.1f}%) to {prov_hi['p_eblup_pct']:.1f}% ({prov_hi['atomic_domain'].title()}).</p>
    </div>
    <div class="tcard coral">
      <div class="tnum">Takeaway 4</div>
      <h3>One medical bill can undo years of work</h3>
      <p>{che25['sdg382_2025_pop_pct']:.1f}% of Filipinos face hardship from health costs, and out-of-pocket bills push {che25['dropped_below_dlf_pp']:.1f}% ({che25['dropped_below_dlf_m']:.1f} million people) below a decent floor. Among hardest-hit families, {che_hi['share_medicines_pct']:.1f}% goes to medicines and {che_hi['share_inpatient_pct']:.1f}% to hospital stays.</p>
    </div>
    <div class="tcard purple">
      <div class="tnum">Takeaway 5</div>
      <h3>Renters, women, and PWDs face extra costs</h3>
      <p>Counting hypothetical free rent for homeowners masks +{hph['imputed_rent_illusion_dlf_pp']:.1f} percentage points of cash shortfalls (raising the share below a decent floor from {hph['p0_dlf_full_inc_pct']:.1f}% to {hph['p0_dlf_cash_inc_pct']:.1f}%). Separately, {hph['renter_rim_shelter_poor_pct']:.1f}% of renters are left with too little cash for food and other non-housing basics after paying rent and utilities (residual-income shelter poverty). Unpaid caregiving leaves {tod_nat['pct_female_time_poor']:.1f}% of women time-poor vs. {tod_nat['pct_male_time_poor']:.1f}% of men, adding +{tod_nat['hidden_indiv_limtip_gap_pp']:.1f} pp to the shortfall when time deficits are priced ({tod_nat['pct_below_indiv_limtip_dlf']:.1f}%). Households with a person with disability face an estimated ~{dml_pwd:.1f}% income-equivalent extra cost just to reach the same living standard, and need 25% to 55% more for full assistive support.</p>
    </div>
    <div class="tcard amber">
      <div class="tnum">Takeaway 6</div>
      <h3>2026 price hikes add pressure</h3>
      <p>Because 2026 FIES microdata is not yet released, 2026 is a constant-income stress test holding 2025 nominal incomes flat (ignoring 2026 wage growth and consumer substitution) while applying 2026 prices and tariffs to 2025 FIES-LFS households. The shortfall jumps +{tot_pp:.1f} pp ({m26['p0_dlf_2025_base_pct']:.1f}% to {m26['p0_dlf_2026_statutory_shock_pct']:.1f}%, about {_fmt_people(tot_26_k)} more people). General +{m26['uniform_dls_infl_25_26_pct']:.1f}% basket inflation drives +{infl_pp:.1f} pp (~{_fmt_people(infl_26_k)}), and the September 2026 jeepney and bus fare hikes (+{m26['ltfrb_2026_fare_hike_pct']:.1f}%) and Manila water hike (+{m26['mwss_2026_water_hike_pct']:.1f}%) push roughly {_fmt_people(stat_26_k)} extra people below a decent floor.</p>
    </div>
  </div>

  <h2 id="policy-options">What Policies Help the Most?</h2>
  <div class="table-wrap" style="margin-top:0.6rem;"><table>
    <caption>Simulated 2025 policy options estimated from FIES-LFS 2025 survey data (baseline shortfall: {base_p0:.2f}%; matches Full Report Table 2).</caption>
    <thead><tr><th scope="col">Policy Option</th><th scope="col">Public Cost / Yr</th><th scope="col">Shortfall After</th><th scope="col">People Lifted</th><th scope="col" class="txt">Plain Takeaway</th></tr></thead>
    <tbody>{pol_html}</tbody>
  </table></div>
  <p class="s-note" style="margin-top:-1.1rem;margin-bottom:1.4rem;">Note: &ldquo;Family value per PHP 1&rdquo; reflects inequality-weighted social welfare value (gamma = 1, which values PHP 1 reaching lower-income households higher than PHP 1 to higher-income households). Lever 8b's PHP {float(mv_by_k['8b']['sw_mvpf_gamma1']):.2f} ratio divides by gross employer payroll bill (zero direct public outlay), whereas Levers 2-7 divide by net public fiscal cost. Displayed costs and headcounts are independently rounded from exact estimates (Levers 2-7 sum to PHP {lev27_cost_sum_b:,.2f}B, rounded to PHP {float(pol_by_k['9']['fiscal_cost_php_b']):,.1f}B). The combined lift ({_fmt_people(float(pol_by_k['9']['persons_lifted_k']))}) exceeds the sum of individual Lever 2-7 lifts ({_fmt_people(lev27_lifted_sum_k)}) because stacked reliefs lift households no single lever lifts alone. See <a href="index.html">Full Report Table 2</a> for alternative minimum-wage scenarios (8a, 8c) and annual dignity deficit cuts.</p>

  <div class="callout teal">
    <div><strong>Check your own household:</strong> Pick your region, family size, rent or homeownership, and bills to see what a decent budget looks like for you. Nothing you enter leaves your browser.</div>
    <div class="cta-row">
      <a href="calculator.html" class="btn-cta">Calculate Your Own Budget &rarr;</a>
      <a href="index.html" class="btn-ghost">Read the Full 16-Chart Report</a>
    </div>
  </div>
</div></main>
<footer><div class="wrap"><p style="margin:0;">Updated {html_mod.escape(date_str, quote=True)}. Built from official Philippine Statistics Authority surveys (FIES, FIES-LFS, APIS), DOE LPG prices, MWSS-RO water tariffs, LTFRB fare guides, DOLE-NWPC wage orders, BSP RREPI, NDHS 2022, Meralco rates archive (2022-2026), NEA reports (2024-2025), and PhilHealth Stats &amp; Charts (2022-2026 1H). See <a href="index.html">Full Report</a> &middot; <a href="calculator.html">Calculator</a> &middot; <a href="methodology.html">Methodology</a> &middot; <a href="data-policy.html">Data Policy</a>.</p><p class="cite-note"><strong>About / Cite &amp; Verify:</strong> Philippine Dignified Living Cost Project (2026), <em>The Cost of a Dignified Life in the Philippines (2021-2026, v2.0)</em>. This benchmark complements the official PSA survival poverty line using PSA's own public-use microdata and official agency schedules. Full code, frozen CSVs, and replication docs: <a href="{DEFAULT_REPO_URL}" target="_blank" rel="noopener noreferrer">github.com/KingSSIBAL/ph-dignified-living</a> (Code: MIT; Report, figures &amp; derived CSVs: CC-BY-4.0).</p></div></footer>
<script>
(function () {{
  let openedForPrint = [];
  window.addEventListener("beforeprint", function () {{
    openedForPrint = [];
    document.querySelectorAll("details.dls-list").forEach(function (el) {{
      if (!el.open) {{ el.open = true; openedForPrint.push(el); }}
    }});
  }});
  window.addEventListener("afterprint", function () {{
    openedForPrint.forEach(function (el) {{ el.open = false; }});
    openedForPrint = [];
  }});
}})();
</script>
</body></html>"""
    return to_ascii(page)
