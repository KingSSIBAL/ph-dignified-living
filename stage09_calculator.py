"""Stage 9 interactive client-side household budget & 2025/2026 living-wage calculator page builder."""
from __future__ import annotations

import html as html_mod
import json
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_SITE_URL = "https://kingssibal.github.io/ph-dignified-living"
FAVICON_LINK = '<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg xmlns=%27http://www.w3.org/2000/svg%27 viewBox=%270 0 32 32%27%3E%3Crect width=%2732%27 height=%2732%27 rx=%276%27 fill=%27%230f172a%27/%3E%3Ctext x=%2716%27 y=%2722%27 font-family=%27Arial,sans-serif%27 font-size=%2716%27 font-weight=%27bold%27 text-anchor=%27middle%27 fill=%27%2338bdf8%27%3EPH%3C/text%3E%3C/svg%3E">'



def to_ascii(s: str) -> str:
    return s.encode("ascii", "xmlcharrefreplace").decode("ascii")


def build_calculator_html(out_dir: Path, base_css: str, site_url: str = DEFAULT_SITE_URL, date_str: str = "2026-12-25") -> str:
    basket = pd.read_csv(out_dir / "d3_regional_dignified_basket.csv")
    lw = pd.read_csv(out_dir / "d6_regional_living_wage.csv")
    shortfall = pd.read_csv(out_dir / "d4_regional_dignity_shortfall.csv")
    proj26 = pd.read_csv(out_dir / "d7_dls_2026_projection.csv")
    pwd = pd.read_csv(out_dir / "d6_disability_extra_cost.csv")
    pal = pd.read_csv(out_dir / "f3_palatability_pareto.csv")
    dml_pwd_p = out_dir / "d6b_pwd_dml_dr_cate.csv"
    dml_pwd_pct = float(pd.read_csv(dml_pwd_p).iloc[0]["extra_cost_pct"]) if dml_pwd_p.exists() else 7.76
    v2_df = pd.read_csv(out_dir / "d3_vol2_granular_nonfood.csv")
    cc_col = "v2_childcare_users_2025_mo" if "v2_childcare_users_2025_mo" in v2_df.columns else "v2_childcare_2025_mo"
    cc_map = {int(rg_c): float(np.clip(grp[cc_col].mean(), 900.0, 6000.0)) for rg_c, grp in v2_df.groupby("regn")}
    psa_u3 = pd.read_csv(out_dir / "u3_regional_milp_affordability.csv").set_index("regn")

    m_pal = float(pal[(pal["profile"] == "AdultMale_2000kcal_Unfortified") & (pal["lambda"] == 250.0)]["daily_php"].iloc[0])
    f_fort = float(pal[(pal["profile"].str.contains("RA8976")) & (pal["lambda"] == 250.0)]["daily_php"].iloc[0])

    p_map = {int(r["regn"]): r for _, r in proj26.iterrows()}
    lw_map = {int(r["regn"]): r for _, r in lw.iterrows()}
    sf_map = {int(r["regn"]): r for _, r in shortfall.iterrows()}

    strata = {}
    for _, r in basket.iterrows():
        rg, u = int(r["regn"]), int(r["urb"])
        key = f"{rg}_{u}"
        pr = p_map[rg]
        lwr = lw_map[rg]
        sfr = sf_map[rg]
        strata[key] = {
            "regn": rg,
            "region": str(r["region_short"]),
            "urb": u,
            "urb_label": str(r["urb_label"]),
            "p1_food_fort": float(r["p1_food_fort"]),
            "p1_food_unfort": float(r["p1_food_unfort"]),
            "p1_food_raw": float(r["p1_food_raw_milp"]),
            "p2_housing_owner": float(r["p2_housing_owner"]),
            "p2_housing_renter": float(r["p2_housing_renter"]),
            "p3_utilities": float(r["p3_utilities"]),
            "p3_elec": float(r["p3_elec"]) if "p3_elec" in r else float(r["p3_utilities"]) * 0.50,
            "p3_water": float(r["p3_water"]) if "p3_water" in r else 0.0,
            "p3_cooling_addon": float(r["p3_cooling_addon_mo"]) if "p3_cooling_addon_mo" in r else 0.0,
            "childcare_mo": round(cc_map.get(rg, 900.0), 2),
            "p4_health": float(r["p4_health"]),
            "p5_transport": float(r["p5_transport"]),
            "p6_education": float(r["p6_education"]),
            "p7_digital": float(r["p7_digital"]),
            "p8_cloth_hygiene": float(r["p8_cloth_hygiene"]),
            "p9_furn_social": float(r["p9_furn_social"]),
            "srl_mult": float(r["srl_mult"]),
            "emp_fte": float(lwr["empirical_fte_workers"]),
            "nwpc_daily": float(lwr["nwpc_2025_daily_php"]),
            "infl_25_26": 1.0 + float(pr["dls_infl_25_26_pct"]) / 100.0,
            "p0_psa": float(sfr["p0_psa_inc_pct"]),
            "p0_dlf": float(sfr["p0_dlf_inc_pct"]),
            "psa_pt_pc_mo": float(psa_u3.loc[rg, "psa_pt_2025_yr"]) / 12.0,
        }

    regions_list = [{"regn": int(r["regn"]), "name": str(r["region_short"])} for _, r in lw.sort_values("regn").iterrows()]
    order = [13, 14, 1, 2, 3, 4, 17, 5, 6, 18, 7, 8, 9, 10, 11, 12, 16, 19]
    reg_by_id = {x["regn"]: x for x in regions_list}
    regions_ordered = [reg_by_id[k] for k in order if k in reg_by_id]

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

    f_fort_r = round(f_fort / m_pal, 4)
    payload = {
        "regions": regions_ordered,
        "strata": strata,
        "pwd_extra_pct": float(pwd.iloc[0]["extra_cost_pct"]),
        "pwd_dml_pct": round(dml_pwd_pct, 2),
        "ltfrb_hike_25_26": round(ltfrb_hike, 4),
        "mwss_hike_25_26": round(mwss_hike, 4),
        "f_fort_ratio": f_fort_r,
        "ame4_fort": round(1.0 + f_fort_r + 0.72 + 0.58, 4),
        "days_6wk": round(313.0 / 12.0, 4),
    }
    data_json = json.dumps(payload, separators=(",", ":")).replace("<", "\\u003c").replace(">", "\\u003e")

    base_url = (site_url.strip() if site_url.strip().startswith(("http://", "https://")) else DEFAULT_SITE_URL).rstrip("/")
    og_title = "Philippine Dignified Living Cost & Living Wage Calculator (2025-2026)"
    og_desc = (
        "Interactive browser calculator: estimate 10-pillar dignified household budgets and 2025/2026 "
        "gross living wages across 18 Philippine regions, family sizes, disability tracks, and policy options."
    )
    og_url = f"{base_url}/calculator.html"
    og_img = f"{base_url}/figures/fig2_dignified_basket_10pillars.png"
    escaped_date = html_mod.escape(date_str, quote=True)

    calc_html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="description" content="{html_mod.escape(og_desc, quote=True)}">
<link rel="canonical" href="{html_mod.escape(og_url, quote=True)}">
{FAVICON_LINK}
<meta property="og:type" content="website">
<meta property="og:title" content="{html_mod.escape(og_title, quote=True)}">
<meta property="og:description" content="{html_mod.escape(og_desc, quote=True)}">
<meta property="og:url" content="{html_mod.escape(og_url, quote=True)}">
<meta property="og:image" content="{html_mod.escape(og_img, quote=True)}">
<meta name="twitter:card" content="summary_large_image">
<meta name="twitter:title" content="{html_mod.escape(og_title, quote=True)}">
<meta name="twitter:description" content="{html_mod.escape(og_desc, quote=True)}">
<meta name="twitter:image" content="{html_mod.escape(og_img, quote=True)}">
<title>Interactive Dignified Living Cost &amp; Living Wage Calculator | Philippines 2025-2026</title>
<style>
{base_css}
  .sr-only {{ position:absolute; width:1px; height:1px; padding:0; margin:-1px; overflow:hidden; clip:rect(0,0,0,0); white-space:nowrap; border:0; }}
  .calc-grid {{ display:grid; grid-template-columns:360px minmax(0,1fr); gap:1.5rem; align-items:start; }}
  @media (max-width:860px) {{ .calc-grid {{ grid-template-columns:minmax(0,1fr); }} }}
  .calc-grid > *, .panel {{ min-width:0; }}
  .panel {{ background:#fff; border:1px solid var(--border); border-radius:8px; padding:1.2rem; }}
  .panel h2 {{ font-family:inherit; margin:0 0 0.8rem; font-size:0.96rem; text-transform:uppercase; letter-spacing:0.05em; color:var(--navy); border-bottom:1px solid var(--border); padding-bottom:0.45rem; }}
  .calc-fieldset {{ border:0; padding:0; margin:0 0 0.75rem; min-width:0; }}
  .calc-fieldset legend {{ font-size:0.74rem; text-transform:uppercase; letter-spacing:0.05em; color:var(--navy); font-weight:700; margin-bottom:0.45rem; padding:0; }}
  .field {{ margin-bottom:0.85rem; }}
  .field label, .group-lbl {{ display:block; font-size:0.81rem; font-weight:700; color:var(--muted); margin-bottom:0.25rem; }}
  .field select, .field input[type=number] {{ width:100%; padding:0.45rem 0.6rem; border:1px solid #64748b; border-radius:5px; font-size:0.9rem; color:var(--ink); background:#fff; }}
  .mem-grid {{ display:grid; grid-template-columns:repeat(3,1fr); gap:0.5rem; }}
  .mem-grid .field {{ margin-bottom:0.4rem; }}
  .presets {{ display:flex; flex-wrap:wrap; gap:0.35rem; margin-bottom:0.75rem; }}
  .presets button {{ padding:0.3rem 0.55rem; font-size:0.75rem; border:1px solid #64748b; background:var(--tint); color:var(--navy); border-radius:4px; cursor:pointer; font-weight:600; }}
  .presets button:hover {{ border-color:var(--blue); background:#e0f2fe; }}
  .toggle-row {{ display:flex; align-items:flex-start; gap:0.5rem; font-size:0.82rem; margin-bottom:0.45rem; cursor:pointer; }}
  .toggle-row input[type=checkbox] {{ margin-top:0.2rem; flex-shrink:0; }}
  .stat-hint {{ color:var(--muted); font-size:0.75rem; font-style:italic; }}
  .out-kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:0.8rem; margin-bottom:1.2rem; }}
  .okpi {{ background:var(--tint); border:1px solid var(--border); border-top:3px solid var(--blue); border-radius:6px; padding:0.75rem 0.9rem; }}
  .okpi.teal {{ border-top-color:var(--teal); }} .okpi.coral {{ border-top-color:var(--coral); }} .okpi.amber {{ border-top-color:var(--amber); }}
  .okpi-lbl {{ font-size:0.69rem; text-transform:uppercase; font-weight:700; color:var(--muted); }}
  .okpi-val {{ font-size:1.32rem; font-weight:800; color:var(--navy); margin-top:0.15rem; }}
  .okpi-sub {{ font-size:0.75rem; color:var(--muted); }}
  .bar-stack {{ display:flex; height:26px; width:100%; border-radius:6px; overflow:hidden; margin:0.6rem 0 1rem; border:1px solid var(--border); }}
  .bar-seg {{ height:100%; transition:width 0.2s ease; }}
  .badge {{ display:inline-block; padding:0.2rem 0.55rem; border-radius:999px; font-size:0.75rem; font-weight:700; }}
  .badge.ok {{ background:#dcfce7; color:#166534; }} .badge.warn {{ background:#fef3c7; color:#92400e; }} .badge.bad {{ background:#fee2e2; color:#991b1b; }}
  .two-col {{ display:grid; grid-template-columns:1fr 1fr; gap:1rem; }}
  @media (max-width:700px) {{ .two-col {{ grid-template-columns:1fr; }} }}
  @media print {{ .calc-grid {{ grid-template-columns:1fr; }} }}
</style></head>
<body>
<a class="skip-link" href="#main-content">Skip to main content</a>
<header><div class="wrap">
  <div class="kicker">Interactive Client-Side Tool &middot; Zero Server Calls</div>
  <h1>Philippine Dignified Living Cost &amp; Living Wage Calculator</h1>
  <p class="subtitle">Estimate 2025-2026 10-pillar household budgets and RA 11199 / RA 11223 / HDMF 460 / TRAIN gross living wages across 18 regions, urban and rural strata, household compositions, disability tracks, and policy options.</p>
  <nav class="meta" aria-label="Primary"><a href="index.html">&larr; Main Report</a><a href="summary.html">Plain-English Summary</a><a href="calculator.html" aria-current="page">Calculator</a><a href="roadmap.html">Literature &amp; Data</a><a href="manual-datasets.html">Manual Datasets</a><a href="methodology.html">Methodology</a><a href="data-policy.html">Data Policy</a><a href="bugs.html">Audit Log</a><span>Updated {escaped_date}</span><a href="https://github.com/KingSSIBAL/ph-dignified-living" target="_blank" rel="noopener noreferrer">GitHub Repo</a></nav>
</div></header>
<main id="main-content" tabindex="-1"><div class="wrap">
  <div class="calc-grid">
    <div class="panel">
      <h2 id="inputs-heading">Household &amp; Policy Inputs</h2>
      <fieldset class="calc-fieldset">
        <legend>Location &amp; Price Year</legend>
        <div class="field"><label for="regn">Region (18 PSGC 2025 Regions)</label><select id="regn"></select></div>
        <div class="two-col">
          <div class="field"><label for="urb">Area</label><select id="urb"><option value="1">Urban</option><option value="2">Rural</option></select></div>
          <div class="field"><label for="year">Price Year</label><select id="year"><option value="2025">2025 (Base)</option><option value="2026">2026 (DLS-CPI Proj.)</option></select></div>
        </div>
      </fieldset>
      <fieldset class="calc-fieldset">
        <legend>Household Composition</legend>
        <div class="field"><div class="group-lbl" id="presets_lbl">Quick Archetype Presets</div>
          <div class="presets" role="group" aria-labelledby="presets_lbl">
            <button type="button" data-p="single">Single 1A</button>
            <button type="button" data-p="solo1">Solo + 1C</button>
            <button type="button" data-p="couple">Couple 2A</button>
            <button type="button" data-p="fam4">Family 2A+2C</button>
            <button type="button" data-p="fam5">Family 2A+3C</button>
            <button type="button" data-p="senior">Seniors 2x65+</button>
          </div>
        </div>
        <div class="mem-grid">
          <div class="field"><label for="m_am">Adult M</label><input id="m_am" type="number" min="0" max="8" value="1"></div>
          <div class="field"><label for="m_af">Adult F</label><input id="m_af" type="number" min="0" max="8" value="1"></div>
          <div class="field"><label for="m_sr">Senior 65+</label><input id="m_sr" type="number" min="0" max="6" value="0"></div>
          <div class="field"><label for="m_c0">Child &lt;6</label><input id="m_c0" type="number" min="0" max="6" value="1"></div>
          <div class="field"><label for="m_c6">Child 6-14</label><input id="m_c6" type="number" min="0" max="6" value="1"></div>
          <div class="field"><label for="m_tn">Teen 15-17</label><input id="m_tn" type="number" min="0" max="6" value="0"></div>
        </div>
      </fieldset>
      <fieldset class="calc-fieldset">
        <legend>Housing, Diet &amp; Earners</legend>
        <div class="two-col">
          <div class="field"><label for="tenure">Housing Tenure</label><select id="tenure"><option value="owner">Owner/RENTVAL</option><option value="renter">Cash Renter</option></select></div>
          <div class="field"><label for="tier">Security Tier</label><select id="tier"><option value="dlf">Dignified Floor (+5%)</option><option value="srl">Shock-Resilient</option></select></div>
        </div>
        <div class="two-col">
          <div class="field"><label for="diet">Diet Standard</label><select id="diet"><option value="fort">Palatable RA 8976</option><option value="unfort">Palatable Unfortified</option><option value="raw">Raw MILP Corner</option></select></div>
          <div class="field"><label for="earners">Earners (FTE)</label><select id="earners"><option value="emp">Regional Emp. FTE</option><option value="1">1.0 (Single)</option><option value="2">2.0 (Dual)</option></select></div>
        </div>
        <div class="field"><label for="hh_inc">Optional: Your Monthly HH Income (PHP)</label><input id="hh_inc" type="number" min="0" step="500" placeholder="e.g. 25000"></div>
      </fieldset>
      <h2 id="policy-heading" style="margin-top:1rem;">Special Needs, Climate &amp; Policy What-If</h2>
      <fieldset class="calc-fieldset" style="margin-bottom:0;">
        <legend class="sr-only">Special Needs, Climate &amp; Policy What-If</legend>
        <div class="field"><label for="pwd_mode">PWD Extra-Cost Track (Dual-Track)</label><select id="pwd_mode"><option value="none">None</option><option value="obs">Observed Composite SoL</option><option value="dml">DML Asset/Housing SoL</option><option value="gsr_mod">Track 2 GSR Moderate Adult (+25%)</option><option value="gsr_sev">Track 2 GSR Severe Adult (+45%)</option><option value="gsr_child">Track 2 GSR Child w/ Disability (+55%)</option></select></div>
        <label class="toggle-row"><input type="checkbox" id="chk_cool"><span>Mastrucci et al. (2021) Tropical Cooling Add-on</span></label>
        <label class="toggle-row"><input type="checkbox" id="chk_stat26"><span>Apply Sept 28, 2026 LTFRB Fare &amp; CY 2026 MWSS Water Hikes <span id="stat26_hint" class="stat-hint"></span></span></label>
        <label class="toggle-row"><input type="checkbox" id="chk_childcare"><span>Working-Parent Childcare Add-on (if child &lt;6)</span></label>
        <label class="toggle-row"><input type="checkbox" id="pol_cc"><span>Policy: Public Childcare / ECCD (kids &lt;6 care relief)</span></label>
        <label class="toggle-row"><input type="checkbox" id="pol_tr"><span>Policy: Commuter Transit Pass (-30% fare)</span></label>
        <label class="toggle-row"><input type="checkbox" id="pol_ph"><span>Policy: PhilHealth 10%-OOP Cap Proxy (-50% routine OOP; simplified proxy for Lever 2)</span></label>
        <label class="toggle-row"><input type="checkbox" id="pol_ut"><span>Policy: Lifeline Elec + PHP 300 LPG Voucher</span></label>
      </fieldset>
    </div>

    <div aria-live="polite">
      <div id="zero_hh_warn" class="callout" role="alert" style="display:none;margin-top:0;border-left-color:var(--coral);background:#fef2f2;"></div>

      <div class="out-kpis">
        <div class="okpi"><div class="okpi-lbl">Net Dignified Monthly</div><div class="okpi-val" id="o_net_mo">-</div><div class="okpi-sub" id="o_net_yr">-</div></div>
        <div class="okpi teal"><div class="okpi-lbl">Gross Living Wage / Earner</div><div class="okpi-val" id="o_gross_mo">-</div><div class="okpi-sub" id="o_gross_day">-</div></div>
        <div class="okpi amber"><div class="okpi-lbl">vs 2025 NWPC Minimum</div><div class="okpi-val" id="o_nwpc_ratio">-</div><div class="okpi-sub" id="o_nwpc_sub">-</div></div>
        <div class="okpi coral"><div class="okpi-lbl">Employer Cost / Earner</div><div class="okpi-val" id="o_er_cost">-</div><div class="okpi-sub" id="o_fte_sub">-</div></div>
      </div>

      <div id="income_status" class="callout" style="display:none;margin-top:0;"></div>

      <div class="panel" style="margin-bottom:1.2rem;">
        <h2 id="pillars-heading">10-Pillar Monthly Budget Breakdown</h2>
        <div class="bar-stack" id="bar_stack"></div>
        <div class="table-wrap" style="margin:0;">
          <table id="tbl_pillars"><caption>Monthly and annual 10-pillar household budget breakdown (PHP)</caption><thead><tr><th scope="col">Pillar</th><th scope="col">Monthly (PHP)</th><th scope="col">Annual (PHP)</th><th scope="col">Share</th></tr></thead><tbody></tbody></table>
        </div>
      </div>

      <div class="panel">
        <h2 id="tax-heading">2025 Statutory Tax &amp; Contribution Wedge (Per Earner, Monthly)</h2>
        <div class="table-wrap" style="margin:0;">
          <table id="tbl_tax"><caption>Monthly statutory employee and employer contributions per earner (PHP)</caption><thead><tr><th scope="col">Component</th><th scope="col">Employee (EE)</th><th scope="col">Employer (ER)</th><th scope="col">Statutory Basis</th></tr></thead><tbody></tbody></table>
        </div>
        <p style="font-size:0.78rem;color:var(--muted);margin:0.7rem 0 0;">Daily rates shown at 26.08 workdays/month (NWPC 313-day 6-day week factor). Official PSA poverty line benchmark is shown when you enter a monthly household income above. No user input leaves your browser.</p>
      </div>
    </div>
  </div>
</div></main>
<footer><div class="wrap">
  Philippine Dignified Living Cost Project (2026) &middot; Updated {escaped_date} &middot; Data baked from frozen PSADA-compliant pipeline CSVs.<br>
  <strong>About / Cite &amp; Verify:</strong> Full code, pipeline scripts, and derived CSVs are published at <a href="https://github.com/KingSSIBAL/ph-dignified-living" target="_blank" rel="noopener noreferrer">https://github.com/KingSSIBAL/ph-dignified-living</a>. License: Code: MIT; Report, figures &amp; derived CSVs: CC-BY-4.0.
</div></footer>
<script>
const D = {data_json};
const COLORS = ["#0284c7","#0f172a","#0d9488","#dc2626","#d97706","#7c3aed","#2563eb","#db2777","#64748b","#94a3b8"];

function sss2025(g) {{
  const g0 = (Number.isFinite(g) && g > 0) ? g : 0;
  const msc = Math.min(35000, Math.max(5000, Math.floor((g0 + 250) / 500) * 500));
  return {{ msc, ee: Math.round(0.05 * msc * 100) / 100, er: Math.round(0.10 * msc * 100) / 100, ec: msc < 15000 ? 10 : 30 }};
}}
function ph2025(g) {{
  const g0 = (Number.isFinite(g) && g > 0) ? g : 0;
  const base = Math.min(100000, Math.max(10000, g0));
  return {{ ee: Math.round(0.025 * base * 100) / 100, er: Math.round(0.025 * base * 100) / 100 }};
}}
function pi2025(g) {{
  const g0 = (Number.isFinite(g) && g > 0) ? g : 0;
  const mfs = Math.min(10000, g0);
  const rate = g0 <= 1500 ? 0.01 : 0.02;
  return {{ ee: Math.round(rate * mfs * 100) / 100, er: Math.round(0.02 * mfs * 100) / 100 }};
}}
function trainTaxAnnual(x) {{
  x = (Number.isFinite(x) && x > 0) ? x : 0;
  if (x <= 250000) return 0;
  if (x <= 400000) return 0.15 * (x - 250000);
  if (x <= 800000) return 22500 + 0.20 * (x - 400000);
  if (x <= 2000000) return 102500 + 0.25 * (x - 800000);
  if (x <= 8000000) return 402500 + 0.30 * (x - 2000000);
  return 2202500 + 0.35 * (x - 8000000);
}}
function grossToNet(g) {{
  const g0 = (Number.isFinite(g) && g > 0) ? g : 0;
  const s = sss2025(g0), ph = ph2025(g0), pi = pi2025(g0);
  const eeC = s.ee + ph.ee + pi.ee;
  const erC = s.er + s.ec + ph.er + pi.er;
  const taxMo = trainTaxAnnual(Math.max(0, 12 * (g0 - eeC))) / 12;
  const net = Math.round((g0 - eeC - taxMo) * 100) / 100;
  return {{ gross: Math.round(g0 * 100) / 100, sss_ee: s.ee, sss_er: s.er, sss_ec: s.ec, ph_ee: ph.ee, ph_er: ph.er, pi_ee: pi.ee, pi_er: pi.er, tax_mo: Math.round(taxMo * 100) / 100, ee_c: Math.round(eeC * 100) / 100, er_c: Math.round(erC * 100) / 100, net, er_cost: Math.round((g0 + erC) * 100) / 100 }};
}}
function solveGross(target) {{
  if (!Number.isFinite(target) || target <= 0) return {{ gross: 0, sss_ee: 0, sss_er: 0, sss_ec: 0, ph_ee: 0, ph_er: 0, pi_ee: 0, pi_er: 0, tax_mo: 0, ee_c: 0, er_c: 0, net: 0, er_cost: 0 }};
  const t = target;
  const segs = [[0, 150000], [150001, 524999]];
  for (let b = 5250; b < 34750; b += 500) segs.push([b * 100, (b + 500) * 100 - 1]);
  let loC = -1, hiC = -1;
  for (const [sLo, sHi] of segs) {{
    if (grossToNet(sHi / 100).net >= t - 1e-9) {{ loC = sLo; hiC = sHi; break; }}
  }}
  if (loC < 0) {{
    loC = 3475000;
    hiC = Math.max(Math.round((t * 1.8 + 5000) * 100), 4000000);
    while (grossToNet(hiC / 100).net < t - 1e-9) hiC = Math.floor(hiC * 1.5);
  }}
  while (loC < hiC) {{
    const midC = Math.floor((loC + hiC) / 2);
    if (grossToNet(midC / 100).net < t - 1e-9) loC = midC + 1; else hiC = midC;
  }}
  return grossToNet(loC / 100);
}}
function php(v) {{ return "PHP " + Math.round(v).toLocaleString("en-PH"); }}
function php2(v) {{ return "PHP " + v.toLocaleString("en-PH", {{minimumFractionDigits:2, maximumFractionDigits:2}}); }}

function recalc() {{
  const rg = document.getElementById("regn").value;
  const urbEl = document.getElementById("urb");
  const ruralOpt = urbEl.querySelector('option[value="2"]');
  if (rg === "13") {{
    urbEl.value = "1";
    ruralOpt.disabled = true;
    ruralOpt.textContent = "Rural (N/A - NCR 100% Urban)";
  }} else {{
    ruralOpt.disabled = false;
    ruralOpt.textContent = "Rural";
  }}
  const urb = urbEl.value;
  const yr = document.getElementById("year").value;
  const statEl = document.getElementById("chk_stat26");
  const statHint = document.getElementById("stat26_hint");
  const isYr26 = (yr === "2026");
  statEl.disabled = !isYr26;
  statHint.textContent = isYr26 ? "" : "(requires 2026 Price Year)";
  const applyStat26 = isYr26 && statEl.checked;
  const s = D.strata[rg + "_" + urb] || D.strata[rg + "_1"];
  const infl = isYr26 ? s.infl_25_26 : 1.0;

  const posInt = id => Math.max(0, parseInt(document.getElementById(id).value, 10) || 0);
  const am = posInt("m_am");
  const af = posInt("m_af");
  const sr = posInt("m_sr");
  const c0 = posInt("m_c0");
  const c6 = posInt("m_c6");
  const tn = posInt("m_tn");
  const rawTot = am + af + sr + c0 + c6 + tn;
  const zeroWarn = document.getElementById("zero_hh_warn");
  if (rawTot === 0) {{
    zeroWarn.textContent = "Please enter at least 1 household member (adults, seniors, or children) to calculate a budget.";
    zeroWarn.style.display = "block";
    ["o_net_mo", "o_gross_mo", "o_nwpc_ratio", "o_er_cost"].forEach(id => document.getElementById(id).textContent = "-");
    ["o_net_yr", "o_gross_day", "o_nwpc_sub", "o_fte_sub"].forEach(id => document.getElementById(id).textContent = "Add at least 1 member");
    document.getElementById("bar_stack").replaceChildren();
    document.querySelector("#tbl_pillars tbody").replaceChildren();
    document.querySelector("#tbl_tax tbody").replaceChildren();
    document.getElementById("income_status").style.display = "none";
    return;
  }}
  zeroWarn.style.display = "none";
  const nTot = rawTot;
  const nKidsSch = c6 + tn;
  const nAdults = am + af + sr;

  const diet = document.getElementById("diet").value;
  const ame = am * 1.0 + af * D.f_fort_ratio + sr * 0.83 + c0 * 0.58 + c6 * 0.72 + tn * 0.96;
  const p1Base = diet === "raw" ? s.p1_food_raw : (diet === "unfort" ? s.p1_food_unfort : s.p1_food_fort);
  const p1 = p1Base * (ame / D.ame4_fort) * infl;

  const tenure = document.getElementById("tenure").value;
  const p2 = (tenure === "renter" ? s.p2_housing_renter : s.p2_housing_owner) * Math.pow(nTot / 4, 0.35) * infl;
  const utilScale = Math.pow(nTot / 4, 0.45);
  let p3 = s.p3_utilities * utilScale * infl;
  // mwss_hike_25_26 = bill_2026 / bill_2025 - 1 from signed MWSS-RO CY 2025-2026 tariffs
  // is already a nominal 2025->2026 peso delta on 2025 base water s.p3_water (avoiding
  // double-compounding infl), unlike p3_cooling_addon and pol_ut which are 2025-peso
  // amounts scaled by infl.
  if (applyStat26 && (rg === "13" || rg === "3" || rg === "4")) p3 += (s.p3_water || 0) * utilScale * (D.mwss_hike_25_26 || 0);
  if (document.getElementById("chk_cool").checked) p3 += (s.p3_cooling_addon || 0) * utilScale * infl;
  if (document.getElementById("pol_ut").checked) p3 = Math.max(0, p3 - (0.25 * (s.p3_elec || s.p3_utilities * 0.50) * utilScale + 300) * infl);
  const nNonSr = am + af + c0 + c6 + tn;
  const hMult = sr > 0
    ? 2.10 * Math.pow(sr / 2.0, 0.70) + (nNonSr > 0 ? Math.pow(nNonSr / 4.0, 0.70) : 0)
    : Math.pow(nTot / 4.0, 0.70);
  let p4 = s.p4_health * hMult * infl;
  if (document.getElementById("pol_ph").checked) p4 *= 0.50;
  const p5Base = s.p5_transport * Math.pow(Math.max(1, nAdults * 0.8 + nKidsSch * 0.25) / 2.1, 0.75);
  // Align with Stage 07: use max(infl, 1 + ltfrb_hike_25_26) so the nominal Sept 28, 2026
  // LTFRB fare hike replaces rather than double-compounds baseline 2025->2026 CPI inflation
  // (consistent with mwss_hike_25_26 avoiding double-compounding infl on 2025 base water).
  let p5 = p5Base * (applyStat26 ? Math.max(infl, 1.0 + (D.ltfrb_hike_25_26 || 0)) : infl);
  if (document.getElementById("pol_tr").checked) p5 *= 0.70;
  let p6 = (nKidsSch > 0 ? s.p6_education * (nKidsSch / 2.0) : 0) * infl;
  let ccAdd = 0;
  if (document.getElementById("chk_childcare").checked && !document.getElementById("pol_cc").checked && c0 > 0) ccAdd = (s.childcare_mo || 900) * Math.min(2, c0) * infl;
  const p7 = s.p7_digital * (nTot === 1 ? 0.75 : (nTot === 2 ? 0.88 : (nTot <= 4 ? 1.0 : 1.05))) * infl;
  const p8 = s.p8_cloth_hygiene * (nTot / 4.0) * infl;
  const p9 = s.p9_furn_social * Math.pow(nTot / 4.0, 0.65) * infl;

  const core9 = p1 + p2 + p3 + p4 + p5 + p6 + ccAdd + p7 + p8 + p9;
  const isSrl = document.getElementById("tier").value === "srl";
  const bufMult = isSrl ? (s.srl_mult - 1.0) : 0.05;
  const p10 = core9 * bufMult;
  let netMo = core9 + p10;
  let pwdAdd = 0;
  let pwdLbl = "";
  const pm = document.getElementById("pwd_mode").value;
  const pwdRates = {{ none: [0, ""], obs: [D.pwd_extra_pct, "Composite SoL"], dml: [D.pwd_dml_pct, "DML Asset/Housing"], gsr_mod: [25.0, "GSR Moderate"], gsr_sev: [45.0, "GSR Severe"], gsr_child: [55.0, "GSR Child PWD"] }};
  if (pwdRates[pm] && pwdRates[pm][0] > 0) {{
    pwdAdd = netMo * (pwdRates[pm][0] / 100.0);
    pwdLbl = pwdRates[pm][1] + " +" + pwdRates[pm][0].toFixed(1) + "%";
    netMo += pwdAdd;
  }}

  const earnSel = document.getElementById("earners").value;
  let fte = earnSel === "emp" ? s.emp_fte : parseFloat(earnSel);
  if (earnSel === "emp" && nAdults <= 1) fte = 1.0;
  if (document.getElementById("pol_cc").checked && c0 > 0 && fte < 1.85 && nAdults >= 2) fte = Math.min(2.0, fte + 0.35);

  const gRes = solveGross(netMo / Math.max(0.5, fte));
  const daily26 = gRes.gross / D.days_6wk;
  const ratio = daily26 / s.nwpc_daily;

  document.getElementById("o_net_mo").textContent = php(netMo);
  document.getElementById("o_net_yr").textContent = php(netMo * 12) + "/yr (" + nTot + " pax)";
  document.getElementById("o_gross_mo").textContent = php(gRes.gross);
  document.getElementById("o_gross_day").textContent = php(daily26) + "/day @26.08d";
  document.getElementById("o_nwpc_ratio").textContent = ratio.toFixed(2) + "x";
  document.getElementById("o_nwpc_sub").textContent = "NWPC 2025: PHP " + Math.round(s.nwpc_daily) + "/d";
  document.getElementById("o_er_cost").textContent = php(gRes.er_cost);
  document.getElementById("o_fte_sub").textContent = "Divided by " + fte.toFixed(2) + " FTE";

  const items = [
    ["P1. Food (" + diet + ")", p1],
    ["P2. Housing (" + tenure + ")", p2],
    ["P3. Clean Utilities (Elec+Water+LPG)", p3],
    ["P4. Preventive Health (Routine)", p4],
    ["P5. Public Transport & Commute", p5],
    ["P6. Education (" + nKidsSch + " school-age)", p6],
    ["P7. Digital Connectivity & Mobile", p7],
    ["P8. Clothing, Footwear & Hygiene", p8],
    ["P9. Furnishings & Social Partic.", p9],
    [isSrl ? "P10. Shock-Resilient Buffer" : "P10. Anker 5% Emergency Margin", p10],
  ];
  if (ccAdd > 0) items.push(["Childcare Add-on (Working Parent, <6y)", ccAdd]);
  if (pwdAdd > 0) items.push(["PWD Extra-Cost Adj. (" + pwdLbl + ")", pwdAdd]);

  const mkRow = (cells, bold = false) => {{
    const tr = document.createElement("tr");
    if (bold) tr.style.fontWeight = "800";
    cells.forEach(c => {{
      const td = document.createElement("td");
      if (typeof c === "string") td.textContent = c; else td.appendChild(c);
      tr.appendChild(td);
    }});
    return tr;
  }};
  const bs = document.getElementById("bar_stack");
  const tb = document.querySelector("#tbl_pillars tbody");
  bs.replaceChildren(); tb.replaceChildren();
  items.forEach((it, idx) => {{
    const pct = netMo > 0 ? (it[1] / netMo) * 100 : 0;
    const seg = document.createElement("div");
    seg.className = "bar-seg";
    seg.style.width = pct.toFixed(2) + "%";
    seg.style.background = COLORS[idx % COLORS.length];
    seg.title = it[0] + ": " + php(it[1]) + " (" + pct.toFixed(1) + "%)";
    bs.appendChild(seg);
    const lbl = document.createElement("span");
    const sw = document.createElement("span");
    sw.style.cssText = "display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:6px;";
    sw.style.background = COLORS[idx % COLORS.length];
    lbl.appendChild(sw);
    lbl.appendChild(document.createTextNode(it[0]));
    tb.appendChild(mkRow([lbl, php(it[1]), php(it[1] * 12), pct.toFixed(1) + "%"]));
  }});
  tb.appendChild(mkRow(["TOTAL Net Monthly Household Need", php(netMo), php(netMo * 12), "100.0%"], true));

  const tx = document.querySelector("#tbl_tax tbody");
  tx.replaceChildren(
    mkRow(["SSS (incl. EC for ER)", php2(gRes.sss_ee), php2(gRes.sss_er + gRes.sss_ec), "RA 11199 (Jan 2025)"]),
    mkRow(["PhilHealth (2.5% / 2.5%)", php2(gRes.ph_ee), php2(gRes.ph_er), "RA 11223 (2025)"]),
    mkRow(["Pag-IBIG (Cap PHP 200)", php2(gRes.pi_ee), php2(gRes.pi_er), "HDMF Circ. 460"]),
    mkRow(["TRAIN Withholding Tax", php2(gRes.tax_mo), "-", "RA 10963 (2023+)"]),
    mkRow(["Total Statutory Wedge", php2(gRes.ee_c + gRes.tax_mo), php2(gRes.er_c), "Gross: " + php2(gRes.gross)], true),
  );

  const incVal = parseFloat(document.getElementById("hh_inc").value);
  const incBox = document.getElementById("income_status");
  if (Number.isFinite(incVal) && incVal > 0) {{
    incBox.style.display = "block";
    const diff = incVal - netMo;
    const psaMo = s.psa_pt_pc_mo * nTot;
    const badge = document.createElement("span");
    if (diff >= 0) {{ badge.className = "badge ok"; badge.textContent = "Meets Dignified Floor (+" + php(diff) + "/mo)"; }}
    else if (incVal >= psaMo) {{ badge.className = "badge warn"; badge.textContent = "Sub-Dignity Band (" + php(diff) + "/mo gap)"; }}
    else {{ badge.className = "badge bad"; badge.textContent = "Below Official PSA Line (" + php(diff) + "/mo to DLF)"; }}
    const mkStrong = t => {{ const el = document.createElement("strong"); el.textContent = t; return el; }};
    incBox.replaceChildren(
      mkStrong("Your Income Check:"), document.createTextNode(" "), badge,
      document.createTextNode(" \\u00b7 Official PSA threshold for " + nTot + " pax in " + s.region + " is approx. "),
      mkStrong(php(psaMo) + "/mo"),
      document.createTextNode(". Regional DLF shortfall: "),
      mkStrong(s.p0_dlf.toFixed(1) + "%"),
      document.createTextNode(" (vs. PSA "),
      mkStrong(s.p0_psa.toFixed(1) + "%"),
      document.createTextNode(")."),
    );
  }} else {{
    incBox.style.display = "none";
  }}
}}

function applyPreset(p) {{
  const map = {{
    single: [1,0,0,0,0,0], solo1: [0,1,0,1,0,0], couple: [1,1,0,0,0,0],
    fam4: [1,1,0,1,1,0], fam5: [1,1,0,1,1,1], senior: [0,0,2,0,0,0],
  }}[p];
  if (!map) return;
  ["m_am","m_af","m_sr","m_c0","m_c6","m_tn"].forEach((id, i) => document.getElementById(id).value = map[i]);
  recalc();
}}

(function init() {{
  const pmSel = document.getElementById("pwd_mode");
  pmSel.querySelector('option[value="obs"]').textContent = "Observed Composite SoL (+" + D.pwd_extra_pct.toFixed(2) + "%)";
  pmSel.querySelector('option[value="dml"]').textContent = "DML Asset/Housing SoL (+" + D.pwd_dml_pct.toFixed(2) + "%)";
  const sel = document.getElementById("regn");
  D.regions.forEach(r => {{ const o = document.createElement("option"); o.value = r.regn; o.textContent = r.name; sel.appendChild(o); }});
  sel.value = "13";
  document.querySelectorAll(".presets button").forEach(b => b.addEventListener("click", () => applyPreset(b.dataset.p)));
  document.querySelectorAll("select, input[type=checkbox]").forEach(el => el.addEventListener("change", recalc));
  document.querySelectorAll("input[type=number]").forEach(el => el.addEventListener("input", recalc));
  recalc();
}})();
</script>
</body></html>"""
    return to_ascii(calc_html)


