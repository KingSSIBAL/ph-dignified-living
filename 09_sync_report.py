# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "pandas>=2.2",
#   "numpy>=1.26",
#   "requests>=2.31",
# ]
# ///
"""Stage 9: Verify Crossref DOIs, build pure-ASCII docs/index.html, interactive docs/calculator.html, and companion pages."""
from __future__ import annotations

import datetime as dt
import html as html_mod
import json
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dls_io import atomic_to_csv, atomic_write_text, parse_cli, resolve_dirs

ROOT = Path(__file__).resolve().parent

BASE_CSS = """    :root { --navy:#0f172a; --ink:#1e293b; --muted:#475569; --border:#e2e8f0; --bg:#ffffff; --tint:#f8fafc; --blue:#0284c7; --teal:#0d9488; --amber:#d97706; --coral:#dc2626; --purple:#7c3aed; }
    * { box-sizing:border-box; }
    body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Arial,sans-serif; color:var(--ink); background:var(--bg); line-height:1.65; }
    header { background:var(--navy); color:#f8fafc; padding:3rem 1.5rem 2.3rem; border-bottom:4px solid var(--blue); }
    .wrap { max-width:1040px; margin:0 auto; }
    .kicker { font-size:0.78rem; letter-spacing:0.12em; text-transform:uppercase; color:#38bdf8; font-weight:700; margin-bottom:0.55rem; }
    h1 { font-family:Georgia,"Times New Roman",serif; font-size:clamp(1.8rem,3.6vw,2.65rem); line-height:1.18; margin:0 0 0.85rem; }
    .subtitle { font-size:1.03rem; color:#cbd5e1; max-width:860px; margin:0 0 1.2rem; }
    .meta { font-size:0.88rem; color:#cbd5e1; display:flex; flex-wrap:wrap; gap:0.5rem 1.35rem; align-items:center; }
    .meta a { color:#7dd3fc; text-decoration:none; font-weight:600; } .meta a:hover { text-decoration:underline; }
    .btn-cta { display:inline-block; background:var(--teal); color:#fff !important; padding:0.45rem 0.95rem; border-radius:6px; font-weight:700; text-decoration:none !important; font-size:0.86rem; }
    .btn-cta:hover { background:#0f766e; }
    main { padding:2.2rem 1.5rem 4rem; }
    .kpi-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(215px,1fr)); gap:1rem; margin:-0.9rem 0 2.1rem; }
    .kpi { background:var(--tint); border:1px solid var(--border); border-top:3px solid var(--blue); border-radius:6px; padding:0.95rem 1.1rem; }
    .kpi.coral { border-top-color:var(--coral); } .kpi.teal { border-top-color:var(--teal); } .kpi.amber { border-top-color:var(--amber); } .kpi.purple { border-top-color:var(--purple); }
    .kpi-label { font-size:0.72rem; text-transform:uppercase; letter-spacing:0.06em; color:var(--muted); font-weight:700; }
    .kpi-val { font-size:1.42rem; font-weight:800; color:var(--navy); margin:0.18rem 0; line-height:1.2; }
    .kpi-note { font-size:0.80rem; color:var(--muted); }
    h2 { font-family:Georgia,"Times New Roman",serif; font-size:1.48rem; color:var(--navy); margin:2.4rem 0 0.7rem; padding-bottom:0.35rem; border-bottom:1px solid var(--border); }
    h3 { font-size:1.06rem; color:var(--navy); margin:1.4rem 0 0.45rem; }
    p { margin:0 0 0.95rem; }
    ul { margin:0 0 0.9rem; padding-left:1.35rem; } li { margin-bottom:0.32rem; }
    .callout { background:#f0f9ff; border-left:4px solid var(--blue); padding:1rem 1.2rem; margin:1.25rem 0; border-radius:0 6px 6px 0; font-size:0.94rem; }
    .callout.teal { background:#f0fdfa; border-left-color:var(--teal); display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:1rem; }
    figure { margin:1.6rem 0 1.9rem; padding:0.85rem; background:#fff; border:1px solid var(--border); border-radius:8px; }
    figure img { width:100%; height:auto; display:block; border-radius:4px; }
    figcaption { margin-top:0.65rem; font-size:0.83rem; color:var(--muted); line-height:1.45; }
    .table-wrap { overflow-x:auto; margin:1.1rem 0 1.7rem; }
    table { width:100%; border-collapse:collapse; font-size:0.84rem; font-variant-numeric:tabular-nums; }
    caption { text-align:left; font-size:0.81rem; color:var(--muted); margin-bottom:0.4rem; font-weight:600; }
    th, td { padding:0.48rem 0.6rem; border-bottom:1px solid var(--border); text-align:right; }
    th:first-child, td:first-child { text-align:left; }
    th { background:var(--tint); color:var(--navy); font-weight:700; white-space:nowrap; border-top:2px solid var(--navy); border-bottom:1.5px solid var(--navy); }
    code, pre { font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace; font-size:0.83rem; }
    pre { background:#0f172a; color:#e2e8f0; padding:1rem 1.2rem; border-radius:6px; overflow-x:auto; white-space:pre-wrap; }
    .refs { font-size:0.85rem; line-height:1.58; }
    .refs p { padding-left:2rem; text-indent:-2rem; margin:0 0 0.55rem; overflow-wrap:anywhere; }
    a { color:var(--blue); text-decoration:none; } a:hover { text-decoration:underline; }
    footer { border-top:1px solid var(--border); background:var(--tint); padding:1.6rem 1.5rem; font-size:0.83rem; color:var(--muted); }
    @media print { header { background:#fff; color:#000; border-bottom:2px solid #000; } figure, .kpi, .callout { break-inside:avoid; } }"""


def _ascii(s: str) -> str:
    return s.encode("ascii", "xmlcharrefreplace").decode("ascii")


def _inline_md(s: str) -> str:
    spans: list[str] = []

    def _stash(m: re.Match) -> str:
        idx = len(spans)
        spans.append(f"<code>{html_mod.escape(m.group(2), quote=False)}</code>")
        return f"\x00C{idx}\x00"

    s = re.sub(r"(`+)(?!`)(.+?)(?<!`)\1(?!`)", _stash, s)
    s = html_mod.escape(s, quote=False)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", s)
    md_links: list[str] = []

    def _stash_link(m: re.Match) -> str:
        idx = len(md_links)
        lbl, url = m.group(1), m.group(2)
        md_links.append(f'<a href="{url}" target="_blank" rel="noopener">{lbl}</a>')
        return f"\x00L{idx}\x00"

    s = re.sub(r"\[([^\]]+)\]\((https?://[^\s)]+)\)", _stash_link, s)
    s = re.sub(r"(https?://[^\s<]+)", lambda m: f'<a href="{m.group(1).rstrip(").,;:")}" target="_blank" rel="noopener">{m.group(1).rstrip(").,;:")}</a>{m.group(1)[len(m.group(1).rstrip(").,;:")):]}', s)
    for i, lk in enumerate(md_links):
        s = s.replace(f"\x00L{i}\x00", lk)
    for i, sp in enumerate(spans):
        s = s.replace(f"\x00C{i}\x00", sp)
    return s


def _render_md_page(title: str, subtitle: str, md_text: str, is_pre: bool = False) -> str:
    if is_pre:
        body = f"<pre>{html_mod.escape(md_text)}</pre>"
    else:
        parts: list[str] = []
        in_ul = False
        in_code = False
        in_tbl = False
        tbl_rows: list[list[str]] = []
        code_buf: list[str] = []

        def _flush_tbl() -> None:
            nonlocal in_tbl, tbl_rows
            if not tbl_rows:
                in_tbl = False; return
            hdr = tbl_rows[0]
            body_r = [r for r in tbl_rows[1:] if not all(re.fullmatch(r":?-+:?", c.strip()) for c in r)]
            th = "".join(f"<th>{_inline_md(c.strip())}</th>" for c in hdr)
            tb = "".join("<tr>" + "".join(f"<td>{_inline_md(c.strip())}</td>" for c in r) + "</tr>" for r in body_r)
            parts.append(f'<div class="table-wrap"><table><thead><tr>{th}</tr></thead><tbody>{tb}</tbody></table></div>')
            tbl_rows = []; in_tbl = False

        for line in md_text.splitlines():
            if line.strip().startswith("```"):
                if in_ul: parts.append("</ul>"); in_ul = False
                if in_tbl: _flush_tbl()
                if not in_code:
                    in_code = True; code_buf = []
                else:
                    parts.append(f"<pre>{html_mod.escape(chr(10).join(code_buf))}</pre>"); in_code = False
                continue
            if in_code:
                code_buf.append(line); continue
            st = line.strip()
            if st.startswith("|") and st.endswith("|") and len(st) > 2:
                if in_ul: parts.append("</ul>"); in_ul = False
                cells = [c.strip() for c in st.strip("|").split("|")]
                tbl_rows.append(cells); in_tbl = True
                continue
            if in_tbl:
                _flush_tbl()
            if not st:
                if in_ul:
                    parts.append("</ul>"); in_ul = False
                continue
            if st.startswith("### "):
                if in_ul: parts.append("</ul>"); in_ul = False
                parts.append(f"<h3>{_inline_md(st[4:])}</h3>")
            elif st.startswith("## "):
                if in_ul: parts.append("</ul>"); in_ul = False
                parts.append(f"<h2>{_inline_md(st[3:])}</h2>")
            elif st.startswith("# "):
                continue
            elif st.startswith(("- ", "* ")):
                if not in_ul: parts.append("<ul>"); in_ul = True
                parts.append(f"<li>{_inline_md(st[2:])}</li>")
            else:
                if in_ul: parts.append("</ul>"); in_ul = False
                parts.append(f"<p>{_inline_md(st)}</p>")
        if in_ul:
            parts.append("</ul>")
        if in_tbl:
            _flush_tbl()
        body = "\n".join(parts)
    return _ascii(f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="ascii"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html_mod.escape(title)} | Philippine Dignified Living Cost</title>
<style>{BASE_CSS}</style></head>
<body>
<header><div class="wrap">
  <div class="kicker">Philippine Dignified Living Cost &amp; Living Wage Audit v2.0 (2021-2026)</div>
  <h1>{html_mod.escape(title)}</h1>
  <p class="subtitle">{html_mod.escape(subtitle)}</p>
  <div class="meta"><a href="index.html">&larr; Main Report</a><a href="calculator.html" class="btn-cta">Interactive Calculator</a><a href="roadmap.html">Literature &amp; Data</a><a href="manual-datasets.html">Manual Datasets</a><a href="methodology.html">Methodology</a><a href="data-policy.html">Data Policy</a><a href="bugs.html">Audit Log</a><a href="license.html">License</a></div>
</div></header>
<main><div class="wrap">{body}</div></main>
<footer><div class="wrap">Code: MIT License. Report &amp; figures: CC-BY-4.0. Built strictly from PSADA-compliant summary CSVs.</div></footer>
</body></html>""")


def _verify_dois(out_dir: Path, skip_network: bool = False) -> pd.DataFrame:
    vpath = out_dir / "verified_dois.csv"
    dois: set[str] = set()
    for p in [ROOT / "README.md", ROOT / "METHODOLOGY.md", ROOT / "LITERATURE_AND_DATA_ROADMAP.md"]:
        if p.exists():
            txt = p.read_text(encoding="utf-8", errors="ignore")
            for m in re.findall(r"https?://doi\.org/(10\.\d{4,9}/[^\s>\"']+)", txt):
                # Strip trailing markdown/punctuation without breaking valid DOI parens like 0304-3878(92)90001-P
                d = m.rstrip(".,;:")
                while d.endswith(")") and d.count(")") > d.count("("):
                    d = d[:-1]
                dois.add(d)
    if not dois:
        return pd.DataFrame(columns=["doi", "status", "year", "title"])
    if skip_network and vpath.exists():
        return pd.read_csv(vpath)
    existing = {}
    if vpath.exists():
        for _, r in pd.read_csv(vpath).iterrows():
            existing[str(r["doi"]).strip()] = r.to_dict()
    rows = []
    for doi in sorted(dois):
        if doi in existing and int(existing[doi].get("status", 0)) == 200:
            rows.append(existing[doi]); continue
        resp = None
        last_exc = None
        for attempt in range(2):
            try:
                resp = requests.get(f"https://api.crossref.org/works/{doi}", timeout=15, headers={"User-Agent": "PH-Dignified-Living/2.0 (mailto:audit@example.org)"})
                if resp.status_code == 429 and attempt == 0:
                    time.sleep(2.0); continue
                break
            except Exception as exc:
                last_exc = exc
                if attempt == 0:
                    time.sleep(1.0)
        if resp is not None and resp.status_code == 200:
            msg = resp.json().get("message", {})
            title = (msg.get("title") or [""])[0]
            yr = ""
            for dk in ("published-print", "published-online", "issued", "created"):
                parts = msg.get(dk, {}).get("date-parts", [[]])
                if parts and parts[0]:
                    yr = str(parts[0][0]); break
            rows.append({"doi": doi, "status": 200, "year": yr, "title": str(title)[:140]})
        elif resp is not None:
            rows.append({"doi": doi, "status": resp.status_code, "year": "", "title": "FAILED"})
        else:
            rows.append({"doi": doi, "status": -1, "year": "", "title": str(last_exc)[:80]})
        time.sleep(0.25)
    df = pd.DataFrame(rows)
    atomic_to_csv(df, vpath, index=False)
    ok_n = int((df["status"] == 200).sum())
    print(f"[09] Crossref DOI audit: {ok_n}/{len(df)} verified HTTP 200")
    return df


def _extract_refs_html() -> str:
    readme = ROOT / "README.md"
    if not readme.exists():
        return ""
    txt = readme.read_text(encoding="utf-8", errors="ignore")
    if "## References" not in txt:
        return ""
    ref_part = txt.split("## References", 1)[1].strip()
    paras = [p.strip() for p in re.split(r"\n\s*\n", ref_part) if p.strip()]
    return "\n".join(f"<p>{_inline_md(p)}</p>" for p in paras)


def _build_calculator_html(out_dir: Path) -> str:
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

    m_raw = float(pal[(pal["profile"] == "AdultMale_2000kcal_Unfortified") & (pal["lambda"] == 0.0)]["daily_php"].iloc[0])
    m_pal = float(pal[(pal["profile"] == "AdultMale_2000kcal_Unfortified") & (pal["lambda"] == 250.0)]["daily_php"].iloc[0])
    f_fort = float(pal[(pal["profile"].str.contains("RA8976")) & (pal["lambda"] == 250.0)]["daily_php"].iloc[0])
    f_unfort = float(pal[(pal["profile"].str.contains("Unfortified")) & (pal["profile"].str.contains("Female")) & (pal["lambda"] == 250.0)]["daily_php"].iloc[0])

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
            "climate_pct": float(r["climate_surcharge_pct"]),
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

    payload = {
        "regions": regions_ordered,
        "strata": strata,
        "pwd_extra_pct": float(pwd.iloc[0]["extra_cost_pct"]),
        "pwd_dml_pct": round(dml_pwd_pct, 2),
        "ltfrb_hike_25_26": round(ltfrb_hike, 4),
        "mwss_hike_25_26": round(mwss_hike, 4),
        "f_fort_ratio": round(f_fort / m_pal, 4),
        "f_unfort_ratio": round(f_unfort / m_pal, 4),
        "raw_food_ratio": round(m_raw / m_pal, 4),
        "ame4_fort": round(1.0 + (f_fort / m_pal) + 0.72 + 0.58, 4),
        "days_6wk": round(313.0 / 12.0, 4),
        "days_5wk": 21.75,
    }
    data_json = json.dumps(payload, separators=(",", ":"))

    calc_html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="ascii"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Interactive Dignified Living Cost &amp; Living Wage Calculator | Philippines 2025-2026</title>
<style>
{BASE_CSS}
  .calc-grid {{ display:grid; grid-template-columns:360px 1fr; gap:1.5rem; align-items:start; }}
  @media (max-width:860px) {{ .calc-grid {{ grid-template-columns:1fr; }} }}
  .panel {{ background:#fff; border:1px solid var(--border); border-radius:8px; padding:1.2rem; }}
  .panel h3 {{ margin:0 0 0.8rem; font-size:0.96rem; text-transform:uppercase; letter-spacing:0.05em; color:var(--navy); border-bottom:1px solid var(--border); padding-bottom:0.45rem; }}
  .field {{ margin-bottom:0.85rem; }}
  .field label {{ display:block; font-size:0.81rem; font-weight:700; color:var(--muted); margin-bottom:0.25rem; }}
  .field select, .field input[type=number] {{ width:100%; padding:0.45rem 0.6rem; border:1px solid #cbd5e1; border-radius:5px; font-size:0.9rem; color:var(--ink); background:#fff; }}
  .mem-grid {{ display:grid; grid-template-columns:repeat(3,1fr); gap:0.5rem; }}
  .mem-grid .field {{ margin-bottom:0.4rem; }}
  .presets {{ display:flex; flex-wrap:wrap; gap:0.35rem; margin-bottom:0.75rem; }}
  .presets button {{ padding:0.3rem 0.55rem; font-size:0.75rem; border:1px solid #cbd5e1; background:var(--tint); color:var(--navy); border-radius:4px; cursor:pointer; font-weight:600; }}
  .presets button:hover {{ border-color:var(--blue); background:#e0f2fe; }}
  .toggle-row {{ display:flex; align-items:center; gap:0.5rem; font-size:0.82rem; margin-bottom:0.45rem; cursor:pointer; }}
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
</style></head>
<body>
<header><div class="wrap">
  <div class="kicker">Interactive Client-Side Tool &middot; Zero Server Calls</div>
  <h1>Philippine Dignified Living Cost &amp; Living Wage Calculator</h1>
  <p class="subtitle">Compute customized 10-pillar household budgets and exact 2025 RA 11199 / RA 11223 / HDMF 460 / TRAIN gross living wages across all 18 regions, urban/rural strata, household compositions, disability status, and policy what-if scenarios.</p>
  <div class="meta"><a href="index.html">&larr; Main Report</a><a href="roadmap.html">Literature &amp; Data</a><a href="manual-datasets.html">Manual Datasets</a><a href="methodology.html">Methodology</a><a href="data-policy.html">Data Policy</a><a href="bugs.html">Audit Log</a></div>
</div></header>
<main><div class="wrap">
  <div class="calc-grid">
    <div class="panel">
      <h3>Household &amp; Policy Inputs</h3>
      <div class="field"><label for="regn">Region (18 PSGC 2025 Regions)</label><select id="regn"></select></div>
      <div class="two-col">
        <div class="field"><label for="urb">Area</label><select id="urb"><option value="1">Urban</option><option value="2">Rural</option></select></div>
        <div class="field"><label for="year">Price Year</label><select id="year"><option value="2025">2025 (Base)</option><option value="2026">2026 (DLS-CPI Proj.)</option></select></div>
      </div>
      <div class="field"><label>Quick Archetype Presets</label>
        <div class="presets">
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
      <div class="two-col">
        <div class="field"><label for="tenure">Housing Tenure</label><select id="tenure"><option value="owner">Owner/RENTVAL</option><option value="renter">Cash Renter</option></select></div>
        <div class="field"><label for="tier">Security Tier</label><select id="tier"><option value="dlf">Dignified Floor (+5%)</option><option value="srl">Shock-Resilient</option></select></div>
      </div>
      <div class="two-col">
        <div class="field"><label for="diet">Diet Standard</label><select id="diet"><option value="fort">Palatable RA 8976</option><option value="unfort">Palatable Unfortified</option><option value="raw">Raw MILP Corner</option></select></div>
        <div class="field"><label for="earners">Earners (FTE)</label><select id="earners"><option value="emp">Regional Emp. FTE</option><option value="1">1.0 (Single)</option><option value="2">2.0 (Dual)</option></select></div>
      </div>
      <div class="field"><label for="hh_inc">Optional: Your Monthly HH Income (PHP)</label><input id="hh_inc" type="number" min="0" step="500" placeholder="e.g. 25000"></div>
      <h3 style="margin-top:1rem;">Special Needs, Climate &amp; Policy What-If</h3>
      <div class="field"><label for="pwd_mode">PWD Extra-Cost Track (Dual-Track)</label><select id="pwd_mode"><option value="none">None</option><option value="obs">Observed Composite SoL (+<span id="pwd_obs_opt">2.19</span>%)</option><option value="dml">DML Asset/Housing SoL (+<span id="pwd_dml_opt">7.76</span>%)</option><option value="gsr_mod">Track 2 GSR Moderate Adult (+25%)</option><option value="gsr_sev">Track 2 GSR Severe Adult (+45%)</option><option value="gsr_child">Track 2 GSR Child w/ Disability (+55%)</option></select></div>
      <label class="toggle-row"><input type="checkbox" id="chk_cool"> Mastrucci (2022) Tropical Cooling Add-on</label>
      <label class="toggle-row"><input type="checkbox" id="chk_stat26"> Apply Sept 28, 2026 LTFRB Fare &amp; CY 2026 MWSS Water Hikes</label>
      <label class="toggle-row"><input type="checkbox" id="chk_childcare"> Working-Parent Childcare Add-on (if child &lt;6)</label>
      <label class="toggle-row"><input type="checkbox" id="pol_cc"> Policy: Public Childcare / ECCD (kids &lt;6 care relief)</label>
      <label class="toggle-row"><input type="checkbox" id="pol_tr"> Policy: Commuter Transit Pass (-30% fare)</label>
      <label class="toggle-row"><input type="checkbox" id="pol_ph"> Policy: PhilHealth Zero-Balance (-50% routine OOP)</label>
      <label class="toggle-row"><input type="checkbox" id="pol_ut"> Policy: Lifeline Elec + PHP 300 LPG Voucher</label>
    </div>

    <div>
      <div class="out-kpis">
        <div class="okpi"><div class="okpi-lbl">Net Dignified Monthly</div><div class="okpi-val" id="o_net_mo">-</div><div class="okpi-sub" id="o_net_yr">-</div></div>
        <div class="okpi teal"><div class="okpi-lbl">Gross Living Wage / Earner</div><div class="okpi-val" id="o_gross_mo">-</div><div class="okpi-sub" id="o_gross_day">-</div></div>
        <div class="okpi amber"><div class="okpi-lbl">vs 2025 NWPC Minimum</div><div class="okpi-val" id="o_nwpc_ratio">-</div><div class="okpi-sub" id="o_nwpc_sub">-</div></div>
        <div class="okpi coral"><div class="okpi-lbl">Employer Cost / Earner</div><div class="okpi-val" id="o_er_cost">-</div><div class="okpi-sub" id="o_fte_sub">-</div></div>
      </div>

      <div id="income_status" class="callout" style="display:none;margin-top:0;"></div>

      <div class="panel" style="margin-bottom:1.2rem;">
        <h3>10-Pillar Monthly Budget Breakdown</h3>
        <div class="bar-stack" id="bar_stack"></div>
        <div class="table-wrap" style="margin:0;">
          <table id="tbl_pillars"><thead><tr><th>Pillar</th><th>Monthly (PHP)</th><th>Annual (PHP)</th><th>Share</th></tr></thead><tbody></tbody></table>
        </div>
      </div>

      <div class="panel">
        <h3>2025 Statutory Tax &amp; Contribution Wedge (Per Earner, Monthly)</h3>
        <div class="table-wrap" style="margin:0;">
          <table id="tbl_tax"><thead><tr><th>Component</th><th>Employee (EE)</th><th>Employer (ER)</th><th>Statutory Basis</th></tr></thead><tbody></tbody></table>
        </div>
        <p style="font-size:0.78rem;color:var(--muted);margin:0.7rem 0 0;">Daily rates shown at 26.08 workdays/month (NWPC 313-day 6-day week factor). Official PSA line &amp; DEPDev PHP 20k/mo benchmarks are included for reference. No user input leaves your browser.</p>
      </div>
    </div>
  </div>
</div></main>
<footer><div class="wrap">Philippine Dignified Living Cost Project (2026) &middot; Data baked from frozen PSADA-compliant pipeline CSVs.</div></footer>
<script>
const D = {data_json};
const COLORS = ["#0284c7","#0f172a","#0d9488","#dc2626","#d97706","#7c3aed","#2563eb","#db2777","#64748b","#94a3b8"];

function sss2025(g) {{
  const msc = Math.min(35000, Math.max(5000, Math.floor((Math.max(0,g) + 250) / 500) * 500));
  return {{ msc, ee: Math.round(0.05 * msc * 100) / 100, er: Math.round(0.10 * msc * 100) / 100, ec: msc < 15000 ? 10 : 30 }};
}}
function ph2025(g) {{
  const base = Math.min(100000, Math.max(10000, Math.max(0,g)));
  return {{ ee: Math.round(0.025 * base * 100) / 100, er: Math.round(0.025 * base * 100) / 100 }};
}}
function pi2025(g) {{
  const mfs = Math.min(10000, Math.max(0,g));
  const rate = g <= 1500 ? 0.01 : 0.02;
  return {{ ee: Math.round(rate * mfs * 100) / 100, er: Math.round(0.02 * mfs * 100) / 100 }};
}}
function trainTaxAnnual(x) {{
  x = Math.max(0, x);
  if (x <= 250000) return 0;
  if (x <= 400000) return 0.15 * (x - 250000);
  if (x <= 800000) return 22500 + 0.20 * (x - 400000);
  if (x <= 2000000) return 102500 + 0.25 * (x - 800000);
  if (x <= 8000000) return 402500 + 0.30 * (x - 2000000);
  return 2202500 + 0.35 * (x - 8000000);
}}
function grossToNet(g) {{
  const s = sss2025(g), ph = ph2025(g), pi = pi2025(g);
  const eeC = s.ee + ph.ee + pi.ee;
  const erC = s.er + s.ec + ph.er + pi.er;
  const taxMo = trainTaxAnnual(Math.max(0, 12 * (g - eeC))) / 12;
  return {{ gross: g, sss_ee: s.ee, sss_er: s.er, sss_ec: s.ec, ph_ee: ph.ee, ph_er: ph.er, pi_ee: pi.ee, pi_er: pi.er, tax_mo: taxMo, ee_c: eeC, er_c: erC, net: g - eeC - taxMo, er_cost: g + erC }};
}}
function solveGross(target) {{
  let lo = 0, hi = Math.max(target * 1.8 + 5000, 20000);
  while (grossToNet(hi).net < target) hi *= 1.5;
  for (let i = 0; i < 80; i++) {{
    const mid = 0.5 * (lo + hi);
    if (grossToNet(mid).net < target) lo = mid; else hi = mid;
    if (hi - lo < 1e-4) break;
  }}
  return grossToNet(Math.round(hi * 100) / 100);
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
  const s = D.strata[rg + "_" + urb] || D.strata[rg + "_1"];
  const infl = yr === "2026" ? s.infl_25_26 : 1.0;

  const am = +document.getElementById("m_am").value || 0;
  const af = +document.getElementById("m_af").value || 0;
  const sr = +document.getElementById("m_sr").value || 0;
  const c0 = +document.getElementById("m_c0").value || 0;
  const c6 = +document.getElementById("m_c6").value || 0;
  const tn = +document.getElementById("m_tn").value || 0;
  const nTot = Math.max(1, am + af + sr + c0 + c6 + tn);
  const nKidsSch = c6 + tn;
  const nAdults = am + af + sr;

  const diet = document.getElementById("diet").value;
  const fRatio = diet === "unfort" ? D.f_unfort_ratio : D.f_fort_ratio;
  const rawScale = diet === "raw" ? D.raw_food_ratio : 1.0;
  const ame = am * 1.0 + af * fRatio + sr * 0.83 + c0 * 0.58 + c6 * 0.72 + tn * 0.96;
  const p1 = s.p1_food_fort * (ame / D.ame4_fort) * rawScale * infl;

  const tenure = document.getElementById("tenure").value;
  const p2 = (tenure === "renter" ? s.p2_housing_renter : s.p2_housing_owner) * Math.pow(nTot / 4, 0.35) * infl;
  let p3 = s.p3_utilities * Math.pow(nTot / 4, 0.45) * infl;
  if (document.getElementById("chk_stat26").checked && (rg === "13" || rg === "3" || rg === "4")) p3 += (s.p3_water || 0) * Math.pow(nTot / 4, 0.45) * (D.mwss_hike_25_26 || 0);
  if (document.getElementById("chk_cool").checked) p3 += (s.p3_cooling_addon || 0) * Math.pow(nTot / 4, 0.45) * infl;
  if (document.getElementById("pol_ut").checked) p3 = Math.max(0, p3 - (0.25 * s.p3_utilities * 0.50 * infl + 300));
  let p4 = s.p4_health * (sr > 0 && (am + af) === 0 ? 2.10 : Math.pow(nTot / 4, 0.70)) * infl;
  if (document.getElementById("pol_ph").checked) p4 *= 0.50;
  let p5 = s.p5_transport * Math.pow(Math.max(1, nAdults * 0.8 + nKidsSch * 0.25) / 2.1, 0.75) * infl;
  if (document.getElementById("chk_stat26").checked) p5 *= (1.0 + (D.ltfrb_hike_25_26 || 0));
  if (document.getElementById("pol_tr").checked) p5 *= 0.70;
  let p6 = (nKidsSch > 0 ? s.p6_education * (nKidsSch / 2.0) : 0) * infl;
  let ccAdd = 0;
  if (document.getElementById("chk_childcare").checked && c0 > 0) ccAdd = (s.childcare_mo || 900) * Math.min(2, c0) * infl;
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
  document.getElementById("o_gross_day").textContent = php(daily26) + "/day @26d";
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

  const bs = document.getElementById("bar_stack");
  const tb = document.querySelector("#tbl_pillars tbody");
  bs.innerHTML = ""; tb.innerHTML = "";
  items.forEach((it, idx) => {{
    const pct = (it[1] / netMo) * 100;
    const seg = document.createElement("div");
    seg.className = "bar-seg";
    seg.style.width = pct.toFixed(2) + "%";
    seg.style.background = COLORS[idx % COLORS.length];
    seg.title = it[0] + ": " + php(it[1]) + " (" + pct.toFixed(1) + "%)";
    bs.appendChild(seg);
    const tr = document.createElement("tr");
    tr.innerHTML = `<td><span style="display:inline-block;width:9px;height:9px;border-radius:2px;background:${{COLORS[idx%COLORS.length]}};margin-right:6px;"></span>${{it[0]}}</td><td>${{php(it[1])}}</td><td>${{php(it[1]*12)}}</td><td>${{pct.toFixed(1)}}%</td>`;
    tb.appendChild(tr);
  }});
  const totTr = document.createElement("tr");
  totTr.style.fontWeight = "800";
  totTr.innerHTML = `<td>TOTAL Net Monthly Household Need</td><td>${{php(netMo)}}</td><td>${{php(netMo*12)}}</td><td>100.0%</td>`;
  tb.appendChild(totTr);

  const tx = document.querySelector("#tbl_tax tbody");
  tx.innerHTML = `
    <tr><td>SSS (incl. EC for ER)</td><td>${{php2(gRes.sss_ee)}}</td><td>${{php2(gRes.sss_er + gRes.sss_ec)}}</td><td>RA 11199 (Jan 2025)</td></tr>
    <tr><td>PhilHealth (2.5% / 2.5%)</td><td>${{php2(gRes.ph_ee)}}</td><td>${{php2(gRes.ph_er)}}</td><td>RA 11223 (2025)</td></tr>
    <tr><td>Pag-IBIG (Cap PHP 200)</td><td>${{php2(gRes.pi_ee)}}</td><td>${{php2(gRes.pi_er)}}</td><td>HDMF Circ. 460</td></tr>
    <tr><td>TRAIN Withholding Tax</td><td>${{php2(gRes.tax_mo)}}</td><td>-</td><td>RA 10963 (2023+)</td></tr>
    <tr style="font-weight:800;"><td>Total Statutory Wedge</td><td>${{php2(gRes.ee_c + gRes.tax_mo)}}</td><td>${{php2(gRes.er_c)}}</td><td>Gross: ${{php2(gRes.gross)}}</td></tr>
  `;

  const incVal = parseFloat(document.getElementById("hh_inc").value);
  const incBox = document.getElementById("income_status");
  if (!isNaN(incVal) && incVal > 0) {{
    incBox.style.display = "block";
    const diff = incVal - netMo;
    const psaMo = s.psa_pt_pc_mo * nTot;
    const badge = diff >= 0 ? `<span class="badge ok">Meets Dignified Floor (+${{php(diff)}}/mo)</span>` : (incVal >= psaMo ? `<span class="badge warn">Sub-Dignity Band (${{php(diff)}}/mo gap)</span>` : `<span class="badge bad">Below Official PSA Line (${{php(diff)}}/mo to DLF)</span>`);
    incBox.innerHTML = `<strong>Your Income Check:</strong> ${{badge}} &middot; Official PSA threshold for ${{nTot}} pax in ${{s.region}} is approx. <strong>${{php(psaMo)}}/mo</strong>. Regional DLF shortfall: <strong>${{s.p0_dlf.toFixed(1)}}%</strong> (vs. PSA <strong>${{s.p0_psa.toFixed(1)}}%</strong>).`;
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
  document.querySelectorAll("select, input").forEach(el => el.addEventListener("input", recalc));
  document.querySelectorAll("select, input").forEach(el => el.addEventListener("change", recalc));
  recalc();
}})();
</script>
</body></html>"""
    return _ascii(calc_html)


def _build_index_html(out_dir: Path, date_str: str, site_url: str = "") -> str:
    ns = pd.read_csv(out_dir / "d3_national_pillar_summary.csv")
    lad = pd.read_csv(out_dir / "d4_living_standards_ladder.csv")
    lw = pd.read_csv(out_dir / "d6_regional_living_wage.csv")
    wa = pd.read_csv(out_dir / "d6_wage_audit_by_sector_occ.csv")
    pwd = pd.read_csv(out_dir / "d6_disability_extra_cost.csv")
    sae_s = pd.read_csv(out_dir / "d7_sae_summary.csv").iloc[0]
    pol = pd.read_csv(out_dir / "d7_policy_counterfactuals.csv")
    dls_n = pd.read_csv(out_dir / "d2_apis_dls_national.csv")
    ak = pd.read_csv(out_dir / "d3_anker_vs_bottomup_crosscheck.csv")
    che = pd.read_csv(out_dir / "d5_catastrophic_health_che.csv")
    h5 = pd.read_csv(out_dir / "d5_housing_burden_and_4ph.csv")
    mv = pd.read_csv(out_dir / "d4_multiverse_sensitivity.csv")
    scj = pd.read_csv(out_dir / "d4_spec_curve_joint_inference.csv").iloc[0]
    sae_d = pd.read_csv(out_dir / "d7_sae_diagnostics.csv").iloc[0]
    mvpf_df = pd.read_csv(out_dir / "d7_policy_mvpf_ranking.csv")
    mvpf_map = {str(r["lever_name"]).split(".")[0]: r for _, r in mvpf_df.iterrows()}
    fus_nat = pd.read_csv(out_dir / "d4b_fused_apis_fies_dignity_bounds.csv").query("regn == 0").iloc[0]
    syn_nat = pd.read_csv(out_dir / "d4b_synthetic_panel_mobility.csv").iloc[0]
    lpw_all = pd.read_csv(out_dir / "d6b_intrahousehold_resource_shares.csv").iloc[:3]
    dml_all = pd.read_csv(out_dir / "d6b_pwd_dml_dr_cate.csv").iloc[0]
    m26 = pd.read_csv(out_dir / "d7_2026_col_crisis_microsim.csv").iloc[0]
    wd_top = pd.read_csv(out_dir / "d7_wdro_optimal_policy_frontier.csv")
    wd_150 = wd_top[(wd_top["budget_php_b"] == 150.0) & (wd_top["mode"] == "WDRO_Robust")].iloc[0]

    dlf4 = float(ns.loc[ns["pillar_key"] == "dlf_4_owner_mo", "national_4pax_mo"].iloc[0])
    srl4 = float(ns.loc[ns["pillar_key"] == "srl_4_owner_mo", "national_4pax_mo"].iloc[0])
    inc25 = lad[(lad["year"] == 2025) & (lad["metric"] == "PCINC")].iloc[0]
    exp25 = lad[(lad["year"] == 2025) & (lad["metric"] == "PCEXP")].iloc[0]
    nat_lw = float(np.average(lw["gross_lw_emp_fte_mo"], weights=lw["pop_w_m"]))
    nat_nw = float(np.average(lw["nwpc_2025_mo_26d_php"], weights=lw["pop_w_m"]))
    nat_fte = float(np.average(lw["empirical_fte_workers"], weights=lw["pop_w_m"]))
    all_w = wa[wa["group_key"] == "All Wage Earners"].iloc[0]
    core_ok = float(dls_n.loc[dls_n["indicator"] == "dls_core_ok", "achieved_pop_pct"].iloc[0])
    all10 = float(dls_n.loc[dls_n["indicator"] == "dls_all_10_ok", "achieved_pop_pct"].iloc[0])
    nat_ank = float(np.average(ak["anker_dlf_4_mo"], weights=ak["pop_w_m"]))
    ank_div = (dlf4 / nat_ank - 1.0) * 100.0
    che25 = che[che["year"] == 2025].iloc[0]
    hph = h5[h5["regn"] == 0].iloc[0]
    pwd0 = pwd.iloc[0]
    pkg = pol[pol["category"] == "Package"].iloc[0]

    # Regional summary table (top/sorted by gross LW)
    lw_rows = []
    sf = pd.read_csv(out_dir / "d4_regional_dignity_shortfall.csv").set_index("regn")
    for _, r in lw.sort_values("gross_lw_emp_fte_mo", ascending=False).iterrows():
        rg = int(r["regn"])
        sfr = sf.loc[rg]
        lw_rows.append(
            f"<tr><td>{html_mod.escape(str(r['region_short']))}</td>"
            f"<td>PHP {r['net_dlf_4_mo_php']:,.0f}</td>"
            f"<td>{r['empirical_fte_workers']:.2f}</td>"
            f"<td>PHP {r['gross_lw_emp_fte_mo']:,.0f}</td>"
            f"<td>PHP {r['daily_lw_emp_fte_26d']:,.0f}</td>"
            f"<td>PHP {r['nwpc_2025_daily_php']:,.0f}</td>"
            f"<td>{r['lw_emp_fte_to_nwpc_ratio']:.2f}x</td>"
            f"<td>{sfr['p0_psa_inc_pct']:.1f}%</td>"
            f"<td>{sfr['p0_dlf_inc_pct']:.1f}%</td></tr>"
        )

    pol_rows = []
    for _, r in pol.iterrows():
        lk = str(r["lever_name"]).split(".")[0]
        mr = mvpf_map.get(lk)
        if lk == "8b":
            mr = mvpf_map.get("8b")
        mv_txt = "-"
        if mr is not None:
            sv = str(mr["sw_mvpf_gamma1"])
            mv_txt = "inf" if sv == "inf" else f"{float(sv):.2f}"
        pol_rows.append(
            f"<tr><td>{html_mod.escape(str(r['lever_name']))}</td>"
            f"<td>PHP {r['fiscal_cost_php_b']:,.1f}B</td>"
            f"<td>{r['p0_dlf_after_pct']:.2f}%</td>"
            f"<td>{r['delta_p0_pp']:+.2f} pp</td>"
            f"<td>{r['persons_lifted_k']:,.0f}k</td>"
            f"<td>PHP {r['deficit_reduction_php_b']:,.1f}B</td>"
            f"<td>{mv_txt}</td></tr>"
        )

    og_img = f'{site_url.rstrip("/")}/figures/fig1_living_standards_ladder.png' if site_url else "figures/fig1_living_standards_ladder.png"
    figs = [
        ("fig1_living_standards_ladder.png", "Figure 1. 5-Rung Living Standards Ladder (2021-2025) &amp; 2025 Regional Dignity Shortfall vs. Official PSA Poverty."),
        ("fig2_dignified_basket_10pillars.png", "Figure 2. 10-Pillar Dignified Monthly Budget (Urban vs. Rural 4-pax) &amp; Strict Anker NFNH Cross-Check across 18 Regions."),
        ("fig3_apis_dls_capability_curves.png", "Figure 3. APIS 2022 Rao-Min 10-Indicator DLS Scorecard &amp; Monotone PAVA Deprivation-Free Capability Curves."),
        ("fig4_living_wage_vs_nwpc.png", "Figure 4. 2025 Regional Gross Living Wages vs. Official NWPC Minimum Wages &amp; Statutory Tax/Social Contribution Wedge."),
        ("fig5_actual_earnings_and_sectors.png", "Figure 5. Share of Actual Paid Wage Earners Below NWPC Minimum &amp; Empirical-FTE Living Wage by Occupation and Region."),
        ("fig6_housing_burden_and_4ph.png", "Figure 6. DHSUD-DEPDev JMC 2025-001 4PH Decile Affordability &amp; Regional Imputed-Rent Illusion."),
        ("fig7_catastrophic_health_and_climate.png", "Figure 7. Catastrophic Health Expenditure (CHE), Revised 2025 SDG 3.8.2 &amp; 30-Yr IBTrACS + APIS Climate Exposure."),
        ("fig8_household_archetypes_and_pwd.png", "Figure 8. 7 Benchmark Household Archetypes &amp; Dual-Track Washington Group PWD Extra-Cost Estimates."),
        ("fig9_sae_112_provinces.png", "Figure 9. Spatial SAR Fay-Herriot Arcsin-REML Small-Area Estimation across 112 Atomic Provinces &amp; HUCs (2025)."),
        ("fig10_dls_inflation_2021_2026.png", "Figure 10. 71-Month Dignified-Basket CPI vs. Headline &amp; Bottom-30% CPI (2021-2026) and Real Minimum-Wage Coverage."),
        ("fig11_policy_counterfactual_frontier.png", "Figure 11. Policy Counterfactual Frontier: Individual Levers, Wage Hikes &amp; Integrated Dignity Package."),
        ("fig12_multiverse_sensitivity.png", "Figure 12. 128-Fork Methodological Sensitivity Specification Curve (2025 Dignified Living Cost)."),
        ("fig13_sae_choropleth_map.png", "Figure 13. Sub-Dignity Geography of the Philippines (2025): 112 Atomic Provinces &amp; HUCs with NCR Inset (Spatial SAR EBLUP)."),
        ("fig14_fusion_synthetic_panel_intrahousehold.png", "Figure 14. Frontier Extensions: Brunckhorst (2026) HiGHS LP Fusion, Dang-Lanjouw Synthetic Panel Mobility &amp; LPW/Calvi Intrahousehold Shares."),
        ("fig15_mvpf_wdro_policy_frontier.png", "Figure 15. Frontier Welfare Economics: Hendren-Sprung-Keyser MVPF Ranking &amp; Mohajerin Esfahani-Kuhn WDRO Optimal Policy Portfolio."),
        ("fig16_spec_curve_128forks_and_pwd_cate.png", "Figure 16. Orthogonal ANOVA of 128-Fork Spec Curve &amp; Heterogeneous 5-Fold PSU-Grouped DML/DR-Learner PWD Extra Costs."),
    ]
    figs_html = "\n".join(
        f'<figure><img src="figures/{fn}" alt="{cap}" loading="lazy"><figcaption>{cap}</figcaption></figure>'
        for fn, cap in figs
    )

    refs_html = _extract_refs_html()
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="ascii"><meta name="viewport" content="width=device-width,initial-scale=1">
<meta property="og:title" content="Philippine Dignified Living Cost &amp; Living Wage Audit (2021-2026)">
<meta property="og:image" content="{og_img}">
<title>Philippine Dignified Living Cost &amp; Living Wage Audit (2021-2026)</title>
<style>{BASE_CSS}</style></head>
<body>
<header><div class="wrap">
  <div class="kicker">v2.0 Classical-to-Frontier Empirical Audit &middot; FIES 2021-2025 &middot; FIES-LFS 2023-2025 &middot; APIS 2019-2022 &middot; 13 Live Open Feeds</div>
  <h1>The Cost of a Dignified Life in the Philippines (2021-2026)</h1>
  <p class="subtitle">A hybrid normative-empirical Decent Living Standards (Rao &amp; Min, 2018), Anker Living Income, and 2020-2026 frontier econometrics benchmark across 18 regions, 112 provinces/HUCs, 7 household archetypes, Dual-Track PWD + DML/DR-Learner, LPW intrahousehold equity, Spatial SAR SAE, MVPF, and WDRO optimal policy portfolios.</p>
  <div class="meta">
    <span>Updated {html_mod.escape(date_str)}</span>
    <a href="calculator.html" class="btn-cta">Open Interactive Calculator</a>
    <a href="roadmap.html">Literature &amp; Data</a>
    <a href="manual-datasets.html">Manual Datasets</a>
    <a href="methodology.html">Methodology</a>
    <a href="data-policy.html">Data Policy</a>
    <a href="bugs.html">Audit Log</a>
    <a href="license.html">License</a>
  </div>
</div></header>

<main><div class="wrap">
  <div class="kpi-grid">
    <div class="kpi"><div class="kpi-label">4-Pax Dignified Floor (2025)</div><div class="kpi-val">PHP {dlf4:,.0f}/mo</div><div class="kpi-note">Anker NFNH check: PHP {nat_ank:,.0f} ({ank_div:+.1f}%); SRL: PHP {srl4:,.0f}/mo</div></div>
    <div class="kpi coral"><div class="kpi-label">Below Dignified Floor (PCINC)</div><div class="kpi-val">{inc25['p0_dlf_eoscale_pct']:.2f}%</div><div class="kpi-note">vs. PSA tab16 exact {inc25['cum_p0_psa_pct']:.2f}% | PCEXP: {exp25['p0_dlf_eoscale_pct']:.2f}%</div></div>
    <div class="kpi teal"><div class="kpi-label">Gross Living Wage (Emp. FTE)</div><div class="kpi-val">PHP {nat_lw:,.0f}/mo</div><div class="kpi-note">{nat_fte:.2f} FTE | {nat_lw/nat_nw:.2f}x NWPC min. | {all_w['pct_below_lw_emp_fte']:.1f}% earners below</div></div>
    <div class="kpi amber"><div class="kpi-label">PWD Extra Cost (Dual-Track)</div><div class="kpi-val">+{pwd0['extra_cost_pct']:.2f}% / +{dml_all['extra_cost_pct']:.2f}%</div><div class="kpi-note">Composite SoL / DML Asset SoL | GSR +25/+45/+55%</div></div>
    <div class="kpi purple"><div class="kpi-label">Dignity Package (Levers 2-7)</div><div class="kpi-val">{pkg['delta_p0_pp']:+.2f} pp</div><div class="kpi-note">{pkg['persons_lifted_k']:,.0f}k lifted above DLF (PHP {pkg['fiscal_cost_php_b']:,.1f}B/yr)</div></div>
  </div>

  <div class="callout teal">
    <div><strong>Try the Interactive Household Budget &amp; Living Wage Calculator:</strong> Customize region, urban/rural, household members, tenure, diet standard, PWD status, and policy subsidies to compute exact 2025/2026 budgets and RA 11199 / 11223 / HDMF / TRAIN take-home pay.</div>
    <a href="calculator.html" class="btn-cta">Launch Calculator &rarr;</a>
  </div>

  <h2>1. Executive Summary &amp; Headline Findings</h2>
  <p>Official Philippine poverty statistics anchor on a minimum survival bundle: in 2025, exactly <strong>9.73%</strong> of the population falls below PSA <code>tab16</code> poverty thresholds (exact replication using <code>MEM_RFACT</code> across <strong>499,213 FIES households</strong>, 2021-2025). Yet a dignified life requires far more than bare calorie survival. Combining Rao &amp; Min (2018) Decent Living Standards, palatable PDRI-2018 diets fortified under RA 8976, live 2025 DOE regional LPG prices, FIES Vol. 1-2 housing/utility/commute data, APIS 2019-2022 material deprivation indicators, and 2025 statutory tax/contribution schedules reveals a stark <strong>sub-dignity majority</strong>:</p>
  <ul>
    <li><strong>5-Rung Living Standards Ladder (2025, PCINC, theta = 0.73):</strong> {inc25['cum_p0_psa_pct']:.2f}% official poor, <strong>{inc25['p0_dlf_eoscale_pct'] - inc25['cum_p0_psa_pct']:.2f} pp</strong> above PSA PT yet below the Dignified Living Floor, and <strong>{100.0 - inc25['p0_srl_pct']:.2f}%</strong> achieving shock-resilient security (aggregate dignity deficit: <strong>PHP {inc25['national_dignity_deficit_php_b']:,.1f}B/yr</strong>).</li>
    <li><strong>Non-Monetary Material Deprivation (APIS 2022, N = 43,517):</strong> Only <strong>{core_ok:.2f}%</strong> meet all 4 core physical pillars (durable shelter, safe water, private sanitation, electricity) and just <strong>{all10:.2f}%</strong> achieve all 10 DLS indicators simultaneously.</li>
    <li><strong>Omitted Vulnerability Gaps Closed:</strong> Excluding imputed rent raises official poverty by <strong>+{hph['imputed_rent_illusion_psa_pp']:.2f} pp</strong> and sub-dignity share by <strong>+{hph['imputed_rent_illusion_dlf_pp']:.2f} pp</strong>. Stone/Ballesteros Residual Income Shelter Poverty hits <strong>{hph['renter_rim_shelter_poor_pct']:.1f}%</strong> of renters (all HHs <strong>{hph['all_rim_shelter_poor_pct']:.1f}%</strong>). Out-of-pocket health shocks push <strong>{che25['dropped_below_dlf_pp']:.2f} pp</strong> below the Dignified Floor (revised 2025 SDG 3.8.2: <strong>{che25['sdg382_2025_pop_pct']:.2f}%</strong>; CHE &gt;10%: <strong>{che25['che10_pop_pct']:.2f}%</strong>).</li>
    <li><strong>Spatial SAR Small-Area Estimation (112 Atomic Provinces/HUCs):</strong> Using zero-error external covariates (<code>PO_2024</code>, Meta RWI, BIR zonal values), Spatial SAR Fay-Herriot Arcsin-REML (<code>rho={sae_d['spatial_rho']:.3f}</code>, LRT <code>p={sae_d['spatial_lrt_p']:.5f}</code>, <code>LORO R2={sae_d['loro_r2_external']:.3f}</code>) shrinks SEs in <strong>{int(sae_s['n_se_reduced'])}/{int(sae_s['n_domains'])}</strong> domains (median CV {sae_s['median_cv_direct_pct']:.2f}% &rarr; {sae_s['median_cv_eblup_pct']:.2f}%).</li>
    <li><strong>128-Fork Specification Curve (Simonsohn 2020):</strong> Across all 2<sup>7</sup> = 128 combinations (incl. Mastrucci cooling), 2025 sub-dignity spans <strong>{mv['p0_pct'].min():.2f}% to {mv['p0_pct'].max():.2f}%</strong> (median <strong>{scj['obs_median_p0_pct']:.2f}%</strong>, <code>{int(scj['n_distinct'])}/128</code> distinct, joint <code>p={scj['joint_p_median']:.4f}</code>).</li>
    <li><strong>Cross-Survey Fusion, Dynamics &amp; Intrahousehold Equity:</strong> Brunckhorst (2026) HiGHS LP fusion bounds joint sub-DLF &amp; 2+ DLS deprivations at <strong>[{fus_nat['joint_lb_pct']:.1f}%, {fus_nat['joint_ub_pct']:.1f}%]</strong>. Dang-Lanjouw (2023) synthetic panels (<code>2023-&gt;2025</code>) find <strong>{syn_nat['chronic_sub_dlf_pct']:.1f}%</strong> chronic, <strong>{syn_nat['upward_escape_pct']:.1f}%</strong> escape, <strong>{syn_nat['downward_slippage_pct']:.1f}%</strong> slippage. LPW/Calvi assignable clothing (100% Vol. 2 join) estimates shares M <strong>{lpw_all.iloc[0]['lpw_resource_share']:.3f}</strong> / W <strong>{lpw_all.iloc[1]['lpw_resource_share']:.3f}</strong> / C <strong>{lpw_all.iloc[2]['lpw_resource_share']:.3f}</strong>.</li>
  </ul>

  <h2>2. Empirical Results &amp; Visual Evidence (16 Figures)</h2>
  {figs_html}

  <h2>3. Regional Living Wage &amp; Dignity Shortfall Table (2025)</h2>
  <div class="table-wrap"><table>
    <caption>Table 1. 2025 Regional Dignified Living Floor (4-pax, Owner/RENTVAL), Gross Living Wage (Empirical FTE), NWPC Minimum Wage, and Population Shortfalls.</caption>
    <thead><tr><th>Region</th><th>Net DLF (4-pax)</th><th>Emp. FTE</th><th>Gross LW/mo</th><th>Gross LW/d (26d)</th><th>NWPC/d</th><th>LW / NWPC</th><th>PSA PT P0</th><th>DLF P0</th></tr></thead>
    <tbody>{"".join(lw_rows)}</tbody>
  </table></div>

  <h2>4. Policy Counterfactual Frontier &amp; MVPF Ranking (FIES-LFS 2025)</h2>
  <div class="table-wrap"><table>
    <caption>Table 2. Simulated 2025 National Impact of Individual Policy Levers, Minimum Wage Hikes, Integrated Dignity Package, and Social-Welfare MVPF (gamma = 1, MEM_RFACT-weighted).</caption>
    <thead><tr><th>Policy Lever</th><th>Est. Fiscal Cost/yr</th><th>P0_DLF After</th><th>Change</th><th>Persons Lifted</th><th>Deficit Cut/yr</th><th>SW-MVPF (&gamma;=1)</th></tr></thead>
    <tbody>{"".join(pol_rows)}</tbody>
  </table></div>

  <h2>5. v2.0 Frontier Econometrics Scorecard</h2>
  <div class="table-wrap"><table>
    <caption>Table 3. Key diagnostics from v2.0 frontier modules (Stages 04b, 06b, 07).</caption>
    <thead><tr><th>Frontier Module</th><th>Primary Metric</th><th>Key Diagnostic / Robustness</th></tr></thead>
    <tbody>
      <tr><td>Spatial SAR Fay-Herriot SAE (112 dom.)</td><td>rho = {sae_d['spatial_rho']:.3f} (p = {sae_d['spatial_lrt_p']:.5f})</td><td>LORO R2 = {sae_d['loro_r2_external']:.3f}; cal. slope = {sae_d['calibration_slope_dir_on_eblup']:.3f}; {int(sae_s['n_se_reduced'])}/112 SEs cut</td></tr>
      <tr><td>Brunckhorst (2026) HiGHS LP Fusion</td><td>Joint [{fus_nat['joint_lb_pct']:.2f}%, {fus_nat['joint_ub_pct']:.2f}%]</td><td>CI point = {fus_nat['joint_ci_point_pct']:.2f}%; Union [{fus_nat['union_lb_pct']:.2f}%, {fus_nat['union_ub_pct']:.2f}%]</td></tr>
      <tr><td>Dang-Lanjouw (2023) Synthetic Panel</td><td>Chronic {syn_nat['chronic_sub_dlf_pct']:.2f}%</td><td>Escape {syn_nat['upward_escape_pct']:.2f}%; Slippage {syn_nat['downward_slippage_pct']:.2f}% (rho={syn_nat['rho_used']:.3f})</td></tr>
      <tr><td>LPW (2022 JPE) / Calvi (2020) Shares</td><td>M {lpw_all.iloc[0]['lpw_resource_share']:.3f} / W {lpw_all.iloc[1]['lpw_resource_share']:.3f} / C {lpw_all.iloc[2]['lpw_resource_share']:.3f}</td><td>100.00% Vol. 2 join (163,268 HHs); incl. TOTAL_3124 infants</td></tr>
      <tr><td>DML / DR-Learner PWD Extra Cost</td><td>+{dml_all['extra_cost_pct']:.2f}% (SE {dml_all['se_extra_cost_pct']:.2f})</td><td>5-fold PSU-grouped Asset/Housing SoL; Track 2 GSR +25/+45/+55%</td></tr>
      <tr><td>2026 CoL Crisis &amp; WDRO Portfolio</td><td>+{m26['uniform_dls_infl_25_26_pct']:.2f}% infl / +{m26['delta_p0_hh_specific_pp']:.2f} pp P0</td><td>WDRO PHP 150B OOS deficit = PHP {wd_150['deficit_2026_oos_php_b']:.2f}B/yr</td></tr>
      <tr><td>Post-Sept 2026 Statutory Shock</td><td>P0_DLF = {m26.get('p0_dlf_2026_statutory_shock_pct', m26['p0_dlf_2026_hh_specific_pct']):.2f}% ({m26.get('delta_p0_statutory_vs_base_pp', m26['delta_p0_hh_specific_pp']):+.2f} pp)</td><td>LTFRB +{m26.get('ltfrb_2026_fare_hike_pct', 0.0):.1f}% + MWSS +{m26.get('mwss_2026_water_hike_pct', 0.0):.1f}% (+{m26.get('extra_persons_statutory_shock_k', 0.0):.0f}k vs CPI)</td></tr>
    </tbody>
  </table></div>

  <h2>6. Key Limitations &amp; Manual Datasets</h2>
  <p>FIES 2025 Vol. 2 is not yet released, so granular sub-items draw on 2023 Vol. 2 CPI-updated to 2025. APIS 2022 precedes RA 12000 (NIR). Signed MWSS-RO CY 2023-2026 water tariffs, 18 LTFRB official fare guides (2025 &amp; Sept 28, 2026), and BSP RREPI (2016-2024) are integrated locally alongside 13 live Tier-1 open feeds (incl. WB/JMP WASH &amp; nutrition); only 5 optional items remain in <a href="manual-datasets.html">Manual Datasets Needed</a>. All raw microdata remain excluded under PSA PSADA compliance.</p>

  <h2>7. References (APA 7, Crossref-Verified)</h2>
  <div class="refs">{refs_html}</div>
</div></main>
<footer><div class="wrap">Code: MIT License. Report &amp; figures: CC-BY-4.0. Companion pages: <a href="calculator.html">Calculator</a> &middot; <a href="roadmap.html">Literature &amp; Data</a> &middot; <a href="manual-datasets.html">Manual Datasets</a> &middot; <a href="methodology.html">Methodology</a> &middot; <a href="data-policy.html">Data Policy</a> &middot; <a href="bugs.html">Audit Log</a> &middot; <a href="license.html">License</a>.</div></footer>
</body></html>"""
    return _ascii(page)


def main() -> None:
    args = parse_cli(
        "Stage 9: Verify Crossref DOIs and build docs/*.html including interactive calculator.",
        extra_flags=[
            (["--docs-dir"], {"default": None, "help": "Output docs dir (default: docs)"}),
            (["--site-url"], {"default": "", "help": "Optional GitHub Pages URL for og:image"}),
            (["--date"], {"default": dt.date.today().isoformat(), "help": "Report date label"}),
            (["--skip-doi-network"], {"action": "store_true", "help": "Reuse cached verified_dois.csv without HTTP calls"}),
        ],
    )
    _, out_dir = resolve_dirs(args.depdev_dir, args.out_dir)
    docs_dir = Path(args.docs_dir).resolve() if args.docs_dir else (ROOT / "docs")
    docs_dir.mkdir(parents=True, exist_ok=True)

    _verify_dois(out_dir, skip_network=args.skip_doi_network)
    atomic_write_text("", docs_dir / ".nojekyll")
    atomic_write_text(_build_index_html(out_dir, args.date, args.site_url), docs_dir / "index.html", encoding="ascii")
    atomic_write_text(_build_calculator_html(out_dir), docs_dir / "calculator.html", encoding="ascii")

    for md_name, html_name, title, subtitle, is_pre in [
        ("LITERATURE_AND_DATA_ROADMAP.md", "roadmap.html", "Literature & Open Data Roadmap", "Classical to 2020-2026 frontier literature matrix (Crossref-verified DOIs) and 3-tier Philippine open data inventory.", False),
        ("MANUAL_DATASETS_NEEDED.md", "manual-datasets.html", "Manual Datasets Needed", "Clickable links to HTTP 403 WAF Philippine portals and registration/PSADA-gated datasets that cannot be fetched automatically.", False),
        ("METHODOLOGY.md", "methodology.html", "Methodology & Equations", "Hybrid normative-empirical DLS + Anker living income equations, v2.0 frontier econometrics, statutory tax inversion, PWD SoL equivalence, Spatial SAR SAE, MVPF, and WDRO.", False),
        ("DATA_POLICY.md", "data-policy.html", "Data Provenance & Policy", "PSA PSADA compliance ledger, non-bypass policy, Tier-1 live feed provenance, and gitignored cache/manual folders.", False),
        ("bugs.md", "bugs.html", "Verification & Audit Log", "Multi-pass v1.0 & v2.0 code, schema, statistical anchor, tax parity, and Crossref DOI audit log.", False),
        ("LICENSE", "license.html", "License", "MIT License for code and CC-BY-4.0 for report content and figures.", True),
    ]:
        mp = ROOT / md_name
        if mp.exists():
            md_txt = mp.read_text(encoding="utf-8", errors="ignore")
            if md_name == "DATA_POLICY.md":
                led_p = out_dir / "e1_external_fetch_status.csv"
                if led_p.exists():
                    led = pd.read_csv(led_p)
                    lines = ["\n\n## Live External & Local Data Fetch Ledger (`e1_external_fetch_status.csv`)\n",
                             "| Dataset ID | Status | Rows | Derived File | Notes |",
                             "| :--- | :--- | ---: | :--- | :--- |"]
                    for _, lr in led.iterrows():
                        lf = str(lr["local_file"]) if pd.notna(lr["local_file"]) else "-"
                        nt = str(lr["note"]).replace("|", "/") if pd.notna(lr["note"]) else ""
                        lines.append(f"| `{lr['dataset_id']}` | **{lr['status']}** | {int(lr['rows'])} | `{lf}` | {nt} |")
                    md_txt += "\n".join(lines)
            atomic_write_text(_render_md_page(title, subtitle, md_txt, is_pre=is_pre), docs_dir / html_name, encoding="ascii")

    # Strict pure-ASCII check across all generated HTML pages
    for hp in sorted(docs_dir.glob("*.html")):
        txt = hp.read_text(encoding="ascii")
        assert all(ord(c) < 128 for c in txt), f"Non-ASCII byte detected in {hp.name}"
    print(f"[09] Synced all pure-ASCII pages into {docs_dir}")


if __name__ == "__main__":
    main()
