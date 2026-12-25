# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "pandas>=2.2",
#   "numpy>=1.26",
#   "requests>=2.31",
#   "scipy>=1.13",
# ]
# ///
"""Stage 9: Verify Crossref DOIs, build pure-ASCII docs/index.html, interactive docs/calculator.html, and companion pages."""
from __future__ import annotations

import datetime as dt
import html as html_mod
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stage09_calculator import FAVICON_LINK, build_calculator_html, to_ascii as _ascii
from stage09_summary import build_summary_html
from dls_io import atomic_to_csv, atomic_write_text, parse_cli, resolve_dirs

ROOT = Path(__file__).resolve().parent
DEFAULT_SITE_URL = "https://kingssibal.github.io/ph-dignified-living"
DEFAULT_REPO_URL = "https://github.com/KingSSIBAL/ph-dignified-living"

BASE_CSS = """    :root { --navy:#0f172a; --ink:#1e293b; --muted:#475569; --border:#e2e8f0; --bg:#ffffff; --tint:#f8fafc; --blue:#0369a1; --teal:#0d9488; --amber:#d97706; --coral:#dc2626; --purple:#7c3aed; }
    * { box-sizing:border-box; }
    body { margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Arial,sans-serif; color:var(--ink); background:var(--bg); line-height:1.65; }
    header { background:var(--navy); color:#f8fafc; padding:3rem 1.5rem 2.3rem; border-bottom:4px solid var(--blue); }
    .wrap { max-width:1040px; margin:0 auto; }
    .kicker { font-size:0.78rem; letter-spacing:0.12em; text-transform:uppercase; color:#38bdf8; font-weight:700; margin-bottom:0.55rem; }
    h1 { font-family:Georgia,"Times New Roman",serif; font-size:clamp(1.8rem,3.6vw,2.65rem); line-height:1.18; margin:0 0 0.85rem; }
    .subtitle { font-size:1.03rem; color:#cbd5e1; max-width:860px; margin:0 0 1.2rem; }
    .meta { font-size:0.88rem; color:#cbd5e1; display:flex; flex-wrap:wrap; gap:0.5rem 1.35rem; align-items:center; }
    .meta a { color:#7dd3fc; text-decoration:none; font-weight:600; } .meta a:hover { text-decoration:underline; }
    .meta a[aria-current="page"] { color:#fff; text-decoration:underline; text-underline-offset:4px; }
    .btn-cta { display:inline-block; background:#0f766e; color:#fff !important; padding:0.45rem 0.95rem; border-radius:6px; font-weight:700; text-decoration:none !important; font-size:0.86rem; }
    .btn-cta:hover { background:#115e59; }
    main { padding:2.2rem 1.5rem 4rem; }
    main:focus { outline:none; }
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
    code { overflow-wrap:anywhere; word-break:break-word; }
    pre { background:#0f172a; color:#e2e8f0; padding:1rem 1.2rem; border-radius:6px; overflow-x:auto; white-space:pre-wrap; }
    pre code { overflow-wrap:normal; word-break:normal; }
    .refs { font-size:0.85rem; line-height:1.58; }
    .refs p { padding-left:2rem; text-indent:-2rem; margin:0 0 0.55rem; overflow-wrap:anywhere; }
    a { color:var(--blue); text-decoration:none; overflow-wrap:anywhere; } a:hover { text-decoration:underline; }
    .s-note { margin:0.65rem 0 0; font-size:0.78rem; color:var(--muted); line-height:1.45; }
    .cite-note { margin:0.55rem 0 0; padding-top:0.55rem; border-top:1px solid var(--border); font-size:0.8rem; color:var(--muted); }
    .skip-link { position:absolute; left:-9999px; top:0; background:var(--navy); color:#fff; padding:0.6rem 1rem; z-index:1000; border-radius:0 0 6px 0; font-weight:700; text-decoration:none; }
    .skip-link:focus { left:0; color:#fff; text-decoration:none; outline:3px solid #0284c7; outline-offset:2px; }
    footer { border-top:1px solid var(--border); background:var(--tint); padding:1.6rem 1.5rem; font-size:0.83rem; color:var(--muted); }
    @media print {
      .skip-link { display:none; }
      header { background:#fff; color:#000; border-bottom:2px solid #000; }
      header .kicker { color:#0369a1; }
      header .subtitle, header .meta { color:#334155; }
      header .meta a { color:#0369a1; }
      header .meta a[aria-current="page"] { color:#000; }
      header .btn-cta { background:transparent; color:#0f766e !important; border:1px solid #0f766e; }
      h1, h2, h3 { break-after:avoid; page-break-after:avoid; }
      figure, .kpi, .callout { break-inside:avoid; page-break-inside:avoid; }
      .table-wrap { overflow:visible; }
      table { font-size:0.68rem; }
      thead { display:table-header-group; }
      tr { break-inside:avoid; page-break-inside:avoid; }
      th, td { padding:0.24rem 0.3rem; }
      th { white-space:normal; }
    }"""


_MD_TO_HTML = {
    "README.md": "index.html",
    "LITERATURE_AND_DATA_ROADMAP.md": "roadmap.html",
    "MANUAL_DATASETS_NEEDED.md": "manual-datasets.html",
    "METHODOLOGY.md": "methodology.html",
    "DATA_POLICY.md": "data-policy.html",
    "bugs.md": "bugs.html",
    "LICENSE": "license.html",
}


def _social_meta_tags(title: str, desc: str, url: str, og_type: str, og_img: str) -> str:
    t = html_mod.escape(title, quote=True)
    d = html_mod.escape(desc, quote=True)
    u = html_mod.escape(url, quote=True)
    i = html_mod.escape(og_img, quote=True)
    ot = html_mod.escape(og_type, quote=True)
    return "\n".join([
        f'<meta name="description" content="{d}">',
        f'<link rel="canonical" href="{u}">',
        f'<meta property="og:type" content="{ot}">',
        f'<meta property="og:title" content="{t}">',
        f'<meta property="og:description" content="{d}">',
        f'<meta property="og:url" content="{u}">',
        f'<meta property="og:image" content="{i}">',
        '<meta name="twitter:card" content="summary_large_image">',
        f'<meta name="twitter:title" content="{t}">',
        f'<meta name="twitter:description" content="{d}">',
        f'<meta name="twitter:image" content="{i}">',
    ])


def _plain_heading_text(raw: str) -> str:
    txt = re.sub(r"(`+)(?!`)(.+?)(?<!`)\1(?!`)", r"\2", raw)
    txt = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", txt)
    txt = re.sub(r"\*\*([^*]+)\*\*", r"\1", txt)
    txt = re.sub(r"\*([^*]+)\*", r"\1", txt)
    return txt.strip()


def _parse_heading(raw: str, seen_ids: dict[str, int]) -> tuple[str, str, str]:
    m = re.match(r"^(.*?)\s*\{#([A-Za-z0-9][A-Za-z0-9_-]*)\}\s*$", raw)
    if m:
        heading_md = m.group(1).strip()
        base_id = m.group(2)
    else:
        heading_md = raw.strip()
        base_id = re.sub(r"[^a-z0-9]+", "-", _plain_heading_text(heading_md).lower()).strip("-") or "section"
    plain = _plain_heading_text(heading_md)
    cnt = seen_ids.get(base_id, 0)
    seen_ids[base_id] = cnt + 1
    hid = base_id if cnt == 0 else f"{base_id}-{cnt + 1}"
    return heading_md, hid, plain


def _inline_md(s: str) -> str:
    s = s.replace("\x00", "")
    spans: list[str] = []

    def _stash(m: re.Match) -> str:
        idx = len(spans)
        spans.append(f"<code>{html_mod.escape(m.group(2), quote=True)}</code>")
        return f"\x00C{idx}\x00"

    s = re.sub(r"(`+)(?!`)(.+?)(?<!`)\1(?!`)", _stash, s)
    s = html_mod.escape(s, quote=True)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", s)
    md_links: list[str] = []

    def _stash_ext_link(m: re.Match) -> str:
        idx = len(md_links)
        lbl, url = m.group(1), m.group(2)
        md_links.append(f'<a href="{url}" target="_blank" rel="noopener noreferrer">{lbl}</a>')
        return f"\x00L{idx}\x00"

    def _stash_rel_link(m: re.Match) -> str:
        lbl, target, frag = m.group(1), m.group(2), m.group(3) or ""
        mapped = _MD_TO_HTML.get(target)
        if not mapped:
            return m.group(0)
        idx = len(md_links)
        md_links.append(f'<a href="{mapped}{frag}">{lbl}</a>')
        return f"\x00L{idx}\x00"

    def _bare_url(m: re.Match) -> str:
        raw = m.group(1)
        clean = raw
        while clean:
            if clean[-1] in ".,:":
                clean = clean[:-1]
            elif clean[-1] == ")" and clean.count(")") > clean.count("("):
                clean = clean[:-1]
            elif clean[-1] == ";" and not re.search(r"&(?:amp|lt|gt|quot|#x27);$", clean):
                clean = clean[:-1]
            else:
                break
        tail = raw[len(clean):]
        return f'<a href="{clean}" target="_blank" rel="noopener noreferrer">{clean}</a>{tail}'

    s = re.sub(r'\[([^\]]+)\]\((https?://(?:(?:(?!&quot;|&#x27;|&lt;|&gt;)[^\s()"\x27<>])|\((?:(?!&quot;|&#x27;|&lt;|&gt;)[^\s()"\x27<>])*\))+)\)', _stash_ext_link, s)
    s = re.sub(r'\[([^\]]+)\]\(([A-Za-z0-9_.-]+(?:\.md)?)(#[A-Za-z0-9_-]+)?\)', _stash_rel_link, s)
    s = re.sub(r'(https?://(?:(?!&quot;|&#x27;|&lt;|&gt;)[^\s<"\x27])+)', _bare_url, s)
    for i, lk in enumerate(md_links):
        s = s.replace(f"\x00L{i}\x00", lk)
    for i, sp in enumerate(spans):
        s = s.replace(f"\x00C{i}\x00", sp)
    return s


def _render_md_page(
    title: str,
    subtitle: str,
    md_text: str,
    is_pre: bool = False,
    slug: str = "",
    date_str: str = "",
    site_url: str = DEFAULT_SITE_URL,
) -> str:
    safe_date = html_mod.escape(date_str.strip() or dt.date.today().isoformat(), quote=True)
    base_url = (site_url.strip() if site_url and site_url.strip().startswith(("http://", "https://")) else DEFAULT_SITE_URL).rstrip("/")
    page_url = f"{base_url}/{slug}" if slug else f"{base_url}/"
    og_img_name = "fig3_apis_dls_capability_curves.png" if slug == "methodology.html" else "fig1_living_standards_ladder.png"
    og_img = f"{base_url}/figures/{og_img_name}"
    meta_tags = _social_meta_tags(f"{title} | Philippine Dignified Living Cost", subtitle, page_url, "article", og_img)
    if is_pre:
        body = f"<pre>{html_mod.escape(md_text)}</pre>"
    else:
        parts: list[str] = []
        in_ul = False
        in_code = False
        in_tbl = False
        tbl_rows: list[list[str]] = []
        code_buf: list[str] = []
        seen_ids: dict[str, int] = {}
        last_heading_plain = title

        def _flush_tbl() -> None:
            nonlocal in_tbl, tbl_rows
            if not tbl_rows:
                in_tbl = False; return
            hdr = tbl_rows[0]
            body_r = [r for r in tbl_rows[1:] if not all(re.fullmatch(r":?-+:?", c.strip()) for c in r)]
            th = "".join(f'<th scope="col">{_inline_md(c.strip())}</th>' for c in hdr)
            tb = "".join("<tr>" + "".join(f"<td>{_inline_md(c.strip())}</td>" for c in r) + "</tr>" for r in body_r)
            cap = f"<caption>{html_mod.escape(last_heading_plain, quote=True)}</caption>" if last_heading_plain else ""
            parts.append(f'<div class="table-wrap"><table>{cap}<thead><tr>{th}</tr></thead><tbody>{tb}</tbody></table></div>')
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
                h_md, hid, h_plain = _parse_heading(st[4:], seen_ids)
                last_heading_plain = h_plain
                parts.append(f'<h3 id="{html_mod.escape(hid, quote=True)}">{_inline_md(h_md)}</h3>')
            elif st.startswith("## "):
                if in_ul: parts.append("</ul>"); in_ul = False
                h_md, hid, h_plain = _parse_heading(st[3:], seen_ids)
                last_heading_plain = h_plain
                parts.append(f'<h2 id="{html_mod.escape(hid, quote=True)}">{_inline_md(h_md)}</h2>')
            elif st.startswith("# "):
                continue
            elif st.startswith(("- ", "* ")):
                if not in_ul: parts.append("<ul>"); in_ul = True
                parts.append(f"<li>{_inline_md(st[2:])}</li>")
            else:
                if in_ul: parts.append("</ul>"); in_ul = False
                parts.append(f"<p>{_inline_md(st)}</p>")
        if in_code:
            parts.append(f"<pre>{html_mod.escape(chr(10).join(code_buf))}</pre>")
        if in_ul:
            parts.append("</ul>")
        if in_tbl:
            _flush_tbl()
        body = "\n".join(parts)
    nav_items = [
        ("index.html", "&larr; Main Report", ""),
        ("summary.html", "Plain-English Summary", ""),
        ("calculator.html", "Interactive Calculator", ' class="btn-cta"'),
        ("roadmap.html", "Literature &amp; Data", ""),
        ("manual-datasets.html", "Manual Datasets", ""),
        ("methodology.html", "Methodology", ""),
        ("data-policy.html", "Data Policy", ""),
        ("bugs.html", "Audit Log", ""),
        ("license.html", "License", ""),
    ]
    nav_links = "".join(
        f'<a href="{href}"{cls}' + (' aria-current="page"' if slug == href else '') + f'>{lbl}</a>'
        for href, lbl, cls in nav_items
    )
    return _ascii(f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
{meta_tags}
{FAVICON_LINK}
<title>{html_mod.escape(title)} | Philippine Dignified Living Cost</title>
<style>{BASE_CSS}</style></head>
<body>
<a class="skip-link" href="#main-content">Skip to main content</a>
<header><div class="wrap">
  <div class="kicker">Philippine Dignified Living Cost &amp; Living Wage Audit v2.0 (2021-2026)</div>
  <h1>{html_mod.escape(title)}</h1>
  <p class="subtitle">{html_mod.escape(subtitle)}</p>
  <nav class="meta" aria-label="Primary"><span>Updated {safe_date}</span>{nav_links}<a href="{DEFAULT_REPO_URL}" target="_blank" rel="noopener noreferrer">GitHub Repo</a></nav>
</div></header>
<main id="main-content" tabindex="-1"><div class="wrap">{body}</div></main>
<footer><div class="wrap">
  <p>Updated {safe_date} &middot; Companion pages: <a href="index.html">Main Report</a> &middot; <a href="summary.html">Plain-English Summary</a> &middot; <a href="calculator.html">Calculator</a> &middot; <a href="roadmap.html">Literature &amp; Data</a> &middot; <a href="manual-datasets.html">Manual Datasets</a> &middot; <a href="methodology.html">Methodology</a> &middot; <a href="data-policy.html">Data Policy</a> &middot; <a href="bugs.html">Audit Log</a> &middot; <a href="license.html">License</a>.</p>
  <p class="cite-note"><strong>About / Cite &amp; Verify:</strong> Philippine Dignified Living Cost &amp; Living Wage Audit v2.0 (2021-2026) &mdash; <a href="{DEFAULT_REPO_URL}" target="_blank" rel="noopener noreferrer">{DEFAULT_REPO_URL}</a>. Built from PSA PSADA-compliant summary CSVs and weighted agency aggregates. Code: MIT; Report, figures &amp; derived CSV summary tables: CC-BY-4.0.</p>
</div></footer>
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
    import requests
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
    ref_part = re.split(r"\n##\s+", txt.split("## References", 1)[1], maxsplit=1)[0].strip()
    paras = [p.strip() for p in re.split(r"\n\s*\n", ref_part) if p.strip()]
    return "\n".join(f"<p>{_inline_md(p)}</p>" for p in paras)


def _ndhs_html(out_dir: Path) -> tuple[str, str]:
    """Return (Table 3 diagnostic rows, Table 4 HTML) for NDHS 2022 vs APIS 2022; empty strings if inputs are missing."""
    xc_p = out_dir / "d2_ndhs_apis_crosscheck.csv"
    ha_p = out_dir / "d5_ndhs_health_access.csv"
    if not xc_p.exists():
        return "", ""
    xc = pd.read_csv(xc_p)

    def f(x: float) -> str:
        return "n/a" if pd.isna(x) else f"{float(x):.1f}"

    nat = xc[xc["regn"] == 0].set_index("pillar")
    rows = ""
    if {"Safe/basic water", "Sanitation + hygiene"} <= set(nat.index):
        w, s = nat.loc["Safe/basic water"], nat.loc["Sanitation + hygiene"]
        med = xc.drop_duplicates("pillar")["region_rank_spearman"].median()
        rows += (
            "<tr><td>NDHS 2022 vs APIS 2022 cross-check</td>"
            f"<td>Water gap {w['gap_pp']:+.2f} pp; sanitation+hygiene gap {s['gap_pp']:+.2f} pp</td>"
            f"<td>Median regional Spearman = {med:.2f} across {xc['pillar'].nunique()} pillars (APIS minus NDHS)</td></tr>\n"
        )
    tbl4 = ""
    if ha_p.exists():
        ha = pd.read_csv(ha_p)
        n = ha[ha["regn"] == 0].iloc[0]
        reg = ha[ha["regn"] != 0]
        rho = reg["ndhs_distance_barrier_pct"].corr(reg["sdg382_2025_pop_pct"], method="spearman")
        rows += (
            "<tr><td>NDHS 2022 health access</td>"
            f"<td>PhilHealth {f(n['ndhs_philhealth_pct'])}% persons; ANC4+ {f(n['ndhs_anc4plus_pct'])}%; facility delivery {f(n['ndhs_facility_delivery_pct'])}%</td>"
            f"<td>Distance barrier {f(n['ndhs_distance_barrier_pct'])}% of women; Spearman with 2025 SDG 3.8.2 = {rho:.2f}</td></tr>\n"
        )
        hmap = ha.set_index("regn")
    else:
        hmap = None
    sp_p = out_dir / "d7_ndhs_spatial_sae_validation.csv"
    if sp_p.exists():
        sp = pd.read_csv(sp_p)
        n_matched = int(sp["ndhs_n_clusters"].notna().sum())
        med_cl = float(sp["ndhs_n_clusters"].median()) if n_matched else 0.0
        r_w = float(sp["r_eblup_ndhs_wealth"].iloc[0])
        rho_w = float(sp["rho_eblup_ndhs_wealth"].iloc[0])
        r_cc = float(sp["r_eblup_clean_cook"].iloc[0])
        rows += (
            "<tr><td>NDHS 2022 spatial SAE &amp; validation (112 dom.)</td>"
            f"<td>{n_matched}/112 domains (med. {med_cl:.0f} clusters); r(EBLUP, wealth) = {r_w:.2f} (rho = {rho_w:.2f})</td>"
            f"<td>3 DHS GIS covariates (aridity, LST, travel time) added to Spatial SAR FH; r(clean cook) = {r_cc:.2f}; 2-10km GPS displacement caveat</td></tr>\n"
        )
    pillars = ["Safe/basic water", "Sanitation + hygiene", "Durable shelter materials", "PhilHealth coverage"]
    body = []
    order = sorted(xc["regn"].unique(), key=lambda r: (r != 0, list(REGN_ORDER_LOCAL).index(r) if r in REGN_ORDER_LOCAL else 99))
    for rg in order:
        sub = xc[xc["regn"] == rg].set_index("pillar")
        name = "Philippines" if rg == 0 else str(sub["region_short"].iloc[0])
        cells = []
        for p in pillars:
            if p in sub.index:
                cells.append(f"<td>{f(sub.loc[p, 'apis_2022_pct'])} / {f(sub.loc[p, 'ndhs_2022_pct'])}</td>")
            else:
                cells.append("<td>n/a</td>")
        fd = f(hmap.loc[rg, "ndhs_facility_delivery_pct"]) if hmap is not None and rg in hmap.index else "n/a"
        db = f(hmap.loc[rg, "ndhs_distance_barrier_pct"]) if hmap is not None and rg in hmap.index else "n/a"
        body.append(f"<tr><td>{html_mod.escape(name)}</td>{''.join(cells)}<td>{fd}</td><td>{db}</td></tr>")
    w_gap_note = ""
    if "Safe/basic water" in nat.index:
        w0 = nat.loc["Safe/basic water"]
        w_gap_note = (
            f" Table 3 gaps use unrounded 2-decimal values "
            f"(e.g., water {float(w0['apis_2022_pct']):.2f}% - {float(w0['ndhs_2022_pct']):.2f}% "
            f"= {float(w0['gap_pp']):+.2f} pp vs. 1-decimal display "
            f"{f(w0['apis_2022_pct'])} / {f(w0['ndhs_2022_pct'])})."
        )
    tbl4 = (
        "<div class=\"table-wrap\"><table>\n"
        f"<caption>Table 4. NDHS 2022 vs APIS 2022 regional cross-check (% of population or women; APIS / NDHS). NIR is a pooled W. and C. Visayas proxy. NDHS aggregates only.{w_gap_note}</caption>\n"
        '<thead><tr><th scope="col">Region</th><th scope="col">Safe/basic water</th><th scope="col">Sanitation + hygiene</th><th scope="col">Durable shelter</th><th scope="col">PhilHealth</th><th scope="col">NDHS facility delivery</th><th scope="col">NDHS distance barrier</th></tr></thead>\n'
        f"<tbody>{''.join(body)}</tbody>\n</table></div>"
    )
    return rows, tbl4


REGN_ORDER_LOCAL = [0, 13, 14, 1, 2, 3, 4, 17, 5, 6, 18, 7, 8, 9, 10, 11, 12, 16, 19]


def _agency_diag_rows(out_dir: Path) -> str:
    """Return Table 3 diagnostic rows for local Meralco (2022-2026), NEA (2024-2025), and PhilHealth (2022-2026 1H)."""
    rows = ""
    mer_p = out_dir / "e1_meralco_rates_2022_2026.csv"
    if mer_p.exists():
        md = pd.read_csv(mer_p)
        m25 = md[md["year"] == 2025]
        m26 = md[md["year"] == 2026]
        d26 = md[md["year_month"] == "2026-12"]
        if not m25.empty and not m26.empty and not d26.empty:
            r25_150 = float(m25["eff_rate_150kwh_nl_php_kwh"].mean())
            r25_200 = float(m25["eff_rate_200kwh_php_kwh"].mean())
            r26_200 = float(m26["eff_rate_200kwh_php_kwh"].mean())
            d26_200 = float(d26.iloc[0]["eff_rate_200kwh_php_kwh"])
            d26_gc = float(d26.iloc[0]["generation_charge_php_kwh"])
            rows += (
                f"<tr><td>Meralco Monthly Tariffs (2022-2026, {len(md)} mos)</td>"
                f"<td>2025 150kWh avg PHP {r25_150:.2f}/kWh (200kWh {r25_200:.2f})</td>"
                f"<td>2026 200kWh avg PHP {r26_200:.2f}/kWh (+{(r26_200/r25_200-1)*100:.1f}% vs 2025 200kWh avg); Dec 2026 200kWh PHP {d26_200:.2f}/kWh (+{(d26_200/r25_200-1)*100:.1f}% vs 2025 200kWh avg, GC {d26_gc:.2f}); Apr 2026 0-50kWh lifeline = PHP 0</td></tr>\n"
            )
    nea_p = out_dir / "e1_nea_ec_2024_2025.csv"
    if nea_p.exists():
        nd = pd.read_csv(nea_p).set_index("regn")
        if 0 in nd.index and 19 in nd.index and 9 in nd.index and 17 in nd.index:
            tot = nd.loc[0]
            barmm = nd.loc[19]
            zamb = nd.loc[9]
            mim = nd.loc[17]
            nat_pre = float(tot["nat_res_implied_rate_2025"])
            nat_all = nat_pre * 1.114 + 0.37
            rows += (
                "<tr><td>NEA 121-EC Rural Electrification (2024-2025)</td>"
                f"<td>{tot['served_conn_2025']/1e6:.2f}M / {tot['potential_conn_2025']/1e6:.2f}M served ({tot['energization_pct_2025']:.2f}%; {tot['unserved_conn_2025']/1e6:.2f}M unserved)</td>"
                f"<td>BARMM {barmm['energization_pct_2025']:.1f}%, Zamboanga {zamb['energization_pct_2025']:.1f}%; 2025 res. rate PHP {nat_pre:.2f}/kWh pre-VAT (~{nat_all:.2f} incl. VAT+UC); MIMAROPA {mim['island_or_exact_sys_rate_dec2025']:.2f}</td></tr>\n"
            )
    ph_p = out_dir / "e1_philhealth_stats_2022_2026.csv"
    v2_p = out_dir / "d5_che_vol2_decomposition.csv"
    if ph_p.exists():
        phd = pd.read_csv(ph_p).set_index("period")
        if "2025" in phd.index:
            p25 = phd.loc["2025"]
            med_all = float(pd.read_csv(v2_p).set_index("group").loc["All Households", "share_medicines_pct"]) if v2_p.exists() else 0.0
            ind_b = float(p25["premium_indirect_php_b"])
            ind_lbl = f"PHP {ind_b*1e3:.1f}M" if ind_b < 0.05 else f"PHP {ind_b:.2f}B"
            rows += (
                "<tr><td>PhilHealth Claims, GAMOT &amp; NBB (2022-2026 1H)</td>"
                f"<td>2025: {p25['reg_beneficiaries']/1e6:.1f}M reg. ({p25['reg_coverage_pct']:.1f}%), PHP {p25['benefit_expense_total_php_b']:.1f}B benefit exp.</td>"
                f"<td>{p25['nbb_govt_compliance_pct']:.0f}% govt NBB vs {p25['claims_private_share_pct']:.1f}% private claims; GAMOT PHP {p25['gamot_expense_php_b']*1e3:.0f}M ({p25['gamot_share_benefit_pct']:.2f}%) vs {med_all:.1f}% OOP meds; 2025 indirect subsidy {ind_lbl}</td></tr>\n"
            )
    return rows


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
    wd_top = pd.read_csv(out_dir / "d7_wdro_optimal_policy_portfolio.csv")
    wd_150 = wd_top[(wd_top["budget_php_b"] == 150.0) & (wd_top["mode"] == "WDRO_Robust")].iloc[0]
    ndhs_diag_rows, ndhs_table4 = _ndhs_html(out_dir)
    agency_diag_rows = _agency_diag_rows(out_dir)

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

    pol_by_k = {str(r["lever_name"]).split(".")[0]: r for _, r in pol.iterrows()}
    pol1 = pol_by_k["1"]
    pol1_after = float(pol1["p0_dlf_after_pct"])
    pol1_delta = float(pol1["delta_p0_pp"])
    pol1_unfort = pol1_after - pol1_delta
    lev27_sum_b = sum(float(pol_by_k[k]["fiscal_cost_php_b"]) for k in ("2", "3", "4", "5", "6", "7"))
    pkg_cost_b = float(pkg["fiscal_cost_php_b"])
    table2_note = (
        f'<p class="s-note"><strong>Notes:</strong> Row 1 ({html_mod.escape(str(pol1["lever_name"]), quote=True)}): '
        f'<code>P0_DLF After</code> stays at {pol1_after:.2f}% because fortification is already built into the 2025 baseline; '
        f'{pol1_delta:+.2f} pp ({float(pol1["persons_lifted_k"]):,.0f}k persons, '
        f'PHP {float(pol1["deficit_reduction_php_b"]):,.1f}B/yr deficit avoided) is the averted counterfactual gap '
        f'(without fortification, the 2025 shortfall would be {pol1_unfort:.2f}%). '
        f'Individual Lever 2-7 fiscal costs sum to PHP {lev27_sum_b:,.2f}B, rounded to PHP {pkg_cost_b:,.1f}B in Row 9.</p>'
    )

    safe_date = html_mod.escape(date_str, quote=True)
    base_url = (site_url.strip() if site_url and site_url.strip().startswith(("http://", "https://")) else DEFAULT_SITE_URL).rstrip("/")
    og_url = f"{base_url}/"
    og_img = f"{base_url}/figures/fig1_living_standards_ladder.png"
    idx_title = "Philippine Dignified Living Cost & Living Wage Audit (2021-2026)"
    idx_desc = (
        f"4-pax 2025 Dignified Living Floor: PHP {dlf4:,.0f}/mo ({inc25['p0_dlf_eoscale_pct']:.2f}% below floor vs. "
        f"{inc25['cum_p0_psa_pct']:.2f}% official PSA poverty). Gross living wage (emp. FTE): PHP {nat_lw:,.0f}/mo "
        f"({nat_lw/nat_nw:.2f}x NWPC min.). 18 regions, 112 provinces/HUCs, 499,213 FIES households."
    )
    meta_tags = _social_meta_tags(idx_title, idx_desc, og_url, "website", og_img)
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
        ("fig11_policy_counterfactuals.png", "Figure 11. Policy Counterfactuals: Individual Levers, Wage Hikes &amp; Integrated Dignity Package."),
        ("fig12_multiverse_sensitivity.png", "Figure 12. 128-Fork Methodological Sensitivity Specification Curve (2025 Dignified Living Cost)."),
        ("fig13_sae_choropleth_map.png", "Figure 13. Sub-Dignity Geography of the Philippines (2025): 112 Atomic Provinces &amp; HUCs with NCR Inset (Spatial SAR EBLUP)."),
        ("fig14_fusion_synthetic_panel_intrahousehold.png", "Figure 14. Cross-Survey Fusion (Brunckhorst 2026 HiGHS LP), Synthetic Panel Mobility (Dang &amp; Lanjouw 2023) &amp; Intrahousehold Shares (LPW/Calvi)."),
        ("fig15_mvpf_wdro_policy_portfolio.png", "Figure 15. Policy Welfare Analysis: Hendren-Sprung-Keyser MVPF Ranking &amp; Mohajerin Esfahani-Kuhn WDRO Budget Allocation."),
        ("fig16_spec_curve_128forks_and_pwd_cate.png", "Figure 16. Orthogonal ANOVA of 128-Fork Spec Curve &amp; Heterogeneous 5-Fold PSU-Grouped DML/DR-Learner PWD Extra Costs."),
    ]
    figs_html = "\n".join(
        f'<figure><img src="figures/{fn}" alt="{cap}" loading="lazy"><figcaption>{cap}</figcaption></figure>'
        for fn, cap in figs
    )

    refs_html = _extract_refs_html()
    page = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
{meta_tags}
{FAVICON_LINK}
<title>Philippine Dignified Living Cost &amp; Living Wage Audit (2021-2026)</title>
<style>{BASE_CSS}</style></head>
<body>
<a class="skip-link" href="#main-content">Skip to main content</a>
<header><div class="wrap">
  <div class="kicker">v2.0 Empirical Audit &middot; FIES 2021-2025 &middot; FIES-LFS 2023-2025 &middot; APIS 2019-2022 &middot; 13 Live Open Feeds &middot; 7 Local Sources (8 OK_LOCAL Feeds)</div>
  <h1>The Cost of a Dignified Life in the Philippines (2021-2026)</h1>
  <p class="subtitle">Cost-of-living and living-wage estimates across 18 Philippine regions and 112 provinces and HUCs. The study pairs Rao &amp; Min (2018) Decent Living Standards and Anker living-income costing with spatial small-area estimation, intrahousehold resource shares, disability extra-cost models, and policy simulations.</p>
  <nav class="meta" aria-label="Primary">
    <span>Updated {safe_date}</span>
    <a href="index.html" aria-current="page">Main Report</a>
    <a href="calculator.html" class="btn-cta">Open Interactive Calculator</a>
    <a href="summary.html">Plain-English Summary</a>
    <a href="roadmap.html">Literature &amp; Data</a>
    <a href="manual-datasets.html">Manual Datasets</a>
    <a href="methodology.html">Methodology</a>
    <a href="data-policy.html">Data Policy</a>
    <a href="bugs.html">Audit Log</a>
    <a href="license.html">License</a>
    <a href="{DEFAULT_REPO_URL}" target="_blank" rel="noopener noreferrer">GitHub Repo</a>
  </nav>
</div></header>

<main id="main-content" tabindex="-1"><div class="wrap">
  <div class="kpi-grid">
    <div class="kpi"><div class="kpi-label">4-Pax Dignified Floor (2025)</div><div class="kpi-val">PHP {dlf4:,.0f}/mo</div><div class="kpi-note">Anker NFNH check: PHP {nat_ank:,.0f} ({ank_div:+.1f}%); SRL: PHP {srl4:,.0f}/mo</div></div>
    <div class="kpi coral"><div class="kpi-label">Below Dignified Floor (PCINC)</div><div class="kpi-val">{inc25['p0_dlf_eoscale_pct']:.2f}%</div><div class="kpi-note">vs. PSA tab16 exact {inc25['cum_p0_psa_pct']:.2f}% | PCEXP: {exp25['p0_dlf_eoscale_pct']:.2f}%</div></div>
    <div class="kpi teal"><div class="kpi-label">Gross Living Wage (Emp. FTE)</div><div class="kpi-val">PHP {nat_lw:,.0f}/mo</div><div class="kpi-note">{nat_fte:.2f} FTE | {nat_lw/nat_nw:.2f}x NWPC min. | {all_w['pct_below_lw_emp_fte']:.1f}% earners below</div></div>
    <div class="kpi amber"><div class="kpi-label">PWD Extra Cost (Dual-Track)</div><div class="kpi-val">+{pwd0['extra_cost_pct']:.2f}% / +{dml_all['extra_cost_pct']:.2f}%</div><div class="kpi-note">Composite SoL / DML Asset SoL | GSR +25/+45/+55%</div></div>
    <div class="kpi purple"><div class="kpi-label">Dignity Package (Levers 2-7)</div><div class="kpi-val">{pkg['delta_p0_pp']:+.2f} pp</div><div class="kpi-note">{pkg['persons_lifted_k']:,.0f}k lifted above DLF (PHP {pkg['fiscal_cost_php_b']:,.1f}B/yr)</div></div>
  </div>

  <div class="callout teal">
    <div><strong>Interactive Household Budget &amp; Living Wage Calculator:</strong> Adjust region, urban/rural setting, household members, tenure, diet standard, disability track, and policy options to calculate 2025/2026 budgets and RA 11199 / 11223 / HDMF / TRAIN take-home pay.</div>
    <a href="calculator.html" class="btn-cta">Launch Calculator &rarr;</a>
  </div>

  <h2 id="executive-summary">1. Executive Summary &amp; Headline Findings</h2>
  <p>Official Philippine poverty lines measure a minimum survival bundle. In 2025, <strong>{inc25['cum_p0_psa_pct']:.2f}%</strong> of the population fell below PSA <code>tab16</code> poverty thresholds, replicated using <code>MEM_RFACT</code> across <strong>499,213 FIES households</strong> (2021-2025). Costing a full Decent Living Standards basket (Rao &amp; Min, 2018) puts nearly two in five Filipinos below a dignified living floor. The basket uses palatable RA 8976-fortified PDRI-2018 diets, 2025 DOE regional LPG prices, FIES Vol. 1-2 housing, utility, and commute data, APIS 2019-2022 material indicators, and 2025 statutory tax schedules. Headline findings:</p>
  <ul>
    <li><strong>5-Rung Living Standards Ladder (2025, PCINC, theta = 0.73):</strong> {inc25['cum_p0_psa_pct']:.2f}% official poor, <strong>{inc25['p0_dlf_eoscale_pct'] - inc25['cum_p0_psa_pct']:.2f} pp</strong> above PSA PT yet below the Dignified Living Floor, and <strong>{100.0 - inc25['p0_srl_pct']:.2f}%</strong> above the shock-resilient line (aggregate dignity deficit: <strong>PHP {inc25['national_dignity_deficit_php_b']:,.1f}B/yr</strong>).</li>
    <li><strong>Non-Monetary Material Deprivation (APIS 2022, N = 43,517):</strong> Only <strong>{core_ok:.2f}%</strong> meet all 4 core physical pillars (durable shelter, safe water, private sanitation, electricity) and just <strong>{all10:.2f}%</strong> meet all 10 DLS indicators.</li>
    <li><strong>Housing and Health Pressures:</strong> Excluding imputed rent raises official poverty by <strong>+{hph['imputed_rent_illusion_psa_pp']:.2f} pp</strong> and sub-dignity share by <strong>+{hph['imputed_rent_illusion_dlf_pp']:.2f} pp</strong>. Stone/Ballesteros Residual Income Shelter Poverty hits <strong>{hph['renter_rim_shelter_poor_pct']:.1f}%</strong> of renters (all HHs <strong>{hph['all_rim_shelter_poor_pct']:.1f}%</strong>). Out-of-pocket health shocks push <strong>{che25['dropped_below_dlf_pp']:.2f} pp</strong> below the Dignified Floor (revised 2025 SDG 3.8.2: <strong>{che25['sdg382_2025_pop_pct']:.2f}%</strong>; CHE &gt;10%: <strong>{che25['che10_pop_pct']:.2f}%</strong>).</li>
    <li><strong>Spatial SAR Small-Area Estimation (112 Atomic Provinces/HUCs):</strong> Using zero-error external covariates (<code>PO_2024</code>, Meta RWI, BIR zonal values, NDHS 2022 GIS), Spatial SAR Fay-Herriot Arcsin-REML (<code>rho={sae_d['spatial_rho']:.3f}</code>, LRT <code>p={sae_d['spatial_lrt_p']:.5f}</code>, <code>LORO R2={sae_d['loro_r2_external']:.3f}</code>) shrinks SEs in <strong>{int(sae_s['n_se_reduced'])}/{int(sae_s['n_domains'])}</strong> domains (median CV {sae_s['median_cv_direct_pct']:.2f}% &rarr; {sae_s['median_cv_eblup_pct']:.2f}%).</li>
    <li><strong>128-Fork Specification Curve (Simonsohn 2020):</strong> Across all 2<sup>7</sup> = 128 combinations (incl. Mastrucci cooling), 2025 sub-dignity spans <strong>{mv['p0_pct'].min():.2f}% to {mv['p0_pct'].max():.2f}%</strong> (median <strong>{scj['obs_median_p0_pct']:.2f}%</strong>, <code>{int(scj['n_distinct'])}/128</code> distinct, joint <code>p={scj['joint_p_median']:.4f}</code>).</li>
    <li><strong>Cross-Survey Fusion, Dynamics &amp; Intrahousehold Equity:</strong> Brunckhorst (2026) HiGHS LP fusion bounds joint sub-DLF &amp; 2+ DLS deprivations at <strong>[{fus_nat['joint_lb_pct']:.1f}%, {fus_nat['joint_ub_pct']:.1f}%]</strong>. Dang-Lanjouw (2023) synthetic panels (<code>2023-&gt;2025</code>) find <strong>{syn_nat['chronic_sub_dlf_pct']:.1f}%</strong> chronic, <strong>{syn_nat['upward_escape_pct']:.1f}%</strong> escape, <strong>{syn_nat['downward_slippage_pct']:.1f}%</strong> slippage. LPW/Calvi assignable clothing (100% Vol. 2 join) estimates shares M <strong>{lpw_all.iloc[0]['lpw_resource_share']:.3f}</strong> / W <strong>{lpw_all.iloc[1]['lpw_resource_share']:.3f}</strong> / C <strong>{lpw_all.iloc[2]['lpw_resource_share']:.3f}</strong>.</li>
  </ul>

  <h2 id="figures">2. Empirical Results &amp; Visual Evidence (16 Figures)</h2>
  {figs_html}

  <h2 id="regional-living-wage">3. Regional Living Wage &amp; Dignity Shortfall Table (2025)</h2>
  <div class="table-wrap"><table>
    <caption>Table 1. 2025 Regional Dignified Living Floor (4-pax, Owner/RENTVAL), Gross Living Wage (Empirical FTE), NWPC Minimum Wage, and Population Shortfalls.</caption>
    <thead><tr><th scope="col">Region</th><th scope="col">Net DLF (4-pax)</th><th scope="col">Emp. FTE</th><th scope="col">Gross LW/mo</th><th scope="col">Gross LW/d (26.08d)</th><th scope="col">NWPC/d</th><th scope="col">LW / NWPC</th><th scope="col">PSA PT P0</th><th scope="col">DLF P0</th></tr></thead>
    <tbody>{"".join(lw_rows)}</tbody>
  </table></div>

  <h2 id="policy-counterfactuals">4. Policy Counterfactuals &amp; MVPF Ranking (FIES-LFS 2025)</h2>
  <div class="table-wrap"><table>
    <caption>Table 2. Simulated 2025 National Impact of Individual Policy Levers, Minimum Wage Hikes, Integrated Dignity Package, and Social-Welfare MVPF (gamma = 1, MEM_RFACT-weighted).</caption>
    <thead><tr><th scope="col">Policy Lever</th><th scope="col">Est. Fiscal Cost/yr</th><th scope="col">P0_DLF After</th><th scope="col">Change</th><th scope="col">Persons Lifted</th><th scope="col">Deficit Cut/yr</th><th scope="col">SW-MVPF (&gamma;=1)</th></tr></thead>
    <tbody>{"".join(pol_rows)}</tbody>
  </table></div>
  {table2_note}

  <h2 id="econometric-diagnostics">5. Extended Econometric Diagnostics</h2>
  <div class="table-wrap"><table>
    <caption>Table 3. Key diagnostics from Stages 04b, 06b, and 07.</caption>
    <thead><tr><th scope="col">Module</th><th scope="col">Primary Metric</th><th scope="col">Key Diagnostic / Robustness</th></tr></thead>
    <tbody>
      <tr><td>Spatial SAR Fay-Herriot SAE (112 dom.)</td><td>rho = {sae_d['spatial_rho']:.3f} (p = {sae_d['spatial_lrt_p']:.5f})</td><td>LORO R2 = {sae_d['loro_r2_external']:.3f}; cal. slope = {sae_d['calibration_slope_dir_on_eblup']:.3f}; {int(sae_s['n_se_reduced'])}/{int(sae_s['n_domains'])} SEs cut</td></tr>
      <tr><td>Brunckhorst (2026) HiGHS LP Fusion</td><td>Joint [{fus_nat['joint_lb_pct']:.2f}%, {fus_nat['joint_ub_pct']:.2f}%]</td><td>CI point = {fus_nat['joint_ci_point_pct']:.2f}%; Union [{fus_nat['union_lb_pct']:.2f}%, {fus_nat['union_ub_pct']:.2f}%]</td></tr>
      <tr><td>Dang-Lanjouw (2023) Synthetic Panel</td><td>Chronic {syn_nat['chronic_sub_dlf_pct']:.2f}%</td><td>Escape {syn_nat['upward_escape_pct']:.2f}%; Slippage {syn_nat['downward_slippage_pct']:.2f}% (rho={syn_nat['rho_used']:.3f})</td></tr>
      <tr><td>LPW (2022 JPE) / Calvi (2020) Shares</td><td>M {lpw_all.iloc[0]['lpw_resource_share']:.3f} / W {lpw_all.iloc[1]['lpw_resource_share']:.3f} / C {lpw_all.iloc[2]['lpw_resource_share']:.3f}</td><td>100.00% Vol. 2 join (163,268 HHs); incl. TOTAL_3124 infants</td></tr>
      <tr><td>DML / DR-Learner PWD Extra Cost</td><td>+{dml_all['extra_cost_pct']:.2f}% (SE {dml_all['se_extra_cost_pct']:.2f})</td><td>5-fold PSU-grouped Asset/Housing SoL; Track 2 GSR +25/+45/+55%</td></tr>
      <tr><td>2026 CoL Crisis &amp; WDRO Portfolio</td><td>+{m26['uniform_dls_infl_25_26_pct']:.2f}% infl / +{m26['delta_p0_hh_specific_pp']:.2f} pp P0</td><td>WDRO PHP 150B OOS deficit = PHP {wd_150['deficit_2026_oos_php_b']:.2f}B/yr</td></tr>
      <tr><td>Post-Sept 2026 Statutory Shock</td><td>P0_DLF = {m26.get('p0_dlf_2026_statutory_shock_pct', m26['p0_dlf_2026_hh_specific_pct']):.2f}% ({m26.get('delta_p0_statutory_vs_base_pp', m26['delta_p0_hh_specific_pp']):+.2f} pp)</td><td>LTFRB +{m26.get('ltfrb_2026_fare_hike_pct', 0.0):.1f}% + MWSS +{m26.get('mwss_2026_water_hike_pct', 0.0):.1f}% (+{m26.get('extra_persons_statutory_shock_k', 0.0):.0f}k vs CPI)</td></tr>
      {ndhs_diag_rows}
      {agency_diag_rows}
    </tbody>
  </table></div>
  {ndhs_table4}

  <h2 id="limitations">6. Key Limitations &amp; Manual Datasets</h2>
  <p>FIES 2025 Vol. 2 is not yet out, so granular sub-items use 2023 Vol. 2 CPI-updated to 2025. APIS 2022 also precedes RA 12000 (NIR). Alongside 13 live Tier-1 open feeds (including WB/JMP WASH &amp; nutrition), the pipeline ingests 7 local official agency sources (8 <code>OK_LOCAL</code> feeds): signed MWSS-RO CY 2023-2026 water tariffs, 8 official LTFRB fare guide PDFs (2025 &amp; Sept 28, 2026), BSP RREPI (2016-2024), NDHS 2022 (DHS Program; weighted aggregates only, with no anthropometry or anemia biomarkers in the 2022 round), Meralco monthly rate schedules (2022-2026, 60 mos / 180 PDFs), NEA 2024-2025 Annual Reports (121 ECs), and PhilHealth Stats &amp; Charts (2022-2026 1H, 5 PDFs). Only 4 optional items remain in <a href="manual-datasets.html">Manual Datasets Needed</a>. Raw microdata stay out of the repo under PSA PSADA and DHS Program terms.</p>

  <h2 id="references">7. References</h2>
  <div class="refs">{refs_html}</div>
</div></main>
<footer><div class="wrap">
  <p>Updated {safe_date} &middot; Companion pages: <a href="summary.html">Plain-English Summary</a> &middot; <a href="calculator.html">Calculator</a> &middot; <a href="roadmap.html">Literature &amp; Data</a> &middot; <a href="manual-datasets.html">Manual Datasets</a> &middot; <a href="methodology.html">Methodology</a> &middot; <a href="data-policy.html">Data Policy</a> &middot; <a href="bugs.html">Audit Log</a> &middot; <a href="license.html">License</a>.</p>
  <p class="cite-note"><strong>About / Cite &amp; Verify:</strong> Philippine Dignified Living Cost &amp; Living Wage Audit v2.0 (2021-2026) &mdash; <a href="{DEFAULT_REPO_URL}" target="_blank" rel="noopener noreferrer">{DEFAULT_REPO_URL}</a>. Built from PSA PSADA-compliant summary CSVs and weighted agency aggregates. Code: MIT; Report, figures &amp; derived CSV summary tables: CC-BY-4.0.</p>
</div></footer>
</body></html>"""
    return _ascii(page)


def main() -> None:
    args = parse_cli(
        "Stage 9: Verify Crossref DOIs and build docs/*.html including interactive calculator.",
        extra_flags=[
            (["--docs-dir"], {"default": None, "help": "Output docs dir (default: docs)"}),
            (["--site-url"], {"default": DEFAULT_SITE_URL, "help": "GitHub Pages base URL for canonical/OG tags"}),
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
    atomic_write_text(build_summary_html(out_dir, BASE_CSS, args.date, args.site_url), docs_dir / "summary.html", encoding="ascii")
    atomic_write_text(build_calculator_html(out_dir, BASE_CSS, args.site_url, args.date), docs_dir / "calculator.html", encoding="ascii")

    for md_name, html_name, title, subtitle, is_pre in [
        ("LITERATURE_AND_DATA_ROADMAP.md", "roadmap.html", "Literature & Open Data Roadmap", "Literature matrix from early foundations to 2020-2026 methods (Crossref-verified DOIs) and Philippine open data inventory.", False),
        ("MANUAL_DATASETS_NEEDED.md", "manual-datasets.html", "Manual Datasets Needed", "Links to HTTP 403 Philippine portals and registration- or PSADA-gated datasets that must be downloaded manually.", False),
        ("METHODOLOGY.md", "methodology.html", "Methodology & Equations", "Equations for the DLS and Anker budgets, statutory tax inversion, disability extra-cost models, spatial small-area estimation, MVPF, and WDRO.", False),
        ("DATA_POLICY.md", "data-policy.html", "Data Provenance & Policy", "PSA PSADA compliance rules, non-bypass policy, live external feed provenance, and gitignored cache/manual folders.", False),
        ("bugs.md", "bugs.html", "Verification & Audit Log", "Code, schema, statistical anchor, tax parity, and Crossref DOI audit notes.", False),
        ("LICENSE", "license.html", "License", "MIT License for code and CC-BY-4.0 for report content, figures, and derived CSV summary tables.", True),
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
            atomic_write_text(_render_md_page(title, subtitle, md_txt, is_pre=is_pre, slug=html_name, date_str=args.date, site_url=args.site_url), docs_dir / html_name, encoding="ascii")

    # Strict pure-ASCII check across all generated HTML pages
    for hp in sorted(docs_dir.glob("*.html")):
        txt = hp.read_text(encoding="ascii")
        assert all(ord(c) < 128 for c in txt), f"Non-ASCII byte detected in {hp.name}"
    print(f"[09] Synced all pure-ASCII pages into {docs_dir}")


if __name__ == "__main__":
    main()
