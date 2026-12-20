"""Automated invariance, provenance, tax-parity, and publication-gate tests for Philippine Dignified Living Cost v2.0."""
from __future__ import annotations

import csv
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FETCHED = ROOT / "data" / "fetched"
DOCS = ROOT / "docs"

sys.path.insert(0, str(ROOT))
from dls_io import gross_to_net_2025, solve_gross_from_net_2025


def test_statutory_2025_tax_engine() -> None:
    """Verify exact SSS (RA 11199), PhilHealth (RA 11223), Pag-IBIG (HDMF 460), and TRAIN (RA 10963) inversion."""
    # Floor & cap unit assertions
    lo = gross_to_net_2025(1000.0)
    assert lo["sss_ee"] == 250.0         # 5% of MSC floor PHP 5,000
    assert lo["philhealth_ee"] == 250.0  # 2.5% of PHP 10,000 floor
    assert lo["pagibig_ee"] == 10.0      # 1% for gross <= PHP 1,500

    hi = gross_to_net_2025(150000.0)
    assert hi["sss_ee"] == 1750.0        # 5% of MSC cap PHP 35,000
    assert hi["philhealth_ee"] == 2500.0 # 2.5% of PHP 100,000 cap
    assert hi["pagibig_ee"] == 200.0     # cap PHP 200/mo

    for g in (12000.0, 15172.0, 17369.0, 21808.0, 35000.0, 65000.0, 120000.0):
        fwd = gross_to_net_2025(g)
        inv = solve_gross_from_net_2025(fwd["net_mo"])
        assert abs(inv["gross_mo"] - g) < 0.05, f"Round-trip failed at PHP {g}: got {inv['gross_mo']}"


def test_calculator_js_tax_parity() -> None:
    """Verify JavaScript tax engine inside docs/calculator.html matches Python dls_io.py within PHP 0.02."""
    calc_txt = (DOCS / "calculator.html").read_text(encoding="ascii")
    m = re.search(r"(function sss2025\(g\).*?function solveGross\(target\).*?\n\})", calc_txt, re.S)
    assert m, "Could not locate JS statutory tax functions in docs/calculator.html"
    salaries = [10000, 12000, 14500, 15000, 15172, 17369, 20000, 21808, 25000, 30000,
                35000, 40000, 50000, 65000, 80000, 100000, 120000, 150000, 200000, 250000]
    node_js = m.group(1) + f"\nconsole.log(JSON.stringify({json.dumps(salaries)}.map(g=>({{g,fn:grossToNet(g),inv:solveGross(grossToNet(g).net)}}))));"
    res = subprocess.run(["node", "-e", node_js], capture_output=True, text=True, check=True)
    for row in json.loads(res.stdout):
        py_fn = gross_to_net_2025(row["g"])
        py_inv = solve_gross_from_net_2025(py_fn["net_mo"])
        assert abs(row["fn"]["net"] - py_fn["net_mo"]) < 0.02
        assert abs(row["inv"]["gross"] - py_inv["gross_mo"]) < 0.02


def test_psa_tab16_exact_anchor() -> None:
    """Verify exact PSA tab16 population poverty replication (MEM_RFACT) across 2021, 2023, and 2025."""
    lad = pd.read_csv(FETCHED / "d4_living_standards_ladder.csv")
    expected = {2021: 17.88, 2023: 15.54, 2025: 9.73}
    for yr, exp_val in expected.items():
        sub = lad[(lad["year"] == yr) & (lad["metric"] == "PCINC")]
        assert not sub.empty, f"Missing PCINC rows for {yr}"
        got = float(sub.iloc[0]["cum_p0_psa_pct"])
        assert abs(got - exp_val) <= 0.05, f"PSA anchor {yr}: got {got:.2f}%, expected {exp_val:.2f}%"


def test_all_expected_csvs_nonempty() -> None:
    """Verify every CSV listed in run_all.py exists in data/fetched/ and has at least one row."""
    ra = (ROOT / "run_all.py").read_text(encoding="utf-8")
    expected = re.findall(r'"([a-z0-9_]+\.csv)"', ra)
    assert len(expected) >= 70
    for fn in expected:
        p = FETCHED / fn
        assert p.exists(), f"Missing expected CSV: {fn}"
        with p.open(newline="", encoding="utf-8") as fh:
            n = max(sum(1 for _ in csv.reader(fh)) - 1, 0)
        assert n >= 1, f"Empty expected CSV: {fn}"


def test_zero_nans_in_frontier_tables() -> None:
    """Verify zero NaNs in MVPF, WDRO, Spatial SAR SAE diagnostics, and 2026 statutory-shock microsim."""
    for fn in [
        "d7_policy_mvpf_ranking.csv",
        "d7_wdro_optimal_policy_frontier.csv",
        "d7_sae_diagnostics.csv",
        "d7_2026_col_crisis_microsim.csv",
    ]:
        df = pd.read_csv(FETCHED / fn)
        assert len(df) >= 1
        assert int(df.isna().sum().sum()) == 0, f"Unexpected NaNs found in {fn}"


def test_lpw_shares_and_fusion_bounds() -> None:
    """Verify LPW resource shares sum to 1.000 (+/-0.002) and Brunckhorst LP bounds satisfy lb <= ci <= ub."""
    lpw = pd.read_csv(FETCHED / "d6b_intrahousehold_resource_shares.csv")
    for panel, grp in lpw.groupby("panel"):
        s = float(grp["lpw_resource_share"].sum())
        assert abs(s - 1.0) <= 0.002, f"LPW panel '{panel}' sums to {s:.4f}"

    fus = pd.read_csv(FETCHED / "d4b_fused_apis_fies_dignity_bounds.csv")
    assert np.all(fus["joint_lb_pct"] <= fus["joint_ci_point_pct"] + 1e-6)
    assert np.all(fus["joint_ci_point_pct"] <= fus["joint_ub_pct"] + 1e-6)
    assert np.all(fus["union_lb_pct"] <= fus["union_ci_point_pct"] + 1e-6)
    assert np.all(fus["union_ci_point_pct"] <= fus["union_ub_pct"] + 1e-6)


def test_all_e1_feeds_referenced_downstream() -> None:
    """Verify every e1_*.csv file in data/fetched/ is actively read by at least one stage script (02-09)."""
    stage_srcs = {py.name: py.read_text(encoding="utf-8") for py in sorted(ROOT.glob("0[2-9]*.py")) + sorted(ROOT.glob("0[46]b*.py"))}
    e1_files = sorted(FETCHED.glob("e1_*.csv"))
    assert len(e1_files) >= 16
    for e1 in e1_files:
        users = [nm for nm, s in stage_srcs.items() if e1.name in s]
        assert users, f"Unused external CSV not read by any downstream stage: {e1.name}"


def test_crossref_dois_100pct_http200() -> None:
    """Verify 100% of audited Crossref DOIs returned HTTP 200."""
    v = pd.read_csv(FETCHED / "verified_dois.csv")
    assert len(v) >= 40
    assert int((v["status"] == 200).sum()) == len(v)


def test_docs_pure_ascii_and_16_figures() -> None:
    """Verify all 8 HTML pages are strict 7-bit ASCII and all 16 figures are >= 30 KB."""
    htmls = sorted(DOCS.glob("*.html"))
    assert len(htmls) == 8
    for hp in htmls:
        assert all(b < 128 for b in hp.read_bytes()), f"Non-ASCII byte in {hp.name}"
    pngs = sorted((DOCS / "figures").glob("*.png"))
    assert len(pngs) == 16
    for p in pngs:
        assert p.stat().st_size >= 30 * 1024, f"Figure too small: {p.name}"
    assert (DOCS / ".nojekyll").exists()
