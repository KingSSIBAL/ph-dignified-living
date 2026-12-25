"""Automated invariance, provenance, tax-parity, security, and publication-gate tests for Philippine Dignified Living Cost v2.0."""
from __future__ import annotations

import csv
import html
import importlib.util
import json
import math
import py_compile
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
FETCHED = ROOT / "data" / "fetched"
DOCS = ROOT / "docs"

sys.path.insert(0, str(ROOT))
from dls_io import (
    attach_basket_col,
    atomic_path,
    gross_to_net_2025,
    pava_isotonic,
    solve_gross_from_net_2025,
    sql_ident,
    sql_path,
    train_2025_annual_tax,
    weighted_quantile,
)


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

    # TRAIN bracket kinks
    assert train_2025_annual_tax(250000.0) == 0.0
    assert abs(train_2025_annual_tax(400000.0) - 22500.0) < 1e-6
    assert abs(train_2025_annual_tax(800000.0) - 102500.0) < 1e-6
    assert abs(train_2025_annual_tax(2000000.0) - 402500.0) < 1e-6
    assert abs(train_2025_annual_tax(8000000.0) - 2202500.0) < 1e-6

    # Pag-IBIG cliff & SSS MSC discontinuity exact minimal-gross inversion
    for g in (1500.0, 5249.0, 5249.99, 12000.0, 14749.99, 15172.0, 17369.0, 21808.0, 34749.99, 35000.0, 65000.0, 120000.0):
        for inc13 in (False, True):
            fwd = gross_to_net_2025(g, include_13th_month=inc13)
            inv = solve_gross_from_net_2025(fwd["net_mo"], include_13th_month=inc13)
            assert inv["net_mo"] >= fwd["net_mo"] - 1e-9
            assert inv["gross_mo"] <= g + 0.01, f"Overshoot at PHP {g} (13th={inc13}): got {inv['gross_mo']}"
            prev = gross_to_net_2025(max(0.0, inv["gross_mo"] - 0.01), include_13th_month=inc13)
            if inv["gross_mo"] > 0.0:
                assert prev["net_mo"] < fwd["net_mo"] - 1e-9, f"Non-minimal gross at PHP {g}"

    # 13th month PHP 90,000 exemption cliff
    t_90k = gross_to_net_2025(90000.0, include_13th_month=True)
    t_90k_no13 = gross_to_net_2025(90000.0, include_13th_month=False)
    assert t_90k["tax_mo"] == t_90k_no13["tax_mo"]
    t_100k = gross_to_net_2025(100000.0, include_13th_month=True)
    t_100k_no13 = gross_to_net_2025(100000.0, include_13th_month=False)
    assert t_100k["tax_mo"] > t_100k_no13["tax_mo"]

    # Zero, negative, and non-finite sanitization (matching JS solveGross zero guard)
    expected_keys = set(gross_to_net_2025(0.0).keys())
    for bad in (0.0, -100.0, -500.0, float("nan"), float("inf"), float("-inf")):
        r = gross_to_net_2025(bad)
        assert r["gross_mo"] == 0.0 and r["net_mo"] == -500.0
        for inc13 in (False, True):
            inv0 = solve_gross_from_net_2025(bad, include_13th_month=inc13)
            assert set(inv0.keys()) == expected_keys
            assert inv0["gross_mo"] == 0.0 and inv0["net_mo"] == 0.0
            assert all(v == 0.0 for v in inv0.values())
    assert solve_gross_from_net_2025(0)["gross_mo"] == 0.0
    assert solve_gross_from_net_2025(-100)["gross_mo"] == 0.0


def test_calculator_js_tax_parity() -> None:
    """Verify JavaScript tax engine inside docs/calculator.html matches Python ph_tax_2025.py within PHP 0.01."""
    calc_txt = (DOCS / "calculator.html").read_text(encoding="ascii")
    m = re.search(r"(function r2\(x\).*?function solveGross\(target\).*?\n\})", calc_txt, re.S)
    assert m, "Could not locate JS statutory tax functions in docs/calculator.html"
    salaries = [0, -500, 1500, 1500.01, 5249, 5250, 10000, 12000, 14749.99, 14750, 15172, 17369,
                20000, 21808, 25000, 30000, 34749.99, 34750, 35000, 40000, 50000, 65000, 80000,
                100000, 120000, 150000, 200000, 250000]
    node_js = (
        m.group(1)
        + f"\nconst out = {json.dumps(salaries)}.map(g=>({{g,fn:grossToNet(g),inv:solveGross(grossToNet(g).net)}}));"
        + "\nout.push({g: 'NaN', fn: grossToNet(NaN), inv: solveGross(NaN)});"
        + "\nconsole.log(JSON.stringify(out));"
    )
    res = subprocess.run(["node", "-e", node_js], capture_output=True, text=True, check=True)
    for row in json.loads(res.stdout):
        g_py = float("nan") if row["g"] == "NaN" else float(row["g"])
        py_fn = gross_to_net_2025(g_py)
        py_inv = solve_gross_from_net_2025(float("nan") if row["g"] == "NaN" else py_fn["net_mo"])
        assert abs(row["fn"]["net"] - py_fn["net_mo"]) <= 0.01, f"Forward mismatch at {row['g']}"
        if row["g"] == "NaN" or py_fn["net_mo"] <= 0:
            assert row["inv"]["gross"] == 0 and row["inv"]["net"] == 0 and row["inv"]["er_cost"] == 0, (
                f"Expected zero guard for solveGross at {row['g']}, got {row['inv']}"
            )
            assert py_inv["gross_mo"] == 0.0 and py_inv["net_mo"] == 0.0 and py_inv["employer_cost_mo"] == 0.0, (
                f"Expected zero guard for Python solve_gross_from_net_2025 at {row['g']}, got {py_inv}"
            )
        else:
            assert abs(row["inv"]["gross"] - py_inv["gross_mo"]) <= 0.01, f"Inverse mismatch at {row['g']}"

    # Explicit exact half-up centavo rounding parity across target=5000..250000
    targets = list(range(5000, 250001, 100))
    sweep_res = subprocess.run(
        ["node", "-e", m.group(1) + f"\nconsole.log(JSON.stringify({json.dumps(targets)}.map(t => ({{t, r: solveGross(t)}}))));"],
        capture_output=True, text=True, check=True,
    )
    field_pairs = (
        ("gross", "gross_mo"),
        ("net", "net_mo"),
        ("pi_ee", "pagibig_ee"),
        ("pi_er", "pagibig_er"),
        ("tax_mo", "tax_mo"),
        ("er_cost", "employer_cost_mo"),
    )
    for rec in json.loads(sweep_res.stdout):
        t = rec["t"]
        js_r = rec["r"]
        py_r = solve_gross_from_net_2025(t)
        if t == 5000:
            assert js_r["gross"] == 5637.76 and py_r["gross_mo"] == 5637.76
            assert js_r["pi_ee"] == 112.76 and py_r["pagibig_ee"] == 112.76
            assert js_r["pi_er"] == 112.76 and py_r["pagibig_er"] == 112.76
            assert js_r["net"] == 5000.0 and py_r["net_mo"] == 5000.0
        for jk, pk in field_pairs:
            assert abs(js_r[jk] - py_r[pk]) == 0.0, (
                f"Half-centavo parity mismatch at target={t} field {jk}/{pk}: JS={js_r[jk]} vs PY={py_r[pk]}"
            )

    # Explicit non-positive/NaN defense-in-depth checks on JS solveGross
    guard_res = subprocess.run(
        ["node", "-e", m.group(1) + "\nconsole.log(JSON.stringify([0, -500, NaN].map(t => solveGross(t))));"],
        capture_output=True, text=True, check=True,
    )
    for rec in json.loads(guard_res.stdout):
        assert rec["gross"] == 0 and rec["net"] == 0 and rec["er_cost"] == 0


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


def test_zero_nans_in_model_tables() -> None:
    """Verify zero NaNs in MVPF, WDRO, Spatial SAR SAE diagnostics, and 2026 statutory-shock microsim."""
    for fn in [
        "d7_policy_mvpf_ranking.csv",
        "d7_wdro_optimal_policy_portfolio.csv",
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
    stage_srcs = {py.name: py.read_text(encoding="utf-8") for py in sorted(ROOT.glob("0[2-9]*.py")) + sorted(ROOT.glob("stage07_*.py"))}
    e1_files = sorted(FETCHED.glob("e1_*.csv"))
    assert len(e1_files) >= 16
    for e1 in e1_files:
        users = [nm for nm, s in stage_srcs.items() if e1.name in s]
        assert users, f"Unused external CSV not read by any downstream stage: {e1.name}"


def test_ndhs_outputs_aggregate_only() -> None:
    """NDHS 2022 outputs are weighted aggregates only (fixed schema, small row count) and internally consistent."""
    from dls_io import REGN_18_ORDER

    e1 = pd.read_csv(FETCHED / "e1_ndhs_2022_regional_indicators.csv")
    assert list(e1.columns) == ["indicator", "label", "domain", "module", "regn", "region_short", "area",
                                "value_pct", "se_pp", "n_unweighted", "low_n_flag", "note"]
    assert len(e1) < 1500
    assert {0, *REGN_18_ORDER} <= set(e1["regn"].unique())
    v = e1["value_pct"].dropna()
    assert ((v >= 0) & (v <= 100)).all()

    xc = pd.read_csv(FETCHED / "d2_ndhs_apis_crosscheck.csv")
    calc = (xc["apis_2022_pct"] - xc["ndhs_2022_pct"]).round(2)
    assert ((calc - xc["gap_pp"]).abs() <= 0.011).all()

    ha = pd.read_csv(FETCHED / "d5_ndhs_health_access.csv")
    assert len(ha) == 19

    sp = pd.read_csv(FETCHED / "e1_ndhs_2022_spatial_112dom.csv")
    assert 100 <= len(sp) <= 130
    forbidden = {"DHSID", "DHSCLUST", "LATNUM", "LONGNUM", "lat", "lon"}
    assert not (forbidden & set(sp.columns)), f"Privacy leak in spatial CSV: {forbidden & set(sp.columns)}"
    sae = pd.read_csv(FETCHED / "d7_sae_112_provinces.csv")
    assert len(set(sp["atomic_domain"]) & set(sae["atomic_domain"])) >= 110

    nv = pd.read_csv(FETCHED / "d7_ndhs_spatial_sae_validation.csv")
    assert len(nv) == 112
    assert abs(float(nv["r_eblup_ndhs_wealth"].iloc[0])) >= 0.70

    sae_d = pd.read_csv(FETCHED / "d7_sae_diagnostics.csv").iloc[0]
    assert float(sae_d["loro_r2_external"]) >= 0.45


def test_meralco_nea_philhealth_local_feeds() -> None:
    """Verify Meralco 2022-2026, NEA 2024-2025 (121 ECs), and PhilHealth 2022-2026 1H local agency feeds."""
    mer = pd.read_csv(FETCHED / "e1_meralco_rates_2022_2026.csv")
    assert len(mer) == 60
    assert mer["year_month"].iloc[0] == "2022-01" and mer["year_month"].iloc[-1] == "2026-12"
    m25_150 = float(mer.loc[mer["year"] == 2025, "eff_rate_150kwh_nl_php_kwh"].mean())
    d26_200 = float(mer.loc[mer["year_month"] == "2026-12", "eff_rate_200kwh_php_kwh"].iloc[0])
    assert 12.70 <= m25_150 <= 12.78, f"Unexpected 2025 150kWh Meralco avg: {m25_150}"
    assert 15.55 <= d26_200 <= 15.65, f"Unexpected Dec 2026 200kWh Meralco rate: {d26_200}"
    apr_dec_26_ll = mer.loc[(mer["year"] == 2026) & (mer["month"] >= 4), "bill_lifeline_50kwh_php"]
    assert len(apr_dec_26_ll) == 9 and (apr_dec_26_ll == 0.0).all()

    nea = pd.read_csv(FETCHED / "e1_nea_ec_2024_2025.csv")
    assert len(nea) == 18
    reg17 = nea[nea["regn"] != 0]
    tot = nea[nea["regn"] == 0].iloc[0]
    assert int(reg17["n_ecs"].sum()) == 121 and int(tot["n_ecs"]) == 121
    assert int(reg17["potential_conn_2025"].sum()) == 18665648
    assert int(reg17["served_conn_2025"].sum()) == 17080992
    assert int(reg17["unserved_conn_2025"].sum()) == 1584656
    nea_xc = pd.read_csv(FETCHED / "d2_nea_electrification_crosscheck.csv")
    assert len(nea_xc) == 18
    g_ok = nea_xc.dropna(subset=["apis_2022_elec_pct", "gap_apis_minus_nea_pp"])
    assert len(g_ok) >= 15
    assert ((g_ok["apis_2022_elec_pct"] - g_ok["nea_2025_energization_pct"]).round(2) - g_ok["gap_apis_minus_nea_pp"]).abs().max() <= 0.011

    ph = pd.read_csv(FETCHED / "e1_philhealth_stats_2022_2026.csv")
    assert len(ph) == 5
    assert list(ph["period"]) == ["2022", "2023", "2024", "2025", "2026_1H"]
    assert "claims_months" in ph.columns and "fs_months" in ph.columns and "ifm_expense_php_b" in ph.columns
    r26 = ph.loc[ph["period"] == "2026_1H"].iloc[0]
    assert int(r26["claims_months"]) == 6 and int(r26["fs_months"]) == 3
    r25 = ph.loc[ph["period"] == "2025"].iloc[0]
    assert int(r25["reg_beneficiaries"]) == 108145788
    assert abs(float(r25["benefit_expense_total_php_b"]) - 323.56) <= 0.05
    assert float(r25["nbb_govt_compliance_pct"]) == 91.0
    # Benefit expense exact decomposition: direct + indirect + ifm + yakap + gamot == total
    for _, pr in ph.iterrows():
        s_ben = pr["benefit_direct_php_b"] + pr["benefit_indirect_php_b"] + pr["ifm_expense_php_b"] + pr["yakap_konsulta_expense_php_b"] + pr["gamot_expense_php_b"]
        assert abs(s_ben - pr["benefit_expense_total_php_b"]) <= 0.02, f"Benefit sum mismatch in {pr['period']}: {s_ben} vs {pr['benefit_expense_total_php_b']}"

    ph_aud = pd.read_csv(FETCHED / "d5_philhealth_claims_oop_audit.csv")
    assert len(ph_aud) >= 6
    assert int(ph_aud[["philhealth_value", "comparison_value"]].isna().sum().sum()) == 0
    assert (ph_aud["comparison_value"] == 615.16).any(), "Expected PNHA 2024 OOP (PHP 615.16B) in PhilHealth audit"

    # External fetch status ledger zero-ERR gate
    led = pd.read_csv(FETCHED / "e1_external_fetch_status.csv")
    assert int((led["status"] == "ERR").sum()) == 0
    assert int((led["status"] == "OK").sum()) >= 13
    assert int((led["status"] == "OK_LOCAL").sum()) >= 8

    # Stage 03 validation check_type & ratio hygiene
    val3 = pd.read_csv(FETCHED / "d3_external_benchmark_validation.csv")
    assert "check_type" in val3.columns
    for ctype in ("ours_vs_external", "external_trend"):
        sub = val3[val3["check_type"] == ctype]
        assert len(sub) >= 1 and int(sub["ratio_ours_to_ext"].isna().sum()) == 0

    # Stage 07 Meralco surge columns & monotonicity
    m26 = pd.read_csv(FETCHED / "d7_2026_col_crisis_microsim.csv").iloc[0]
    for col in ("meralco_2026_avg_hike_pct", "meralco_dec2026_hike_pct", "p0_dlf_2026_dec_meralco_shock_pct", "extra_persons_dec_meralco_k"):
        assert col in m26.index and math.isfinite(float(m26[col]))
    assert float(m26["p0_dlf_2026_dec_meralco_shock_pct"]) >= float(m26["p0_dlf_2026_statutory_shock_pct"])

    # Regression guard for 1,000x unit bug in docs/summary.html
    summ = (DOCS / "summary.html").read_text(encoding="ascii")
    assert "333 extra people" not in summ
    assert "333k extra people" in summ or "332.7k extra people" in summ or "333,000 extra people" in summ


def test_crossref_dois_100pct_http200() -> None:
    """Verify 100% of audited Crossref DOIs returned HTTP 200."""
    v = pd.read_csv(FETCHED / "verified_dois.csv")
    assert len(v) >= 40
    assert int((v["status"] == 200).sum()) == len(v)


def test_docs_pure_ascii_and_16_figures() -> None:
    """Verify all 9 HTML pages are strict 7-bit ASCII and all 16 figures are >= 30 KB."""
    htmls = sorted(DOCS.glob("*.html"))
    assert len(htmls) == 9
    assert (DOCS / "summary.html").exists()
    for hp in htmls:
        assert all(b < 128 for b in hp.read_bytes()), f"Non-ASCII byte in {hp.name}"
    pngs = sorted((DOCS / "figures").glob("*.png"))
    assert len(pngs) == 16
    for p in pngs:
        assert p.stat().st_size >= 30 * 1024, f"Figure too small: {p.name}"
    assert (DOCS / ".nojekyll").exists()


def test_report_html_security_and_links() -> None:
    """Verify XSS escaping in _inline_md, zero unrendered .md links, and safe DOM in calculator.html."""
    spec = importlib.util.spec_from_file_location("s09", ROOT / "09_sync_report.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    xss = mod._inline_md('[lbl](https://example.com/"onclick="alert(1))')
    assert '"onclick=' not in xss
    rel = mod._inline_md("See [MANUAL_DATASETS_NEEDED.md](MANUAL_DATASETS_NEEDED.md)")
    assert 'href="manual-datasets.html"' in rel

    for hp in sorted(DOCS.glob("*.html")):
        txt = hp.read_text(encoding="ascii")
        assert not re.findall(r"\[[^\]]+\]\([^)]+\)", txt), f"Unrendered markdown link in {hp.name}"

    calc = (DOCS / "calculator.html").read_text(encoding="ascii")
    assert "innerHTML" not in calc, "calculator.html should use safe DOM nodes instead of innerHTML"
    assert not re.search(r"<option[^>]*>[^<]*<span", calc), "Invalid <span> inside <option> in calculator.html"


def test_dls_io_core_helpers() -> None:
    """Verify sql_ident, sql_path, atomic_path rollback, weighted_quantile, pava_isotonic, and attach_basket_col."""
    assert sql_ident('col"name') == '"col""name"'
    assert sql_path(Path("/tmp/o'brien/data.csv")) == "/tmp/o''brien/data.csv"

    with tempfile.TemporaryDirectory() as td:
        target = Path(td) / "out.txt"
        target.write_text("orig", encoding="utf-8")
        try:
            with atomic_path(target) as tmp:
                tmp.write_text("partial", encoding="utf-8")
                raise RuntimeError("boom")
        except RuntimeError:
            pass
        assert target.read_text(encoding="utf-8") == "orig"
        assert list(Path(td).glob("*.tmp")) == []

    assert math.isclose(weighted_quantile([10.0, 20.0, 30.0], 0.5, [1.0, 1.0, 1.0]), 20.0)
    iso = pava_isotonic([1.0, 3.0, 2.0, 4.0], [1.0, 1.0, 1.0, 1.0], increasing=True)
    assert np.all(np.diff(iso) >= -1e-12)

    basket = pd.DataFrame([{"regn": 13, "urb": 1, "dlf_4_owner_mo": 25000.0}, {"regn": 4, "urb": 1, "dlf_4_owner_mo": 22000.0}])
    df = pd.DataFrame([{"regn_18": 13, "urb": 2, "fsize": 4.0}, {"regn_18": 4, "urb": 1, "fsize": 4.0}])
    vals = attach_basket_col(df, basket, "dlf_4_owner_mo", annualize=False)
    assert np.allclose(vals, [25000.0, 22000.0])


def test_all_python_modules_compile() -> None:
    """Verify every Python module in the repository compiles cleanly."""
    for py in sorted(list(ROOT.glob("*.py")) + list(ROOT.glob("tests/*.py"))):
        py_compile.compile(str(py), doraise=True)


def test_inline_md_bare_urls_and_edge_cases() -> None:
    """Verify bare URL entity boundaries, balanced parens, unclosed code fence flush, and ref section stop."""
    spec = importlib.util.spec_from_file_location("s09_edge", ROOT / "09_sync_report.py")
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # Quoted / bracketed bare URLs must not swallow HTML entity tails
    q1 = mod._inline_md('See "https://example.com/a" and <https://example.com/b>')
    assert 'href="https://example.com/a"' in q1 and "&quot;" in q1
    assert 'href="https://example.com/b"' in q1 and "&lt;" in q1 and "&gt;" in q1
    assert "&quot;</a>" not in q1 and "&gt;</a>" not in q1

    # Query string &amp; must stay intact; balanced parens stay inside href; outer parens stay outside
    q2 = mod._inline_md("(https://example.com/path_(PH)?a=1&b=2);")
    assert 'href="https://example.com/path_(PH)?a=1&amp;b=2"' in q2
    assert q2.endswith(");")

    # Parenthesized Elsevier DOIs & Wikipedia URLs inside Markdown links must not truncate
    q3 = mod._inline_md("[DOI](https://doi.org/10.1016/0304-3878(92)90001-P)")
    assert 'href="https://doi.org/10.1016/0304-3878(92)90001-P"' in q3
    roadmap = (DOCS / "roadmap.html").read_text(encoding="ascii")
    assert 'href="https://doi.org/10.1016/0304-3878(92)90001-P"' in roadmap
    assert 'href="https://doi.org/10.1016/0304-4076(76)90009-9"' in roadmap
    assert '18 PDFs' not in (DOCS / "manual-datasets.html").read_text(encoding="ascii")

    # Unclosed fenced code block at EOF must still flush <pre>
    page = mod._render_md_page("T", "S", "Intro\n```\nx = 1")
    assert "<pre>x = 1</pre>" in page


def test_references_and_calculator_math_invariants() -> None:
    """Verify README/METHODOLOGY reference parity, zero stale LTFRB/Mastrucci labels, and calculator payload."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    meth = (ROOT / "METHODOLOGY.md").read_text(encoding="utf-8")
    r_refs = readme.split("## References\n", 1)[1].strip()
    m_refs = meth.split("## References\n", 1)[1].strip()
    assert r_refs == m_refs, "METHODOLOGY.md References drifted from README.md"

    for fn in ("README.md", "METHODOLOGY.md", "DATA_POLICY.md", "LITERATURE_AND_DATA_ROADMAP.md", "09_sync_report.py"):
        txt = (ROOT / fn).read_text(encoding="utf-8")
        assert "18 LTFRB" not in txt, f"Stale '18 LTFRB' found in {fn}"

    calc = (DOCS / "calculator.html").read_text(encoding="ascii")
    assert "Mastrucci et al. (2021)" in calc and "Mastrucci (2022)" not in calc
    assert '"p3_elec":' in calc and '"p1_food_raw":' in calc
    for dead_key in ("f_unfort_ratio", "raw_food_ratio", "days_5wk", "climate_pct"):
        assert f'"{dead_key}"' not in calc, f"Dead key {dead_key!r} still present in docs/calculator.html"
    assert "Number.isFinite(incVal)" in calc
    assert "!isNaN(incVal)" not in calc


def test_bibliography_strictly_sorted() -> None:
    """Verify bibliography paragraphs in README, METHODOLOGY, index.html, and methodology.html are strictly sorted."""
    def _sort_key(text: str) -> str:
        prefix = re.split(r"\(\d{4}\)", text, maxsplit=1)[0]
        return re.sub(r"\s+", " ", prefix).strip().casefold()

    def _html_paras(fragment: str) -> list[str]:
        raw_ps = re.findall(r"<p\b[^>]*>(.*?)</p>", fragment, re.S)
        return [html.unescape(re.sub(r"<[^>]+>", "", p)).strip() for p in raw_ps if p.strip()]

    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    meth = (ROOT / "METHODOLOGY.md").read_text(encoding="utf-8")
    r_sec = re.split(r"\r?\n## ", readme.split("## References", 1)[1], maxsplit=1)[0].strip()
    m_sec = re.split(r"\r?\n## ", meth.split("## References", 1)[1], maxsplit=1)[0].strip()
    r_paras = [p.strip() for p in re.split(r"\r?\n\s*\r?\n", r_sec) if p.strip()]
    m_paras = [p.strip() for p in re.split(r"\r?\n\s*\r?\n", m_sec) if p.strip()]

    idx_html = (DOCS / "index.html").read_text(encoding="ascii")
    idx_m = re.search(r'<div class="refs">(.*?)</div>', idx_html, re.S)
    assert idx_m, "Could not locate <div class=\"refs\"> in docs/index.html"
    idx_paras = _html_paras(idx_m.group(1))

    meth_html = (DOCS / "methodology.html").read_text(encoding="ascii")
    meth_m = re.search(r'<h2 id="references">References</h2>(.*?)(?:<h2\b|</div></main>)', meth_html, re.S)
    assert meth_m, "Could not locate References section in docs/methodology.html"
    meth_paras = _html_paras(meth_m.group(1))

    for label, paras in (
        ("README.md", r_paras),
        ("METHODOLOGY.md", m_paras),
        ("docs/index.html", idx_paras),
        ("docs/methodology.html", meth_paras),
    ):
        assert len(paras) >= 50, f"{label} has only {len(paras)} references (expected >= 50)"
        keys = [_sort_key(p) for p in paras]
        for i in range(len(keys) - 1):
            assert keys[i] < keys[i + 1], (
                f"{label} bibliography out of order at index {i}: {keys[i]!r} >= {keys[i + 1]!r}"
            )


def test_summary_policy_reconciles_with_index_table2() -> None:
    """Verify docs/summary.html policy rows, baseline-averted framing, wage MVPF wording, and Takeaway 2 match index.html Table 2."""
    summ = (DOCS / "summary.html").read_text(encoding="ascii")
    idx = (DOCS / "index.html").read_text(encoding="ascii")
    pol = pd.read_csv(FETCHED / "d7_policy_counterfactuals.csv")
    mvpf = pd.read_csv(FETCHED / "d7_policy_mvpf_ranking.csv")
    pol_by_k = {str(r["lever_name"]).split(".")[0]: r for _, r in pol.iterrows()}
    mv_by_k = {str(r["lever_name"]).split(".")[0]: r for _, r in mvpf.iterrows()}

    # Table 2 in index.html must exist for comparison
    m_t2 = re.search(r"<caption>Table 2\..*?<tbody>(.*?)</tbody>", idx, re.S)
    assert m_t2, "Could not locate Table 2 tbody in docs/index.html"
    t2_html = m_t2.group(1)

    # Old defective copy must be gone
    assert "All six direct programs above working together" not in summ
    assert "per PHP 1 spent" not in summ

    # All 6 fiscal levers (2-7), Combined (9), Wage hike (8b), and Fortification (1) must reconcile
    for key in ("2", "3", "4", "5", "6", "7", "9", "8b", "1"):
        pr = pol_by_k[key]
        mr = mv_by_k[key]
        p0_after = f"{float(pr['p0_dlf_after_pct']):.2f}%"
        cost_val = float(pr["fiscal_cost_php_b"])
        cost_str = (
            "Employer-paid (excl. public payroll &amp; price pass-through)"
            if key == "8b" or cost_val <= 0.05
            else f"PHP {cost_val:,.1f}B"
        )
        idx_cost = f"PHP {cost_val:,.1f}B"
        assert idx_cost in t2_html, f"Missing {idx_cost} for lever {key} in index.html Table 2"
        assert p0_after in t2_html, f"Missing {p0_after} for lever {key} in index.html Table 2"
        assert cost_str in summ, f"Missing {cost_str} for lever {key} in summary.html"
        if key == "1":
            assert f"{p0_after} (baseline)" in summ
        else:
            assert p0_after in summ, f"Missing {p0_after} for lever {key} in summary.html"

        sv = str(mr["sw_mvpf_gamma1"])
        if key == "1" or sv == "inf":
            assert "SW-MVPF = inf" not in summ
            assert "Modeled diet-cost gap avoided" in summ
        elif key == "8b":
            assert f"~PHP {float(sv):.2f} in family value per PHP 1 of employer/economic cost" in summ
        else:
            assert f"~PHP {float(sv):.2f} in family value per PHP 1 of net public cost" in summ
            assert f"<td>{float(sv):.2f}</td>" in t2_html, f"MVPF mismatch for lever {key} in index.html Table 2"

    # Lever 1 averted framing and counterfactual unfortified shortfall
    pr1 = pol_by_k["1"]
    unfort_p0 = float(pr1["p0_dlf_after_pct"]) - float(pr1["delta_p0_pp"])
    assert "averted; already in baseline" in summ
    assert f"{unfort_p0:.2f}%" in summ

    # Takeaway 2 denominator clarity (NCR vs national) and rounding note
    wa = pd.read_csv(FETCHED / "d6_wage_audit_by_sector_occ.csv")
    ncr_pct = float(wa.query("panel == 'Region' and group_key == 'NCR'").iloc[0]["pct_below_lw_1fte"])
    nat_pct = float(wa.query("group_key == 'All Wage Earners'").iloc[0]["pct_below_lw_1fte"])
    assert f"{ncr_pct:.1f}% of NCR paid workers earn less" in summ
    assert f"nationwide, {nat_pct:.1f}% of paid workers earn below" in summ
    assert "independently rounded from exact values" in summ


def test_summary_clarity_attribution_and_social_meta() -> None:
    """Verify Takeaway 1/5/6 & KPI 1/4 clarity, attribution footer, and OG/Twitter meta tags on summary.html & calculator.html."""
    summ = (DOCS / "summary.html").read_text(encoding="ascii")
    calc = (DOCS / "calculator.html").read_text(encoding="ascii")

    # Item 1: 4 core basics named inline + expandable 10 standards details linking to #apis-dls
    assert "durable shelter, safe water, private sanitation, and electricity" in summ
    assert "<details" in summ
    assert "<summary>all 10 basic home standards</summary>" in summ
    assert 'href="methodology.html#apis-dls"' in summ
    assert "latest available PSA wave" in summ
    assert "(10) climate shock resilience" in summ

    # Item 3c: KPI 1 shock-resilient difference (+PHP 2,537)
    ns = pd.read_csv(FETCHED / "d3_national_pillar_summary.csv").set_index("pillar_key")
    srl_diff = float(ns.loc["srl_4_owner_mo", "national_4pax_mo"]) - float(ns.loc["dlf_4_owner_mo", "national_4pax_mo"])
    assert f"+PHP {srl_diff:,.0f}" in summ
    assert "typhoon recovery, health-shock reserve &amp; emergency savings" in summ

    # Item 2: Projected label reason + total/inflation/statutory headcounts
    lad = pd.read_csv(FETCHED / "d4_living_standards_ladder.csv")
    pop_k = float(lad[(lad["year"] == 2025) & (lad["metric"] == "PCINC")].iloc[0]["pop_m_total"]) * 1000.0
    m26 = pd.read_csv(FETCHED / "d7_2026_col_crisis_microsim.csv").iloc[0]
    tot_pp = float(m26["delta_p0_statutory_vs_base_pp"])
    infl_pp = float(m26["delta_p0_hh_specific_pp"])
    tot_m = tot_pp / 100.0 * pop_k / 1000.0
    infl_m = infl_pp / 100.0 * pop_k / 1000.0
    stat_k = float(m26["extra_persons_statutory_shock_k"])
    assert "2026 FIES unreleased" in summ
    assert "2026 FIES microdata is not yet released" in summ
    assert f"+{tot_pp:.1f} pp (~{tot_m:.1f}M more people)" in summ
    assert f"+{infl_pp:.1f} pp (~{infl_m:.1f}M)" in summ
    assert f"{stat_k:,.0f}k extra people" in summ

    # Item 3a & 3b: Fragility denominators + women's unpaid-caregiving quantification
    hph = pd.read_csv(FETCHED / "d5_housing_burden_and_4ph.csv").query("regn == 0 and decile == 0").iloc[0]
    tod = pd.read_csv(FETCHED / "d6_time_overwork_dignity.csv").set_index("group").loc["National"]
    assert f"+{hph['imputed_rent_illusion_dlf_pp']:.1f} percentage points" in summ
    assert f"from {hph['p0_dlf_full_inc_pct']:.1f}% to {hph['p0_dlf_cash_inc_pct']:.1f}%" in summ
    assert f"{hph['renter_rim_shelter_poor_pct']:.1f}% of renters are left with too little cash" in summ
    assert "residual-income shelter poverty" in summ
    assert f"{tod['pct_female_time_poor']:.1f}% of women time-poor vs. {tod['pct_male_time_poor']:.1f}% of men" in summ
    assert f"+{tod['hidden_indiv_limtip_gap_pp']:.1f} pp" in summ
    assert f"({tod['pct_below_indiv_limtip_dlf']:.1f}%)" in summ

    # Item 4: Attribution, GitHub repo link, and PSA complementarity framing
    assert "About / Cite &amp; Verify:" in summ
    assert "https://github.com/KingSSIBAL/ph-dignified-living" in summ
    assert "complements the official PSA survival poverty line" in summ

    # Item 5: Complete OG / Twitter metadata with absolute GitHub Pages URLs
    base = "https://kingssibal.github.io/ph-dignified-living"
    for html_txt, slug in ((summ, "summary.html"), (calc, "calculator.html")):
        for tag in (
            'property="og:title"',
            'property="og:description"',
            f'property="og:url" content="{base}/{slug}"',
            f'property="og:image" content="{base}/figures/',
            'name="twitter:card" content="summary_large_image"',
        ):
            assert tag in html_txt, f"Missing {tag} in {slug}"


def test_p0_p1_p2_sitewide_a11y_meta_and_encoding() -> None:
    """Verify UTF-8 meta (with strict ASCII bytes), scope=col, captions, nav/skip links, and social/footer parity."""
    htmls = sorted(DOCS.glob("*.html"))
    assert len(htmls) == 9
    for hp in htmls:
        txt = hp.read_text(encoding="ascii")
        assert '<meta charset="utf-8">' in txt, f"Missing utf-8 meta in {hp.name}"
        assert '<meta charset="ascii">' not in txt, f"Stale ascii meta in {hp.name}"
        assert '<link rel="icon" type="image/svg+xml"' in txt, f"Missing inline SVG favicon in {hp.name}"
        assert 'id="main-content" tabindex="-1"' in txt, f"Missing tabindex=\"-1\" on #main-content in {hp.name}"
        assert "break-after:avoid" in txt, f"Missing print break-after:avoid in {hp.name}"
        assert ".table-wrap { overflow:visible; }" in txt, f"Missing print .table-wrap overflow:visible in {hp.name}"
        assert ".btn-cta { display:inline-block; background:#0f766e;" in txt, f"Missing WCAG AA .btn-cta background in {hp.name}"
        assert ".btn-cta:hover { background:#115e59; }" in txt, f"Missing darkened .btn-cta:hover background in {hp.name}"
        assert "--blue:#0369a1;" in txt, f"Missing WCAG AA --blue:#0369a1 in {hp.name}"
        assert "a { color:var(--blue); text-decoration:none; overflow-wrap:anywhere; }" in txt, (
            f"Missing overflow-wrap:anywhere on links in {hp.name}"
        )
        assert "outline:3px solid #0284c7;" in txt, f"Missing high-contrast .skip-link:focus outline in {hp.name}"
        assert "outline:2px solid #38bdf8;" not in txt, f"Low-contrast .skip-link:focus outline still present in {hp.name}"
        bare_th = re.findall(r'<th\b(?![^>]*scope="col")[^>]*>', txt)
        assert not bare_th, f"Bare <th> without scope=\"col\" in {hp.name}: {bare_th[:3]}"
        nav_m = re.search(r'<nav\b[^>]*aria-label="Primary"[^>]*>(.*?)</nav>', txt, re.S)
        assert nav_m, f"Missing primary nav in {hp.name}"
        assert nav_m.group(1).count('aria-current="page"') == 1, (
            f"Expected exactly 1 aria-current=\"page\" in primary nav of {hp.name}"
        )
        assert re.search(rf'<a\b[^>]*href="{re.escape(hp.name)}"[^>]*aria-current="page"', nav_m.group(1)), (
            f"Active nav link aria-current=\"page\" missing for {hp.name}"
        )

    core_pages = ("index.html", "summary.html", "calculator.html", "methodology.html", "data-policy.html")
    for name in core_pages:
        txt = (DOCS / name).read_text(encoding="ascii")
        assert re.search(r'<nav\b[^>]*aria-label="Primary"', txt), f"Missing primary nav in {name}"
        assert 'href="#main-content"' in txt and 'id="main-content"' in txt, f"Missing skip link/target in {name}"
        for needle in (
            '<meta name="description"',
            '<link rel="canonical"',
            'property="og:type"',
            'property="og:title"',
            'property="og:description"',
            'property="og:url"',
            'name="twitter:card" content="summary_large_image"',
            'name="twitter:title"',
            'name="twitter:description"',
            'name="twitter:image"',
            "Updated 2026-12-25",
            "About / Cite &amp; Verify:",
            "https://github.com/KingSSIBAL/ph-dignified-living",
            "MIT",
            "CC-BY-4.0",
        ):
            assert needle in txt, f"Missing {needle!r} in {name}"
        assert re.search(r'property="og:image" content="https://', txt), f"Non-absolute og:image in {name}"

    summ_a11y = (DOCS / "summary.html").read_text(encoding="ascii")
    assert ".btn-ghost { display:inline-block; border:1px solid #0f766e; color:#0f766e !important;" in summ_a11y, (
        "Missing WCAG AA #0f766e on .btn-ghost in summary.html"
    )
    calc = (DOCS / "calculator.html").read_text(encoding="ascii")
    assert ".field select, .field input[type=number] { width:100%; padding:0.45rem 0.6rem; border:1px solid #64748b;" in calc, (
        "Missing WCAG 1.4.11 #64748b border on calculator inputs/selects"
    )
    assert ".presets button { padding:0.3rem 0.55rem; font-size:0.75rem; border:1px solid #64748b;" in calc, (
        "Missing WCAG 1.4.11 #64748b border on calculator preset buttons"
    )
    for tid in ("tbl_pillars", "tbl_tax"):
        assert re.search(rf'<table[^>]*id="{tid}"[^>]*>\s*<caption>.*?</caption>', calc, re.S), (
            f"Missing <caption> on #{tid} in calculator.html"
        )
    for overflow_page in ("data-policy.html", "manual-datasets.html", "bugs.html"):
        op_txt = (DOCS / overflow_page).read_text(encoding="ascii")
        assert "overflow-wrap:anywhere" in op_txt, f"Missing overflow-wrap:anywhere in {overflow_page}"
        assert "pre code { overflow-wrap:normal; word-break:normal; }" in op_txt, f"Missing pre code reset in {overflow_page}"

    dp = (DOCS / "data-policy.html").read_text(encoding="ascii")
    assert re.search(r"<caption>.*e1_external_fetch_status\.csv.*</caption>", dp, re.S), (
        "Missing ledger table <caption> in data-policy.html"
    )


def test_p0_p1_p2_page_content_and_leak_hygiene() -> None:
    """Verify content fixes across summary, index, methodology, data-policy, fragment anchors, and zero local path leaks."""
    summ = (DOCS / "summary.html").read_text(encoding="ascii")
    assert summ.count("@media print") == 1, f"Expected 1 @media print block in summary.html, got {summ.count('@media print')}"
    summ_no_print = re.sub(r"@media\s+print\s*\{.*?\}\s*\}", "", summ, flags=re.S)
    assert summ_no_print.count(".s-note {") == 1, "Duplicate .s-note CSS in summary.html"
    assert summ_no_print.count(".cite-note {") == 1, "Duplicate .cite-note CSS in summary.html"
    assert summ_no_print.count(".skip-link {") == 1, "Duplicate .skip-link CSS in summary.html"
    assert "CV 177%" not in summ
    assert "projected in 2026" not in summ
    assert "Projected Shortfall in 2026" not in summ
    assert "Kaitz job-loss risk" not in summ
    for needle in (
        "constant-income",
        "42.6% in 2026 constant-income stress test",
        "2026 Stress-Test Shortfall",
        "gamma = 1",
        "PHP 1,500",
        "PHP 4,500",
        "non-catastrophic",
        "25.4%",
        "61.9%",
        "44.2%",
        "fortified diet and owner-equivalent housing baseline",
        "Ilocos Norte",
        "95% CI",
        "very wide margin of error",
        "income-equivalent extra cost",
        "modeled job-loss risk",
        "gross employer payroll bill",
        "beforeprint",
    ):
        assert needle in summ, f"Missing {needle!r} in summary.html"

    idx = (DOCS / "index.html").read_text(encoding="ascii")
    for needle in ("Gross LW/d (26.08d)", "without fortification", "391.72B", "-5.75 pp", "200kWh"):
        assert needle in idx, f"Missing {needle!r} in index.html"

    meth = (DOCS / "methodology.html").read_text(encoding="ascii")
    for needle in (
        'id="apis-dls"',
        'id="limtip-time-poverty"',
        "9.4%",
        "3.7%",
        "40.08%",
        "Ilkkaracan",
        "Zacharias",
        "4 core basics",
        "constant-income",
        "+PHP 2,537",
        "IMPUTED_RENT",
        "BIMPUTED_RENT",
        "+6.81 pp",
        "Goods and Services Required",
        "SW-MVPF",
        "0.871",
        "1.000",
        "Ybarra",
        "Carraro",
        "Mont, D.",
        "UNICEF Philippines",
        "Amendola, N.",
        "Deaton, A., &amp; Dupriez",
        "Oxfam Pilipinas",
        "National Time Transfer Accounts",
        "Lechene, Pendakur",
    ):
        assert needle in meth, f"Missing {needle!r} in methodology.html"

    # License scope includes derived CSVs in data/fetched/ under CC-BY-4.0
    lic_txt = (ROOT / "LICENSE").read_text(encoding="utf-8")
    lic_html = (DOCS / "license.html").read_text(encoding="ascii")
    for txt_l in (lic_txt, lic_html):
        assert "CC-BY-4.0" in txt_l and "data/fetched/" in txt_l

    # Every methodology.html#fragment link in summary.html must resolve to a real id
    meth_ids = set(re.findall(r'\bid="([^"]+)"', meth))
    frags = sorted(set(re.findall(r'href="methodology\.html#([^"]+)"', summ)))
    assert frags, "Expected at least one methodology.html#fragment link in summary.html"
    for frag in frags:
        assert frag in meth_ids, f"Broken anchor methodology.html#{frag} referenced from summary.html"

    dp = (DOCS / "data-policy.html").read_text(encoding="ascii")
    for needle in ("RA 10173", "12.74", "12.75", "CC-BY-4.0"):
        assert needle in dp, f"Missing {needle!r} in data-policy.html"

    # Zero local Windows workspace path leaks across generator scripts, markdown docs, and published HTMLs
    for path in sorted(ROOT.glob("*.py")) + sorted(ROOT.glob("*.md")) + sorted(DOCS.glob("*.html")):
        txt = path.read_text(encoding="utf-8")
        assert "d:\\depdev" not in txt.lower(), f"Local path leak (D:\\Depdev) in {path.name}"


def test_calculator_p0_p2_guards_and_js_syntax() -> None:
    """Verify calculator.html labels, a11y, 2026 statutory guard, zero-HH guard, JS syntax, and hMult scaling."""
    calc = (DOCS / "calculator.html").read_text(encoding="ascii")
    assert "DEPDev PHP 20k/mo" not in calc
    for needle in (
        "@26.08d",
        "2025-2026",
        "Lever 2",
        'aria-live="polite"',
        "<fieldset",
        "<legend",
        "chk_stat26",
        "statEl.disabled = !isYr26;",
        "isYr26 && statEl.checked",
        "rawTot === 0",
        'id="zero_hh_warn"',
        "minmax(0,1fr)",
        ".calc-grid > *, .panel { min-width:0; }",
        "@media print { .calc-grid { grid-template-columns:1fr; } }",
    ):
        assert needle in calc, f"Missing {needle!r} in calculator.html"
    assert not re.search(r"<h3\b", calc), "Unexpected <h3> heading skip in calculator.html"

    # Syntax-check inline <script> via node --check
    m_js = re.search(r"<script\b[^>]*>(.*?)</script>", calc, re.S)
    assert m_js, "Could not locate <script> block in calculator.html"
    with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tf:
        tf.write(m_js.group(1))
        tmp_js = Path(tf.name)
    try:
        subprocess.run(["node", "--check", str(tmp_js)], check=True, capture_output=True, text=True)
    finally:
        tmp_js.unlink(missing_ok=True)

    # Extract and evaluate the exact hMult expression from calculator.html
    m_hm = re.search(r"(const nNonSr = .*?;)\s*(const hMult = .*?;)", m_js.group(1), re.S)
    assert m_hm, "Could not locate nNonSr / hMult expression in calculator.html"
    expr_js = (
        "function evalH(am, af, sr, c0, c6, tn, nTot) {\n"
        f"  {m_hm.group(1)}\n"
        f"  {m_hm.group(2)}\n"
        "  return hMult;\n"
        "}\n"
        "const cases = [\n"
        "  [0,0,2,0,0,0], [0,0,2,1,1,0], [1,1,0,1,1,0], [0,0,1,1,1,0], [1,0,1,1,1,0]\n"
        "];\n"
        "const baseOut = {};\n"
        "baseOut.sr2_only = evalH(0,0,2,0,0,0,2);\n"
        "baseOut.sr2_kid2 = evalH(0,0,2,1,1,0,4);\n"
        "baseOut.std_4    = evalH(1,1,0,1,1,0,4);\n"
        "baseOut.sr1_k2   = evalH(0,0,1,1,1,0,3);\n"
        "baseOut.sr1_a1k2 = evalH(1,0,1,1,1,0,4);\n"
        "baseOut.mono_ok = [[0,0,1,1,1,0], [1,1,0,1,1,0]].every(b => {\n"
        "  const bSum = b.reduce((a,c)=>a+c, 0);\n"
        "  const bVal = evalH(...b, bSum);\n"
        "  return [0,1,2,3,4,5].every(i => {\n"
        "    const n = b.slice(); n[i] += 1;\n"
        "    return evalH(...n, bSum + 1) > bVal;\n"
        "  });\n"
        "});\n"
        "console.log(JSON.stringify(baseOut));"
    )
    res = subprocess.run(["node", "-e", expr_js], check=True, capture_output=True, text=True)
    vals = json.loads(res.stdout)
    assert math.isclose(vals["sr2_only"], 2.10, rel_tol=1e-9)
    assert math.isclose(vals["sr2_kid2"], 2.10 + (2.0 / 4.0) ** 0.70, rel_tol=1e-9)
    assert vals["sr2_kid2"] > vals["sr2_only"], "hMult must scale up when sr > 0 and children > 0"
    assert vals["sr1_a1k2"] > vals["sr1_k2"], "Adding a working-age adult to senior+child HH must increase hMult"
    assert vals["mono_ok"] is True, "hMult must be strictly monotonic when adding any member"
    assert math.isclose(vals["std_4"], 1.0, rel_tol=1e-9)

    # Extract payload D and exact p1 food pricing lines to verify diet="unfort" behavior
    m_d = re.search(r"(const D = \{.*?\};)", m_js.group(1), re.S)
    m_p1 = re.search(r"(const ame = .*?;)\s*(const p1Base = .*?;)\s*(const p1 = .*?;)", m_js.group(1), re.S)
    assert m_d and m_p1, "Could not locate D payload or p1 food pricing block in calculator.html"
    food_js = (
        f"{m_d.group(1)}\n"
        "function evalP1(key, diet, am, af, sr, c0, c6, tn, infl=1.0) {\n"
        "  const s = D.strata[key];\n"
        f"  {m_p1.group(1)}\n"
        f"  {m_p1.group(2)}\n"
        f"  {m_p1.group(3)}\n"
        "  return { p1, p1_food_fort: s.p1_food_fort, p1_food_unfort: s.p1_food_unfort };\n"
        "}\n"
        "console.log(JSON.stringify({\n"
        "  fam4_fort:   evalP1('13_1', 'fort',   1,1,0,1,1,0),\n"
        "  fam4_unfort: evalP1('13_1', 'unfort', 1,1,0,1,1,0),\n"
        "  sm_fort:     evalP1('13_1', 'fort',   1,0,0,0,0,0),\n"
        "  sm_unfort:   evalP1('13_1', 'unfort', 1,0,0,0,0,0),\n"
        "  sr2_fort:    evalP1('13_1', 'fort',   0,0,2,0,0,0),\n"
        "  sr2_unfort:  evalP1('13_1', 'unfort', 0,0,2,0,0,0),\n"
        "}));"
    )
    fres = subprocess.run(["node", "-e", food_js], check=True, capture_output=True, text=True)
    fv = json.loads(fres.stdout)
    assert math.isclose(fv["fam4_fort"]["p1"], fv["fam4_fort"]["p1_food_fort"], abs_tol=1e-6)
    assert math.isclose(fv["fam4_unfort"]["p1"], fv["fam4_unfort"]["p1_food_unfort"], abs_tol=1e-6)
    exp_ratio = fv["fam4_unfort"]["p1_food_unfort"] / fv["fam4_fort"]["p1_food_fort"]
    assert exp_ratio > 1.25
    assert math.isclose(fv["sm_unfort"]["p1"] / fv["sm_fort"]["p1"], exp_ratio, rel_tol=1e-6)
    assert math.isclose(fv["sr2_unfort"]["p1"] / fv["sr2_fort"]["p1"], exp_ratio, rel_tol=1e-6)


