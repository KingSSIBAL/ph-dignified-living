"""Stage 1 local agency parsers: Meralco rates (2022-2026), NEA 121-EC reports (2024-2025), and PhilHealth Stats & Charts (2022-2026 1H)."""
from __future__ import annotations

import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from dls_io import atomic_to_csv


def _find_local(manual_dir: Path, depdev_dir: Path, filename: str) -> Path | None:
    for base in (manual_dir, depdev_dir):
        cand = base / filename
        if cand.exists() and cand.stat().st_size > 0:
            return cand
    return None


def _clean_int(raw: str) -> int:
    return int(re.sub(r"[^0-9]", "", raw))


def _clean_float(raw: str) -> float:
    return float(re.sub(r"[^0-9.\-]", "", raw))


def _collapse_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


# =============================================================================
# 1. Meralco Monthly Residential Rates (2022-2026, 60 months / 180 parsed PDFs)
# =============================================================================
def build_meralco_rates(depdev_dir: Path, manual_dir: Path, out_dir: Path) -> dict | None:
    """Ingest scraped Meralco monthly residential summary CSV (read-only) into canonical e1 CSV."""
    candidates = [
        out_dir.parent / "external_cache" / "meralco_rates_2022_2026" / "parsed" / "meralco_monthly_residential_summary_2022_2026.csv",
        out_dir / "meralco_rates_2022_2026" / "meralco_monthly_residential_summary_2022_2026.csv",
        manual_dir / "meralco_rates_2025_2026.csv",
    ]
    src = next((c for c in candidates if c.exists() and c.stat().st_size > 0), None)
    if src is None:
        return None

    df = pd.read_csv(src)
    if not {"year", "month", "year_month", "eff_rate_200kwh_php_kwh"} <= set(df.columns):
        warnings.warn(f"[01] Skipping {src.name}: missing required Meralco columns")
        return None
    df = df.sort_values(["year", "month"]).reset_index(drop=True)

    def _col(name: str) -> pd.Series:
        return pd.to_numeric(df[name], errors="coerce") if name in df.columns else pd.Series(np.nan, index=df.index)

    # Exact 150 kWh non-lifeline bill (linear interpolation across flat 0-200 kWh distribution tier)
    b100 = _col("bill_nonlifeline_100kwh_php")
    b200 = _col("bill_200kwh_php")
    bill_150_nl = np.where(b100.notna() & b200.notna(), (b100 + b200) / 2.0, np.nan)
    eff_150_nl = np.where(np.isfinite(bill_150_nl), bill_150_nl / 150.0, np.nan)

    out = pd.DataFrame({
        "year": df["year"].astype(int),
        "month": df["month"].astype(int),
        "year_month": df["year_month"].astype(str),
        "generation_charge_php_kwh": _col("generation_charge_php_kwh").round(4),
        "ipp_share_pct": _col("ipp_share_pct").round(1),
        "psa_share_pct": _col("psa_share_pct").round(1),
        "wesm_share_pct": _col("wesm_share_pct").round(1),
        "transmission_php_kwh": _col("transmission_php_kwh").round(4),
        "system_loss_php_kwh": _col("system_loss_php_kwh").round(4),
        "dist_0_200_php_kwh": _col("dist_0_200_php_kwh").round(4),
        "bill_lifeline_50kwh_php": _col("bill_lifeline_50kwh_php").round(2),
        "bill_lifeline_100kwh_php": _col("bill_lifeline_100kwh_php").round(2),
        "eff_rate_lifeline_100kwh_php_kwh": _col("eff_rate_lifeline_100kwh_php_kwh").round(4),
        "bill_nonlifeline_100kwh_php": b100.round(2),
        "bill_150kwh_nl_php": np.round(bill_150_nl, 2),
        "eff_rate_150kwh_nl_php_kwh": np.round(eff_150_nl, 4),
        "bill_200kwh_php": b200.round(2),
        "eff_rate_200kwh_php_kwh": _col("eff_rate_200kwh_php_kwh").round(4),
        "bill_300kwh_php": _col("bill_300kwh_php").round(2),
        "bill_500kwh_php": _col("bill_500kwh_php").round(2),
        "eff_rate_500kwh_php_kwh": _col("eff_rate_500kwh_php_kwh").round(4),
    })

    # Compute YoY % change on 200 kWh effective rate using exact year_month shift
    rmap = dict(zip(out["year_month"], out["eff_rate_200kwh_php_kwh"]))
    yoy = []
    for _, r in out.iterrows():
        prev_ym = f"{int(r['year']) - 1:04d}-{int(r['month']):02d}"
        pv = rmap.get(prev_ym)
        cv = r["eff_rate_200kwh_php_kwh"]
        if pv is not None and pd.notna(pv) and pv > 0 and pd.notna(cv):
            yoy.append(round((float(cv) / float(pv) - 1.0) * 100.0, 2))
        else:
            yoy.append(np.nan)
    out["yoy_200kwh_pct"] = yoy

    atomic_to_csv(out, out_dir / "e1_meralco_rates_2022_2026.csv", index=False)

    parts = [f"{len(out)} mos ({out['year_month'].iloc[0]}..{out['year_month'].iloc[-1]})"]
    m25_sub = out.loc[out["year"] == 2025]
    m26_sub = out.loc[out["year"] == 2026]
    if not m25_sub.empty:
        m25_150 = float(m25_sub["eff_rate_150kwh_nl_php_kwh"].mean())
        m25_200 = float(m25_sub["eff_rate_200kwh_php_kwh"].mean())
        parts.append(f"2025 150kWh avg PHP {m25_150:.2f}/kWh (200kWh {m25_200:.2f})")
        if not m26_sub.empty and m25_200 > 0:
            m26_200 = float(m26_sub["eff_rate_200kwh_php_kwh"].mean())
            parts.append(f"2026 avg PHP {m26_200:.2f} (+{(m26_200/m25_200-1)*100:.2f}% vs 2025 avg)")
            d26_sub = out.loc[out["year_month"] == "2026-12"]
            if not d26_sub.empty:
                d26 = d26_sub.iloc[0]
                d26_200 = float(d26["eff_rate_200kwh_php_kwh"])
                d26_gc = float(d26["generation_charge_php_kwh"])
                parts.append(f"Dec 2026 PHP {d26_200:.2f} (+{(d26_200/m25_200-1)*100:.2f}% vs 2025 avg, GC {d26_gc:.4f})")
    apr26_ll = out.loc[(out["year"] == 2026) & (out["month"] >= 4), "bill_lifeline_50kwh_php"]
    if len(apr26_ll) == 9 and (apr26_ll == 0.0).all():
        parts.append("Apr-Dec 2026 0-50kWh lifeline=PHP 0")

    return {
        "dataset_id": "meralco_rates",
        "status": "OK_LOCAL",
        "rows": len(out),
        "url": "https://www.meralco.com.ph/governance/regulatory/rates-archive",
        "local_file": "e1_meralco_rates_2022_2026.csv",
        "note": "; ".join(parts),
    }


# =============================================================================
# 2. NEA 2024 & 2025 Annual Reports (121 Electric Cooperatives)
# =============================================================================
# Verified verbatim from 2025 NEA Annual Report-Final.pdf pp. 58-61 (Status of Energization as of Dec 31, 2025)
# Format: (regn, region_short, island_group, n_ecs, mun_cities, brgy_pot, brgy_en, brgy_un, conn_pot, conn_srv, conn_uns, en_pct, sys_rate, pwr_rate, rate_scope)
_NEA_2025_REGIONS = [
    (1,  "Ilocos",         "Luzon",    6,  116, 3030, 3030, 0, 1315897, 1299285,  16612, 98.74,  9.42, 6.23, "island_group_caption"),
    (2,  "Cagayan Valley", "Luzon",    7,   96, 2370, 2370, 0, 1069192, 1036160,  33032, 96.91,  9.42, 6.23, "island_group_caption"),
    (14, "CAR",            "Luzon",    5,   73, 1113, 1113, 0,  505295,  486552,  18743, 96.29,  9.42, 6.23, "island_group_caption"),
    (3,  "Central Luzon",  "Luzon",   14,  100, 2235, 2235, 0, 1979011, 1951756,  27255, 98.62,  9.42, 6.23, "island_group_caption"),
    (4,  "CALABARZON",     "Luzon",    5,   71, 1943, 1943, 0, 1037212,  995856,  41356, 96.01,  9.42, 6.23, "island_group_caption"),
    (17, "MIMAROPA",       "Luzon",    8,   72, 1459, 1459, 0,  908536,  806203, 102333, 88.74, 13.72, 9.58, "exact_region_caption"),
    (5,  "Bicol",          "Luzon",   11,  111, 3389, 3389, 0, 1509384, 1398980, 110404, 92.69,  9.42, 6.23, "island_group_caption"),
    (6,  "W. Visayas",     "Visayas",  7,  100, 3209, 3209, 0, 1239201, 1193021,  46180, 96.27, 11.38, 7.64, "island_group_caption"),
    (18, "NIR",            "Visayas",  6,   63, 1353, 1353, 0, 1289067, 1132973, 156094, 87.89, 11.38, 7.64, "island_group_caption"),
    (7,  "C. Visayas",     "Visayas",  7,   90, 2022, 2022, 0, 1040093, 1013205,  26888, 97.41, 11.38, 7.64, "island_group_caption"),
    (8,  "E. Visayas",     "Visayas", 11,  142, 4350, 4350, 0, 1234648, 1170066,  64582, 94.77, 11.38, 7.64, "island_group_caption"),
    (9,  "Zamboanga",      "Mindanao", 6,   90, 2259, 2259, 0, 1096521,  839861, 256660, 76.59, 10.16, 6.81, "island_group_caption"),
    (10, "N. Mindanao",    "Mindanao", 8,   85, 1843, 1843, 0, 1013209,  942055,  71154, 92.98, 10.16, 6.81, "island_group_caption"),
    (11, "Davao",          "Mindanao", 3,   44,  896,  896, 0,  815800,  696585, 119215, 85.39, 10.16, 6.81, "island_group_caption"),
    (12, "SOCCSKSARGEN",   "Mindanao", 5,   63, 1233, 1233, 0, 1243948, 1064359, 179589, 85.56, 10.16, 6.81, "island_group_caption"),
    (19, "BARMM",          "Mindanao", 5,   96, 2060, 2056, 4,  568066,  263150, 304916, 46.32,  8.17, 5.51, "exact_region_caption"),
    (16, "Caraga",         "Mindanao", 7,   73, 1312, 1312, 0,  800568,  790925,   9643, 98.80, 10.16, 6.81, "island_group_caption"),
]


def build_nea_ec_reports(depdev_dir: Path, manual_dir: Path, out_dir: Path) -> dict | None:
    """Verify key text anchors in NEA 2024/2025 Annual Report PDFs and emit canonical 121-EC regional CSV."""
    p25 = _find_local(manual_dir, depdev_dir, "2025 NEA Annual Report-Final.pdf")
    if p25 is None:
        return None
    p24 = _find_local(manual_dir, depdev_dir, "NEA 2024 Annual Report.pdf")

    import pypdf
    r25 = pypdf.PdfReader(str(p25))
    t25 = "\n".join((pg.extract_text() or "") for pg in r25.pages)
    for tok in ("17,080,992", "32,569", "327,308"):
        if tok not in t25:
            raise ValueError(f"NEA 2025 PDF anchor missing: {tok}")
    if p24 is not None:
        r24 = pypdf.PdfReader(str(p24))
        t24 = "\n".join((pg.extract_text() or "") for pg in r24.pages)
        for tok in ("334,130", "32,397", "16.43"):
            if tok not in t24:
                warnings.warn(f"[01] NEA 2024 PDF anchor missing: {tok}")

    # Hard sum-consistency assertions on verified pp. 58-61 totals
    tot_ecs = sum(r[3] for r in _NEA_2025_REGIONS)
    tot_mun = sum(r[4] for r in _NEA_2025_REGIONS)
    tot_bp = sum(r[5] for r in _NEA_2025_REGIONS)
    tot_be = sum(r[6] for r in _NEA_2025_REGIONS)
    tot_bu = sum(r[7] for r in _NEA_2025_REGIONS)
    tot_cp = sum(r[8] for r in _NEA_2025_REGIONS)
    tot_cs = sum(r[9] for r in _NEA_2025_REGIONS)
    tot_cu = sum(r[10] for r in _NEA_2025_REGIONS)

    assert tot_ecs == 121, f"Expected 121 ECs, got {tot_ecs}"
    assert tot_mun == 1485, f"Expected 1485 mun/cities, got {tot_mun}"
    assert tot_bp == 36076 and tot_be == 36072 and tot_bu == 4
    assert tot_cp == 18665648, f"Expected 18,665,648 potential, got {tot_cp}"
    assert tot_cs == 17080992, f"Expected 17,080,992 served, got {tot_cs}"
    assert tot_cu == 1584656, f"Expected 1,584,656 unserved, got {tot_cu}"
    for r in _NEA_2025_REGIONS:
        assert r[8] == r[9] + r[10], f"Connection mismatch in {r[1]}"

    rows = []
    for (rg, nm, isl, necs, mun, bp, be, bu, cp, cs, cu, epct, sys_r, pwr_r, rscope) in _NEA_2025_REGIONS:
        rows.append({
            "regn": rg,
            "region_short": nm,
            "island_group": isl,
            "n_ecs": necs,
            "mun_cities": mun,
            "brgy_potential": bp,
            "brgy_energized": be,
            "brgy_unenergized": bu,
            "potential_conn_2025": cp,
            "served_conn_2025": cs,
            "unserved_conn_2025": cu,
            "energization_pct_2025": epct,
            "island_or_exact_sys_rate_dec2025": sys_r,
            "island_or_exact_pwr_rate_dec2025": pwr_r,
            "rate_scope": rscope,
            "est_allin_vat_uc_php_kwh": round(sys_r * 1.114 + 0.37, 2),
            "nat_res_implied_rate_2025": 10.10,
            "nat_sys_rate_dec2024": 10.64,
            "nat_sales_gwh_2025": 32569,
            "nat_rev_php_m_2025": 327308,
        })

    rows.append({
        "regn": 0,
        "region_short": "Philippines (121 ECs)",
        "island_group": "National",
        "n_ecs": tot_ecs,
        "mun_cities": tot_mun,
        "brgy_potential": tot_bp,
        "brgy_energized": tot_be,
        "brgy_unenergized": tot_bu,
        "potential_conn_2025": tot_cp,
        "served_conn_2025": tot_cs,
        "unserved_conn_2025": tot_cu,
        "energization_pct_2025": 91.51,
        "island_or_exact_sys_rate_dec2025": 10.03,
        "island_or_exact_pwr_rate_dec2025": 6.72,
        "rate_scope": "national_caption",
        "est_allin_vat_uc_php_kwh": round(10.03 * 1.114 + 0.37, 2),
        "nat_res_implied_rate_2025": 10.10,
        "nat_sys_rate_dec2024": 10.64,
        "nat_sales_gwh_2025": 32569,
        "nat_rev_php_m_2025": 327308,
    })

    out = pd.DataFrame(rows)
    atomic_to_csv(out, out_dir / "e1_nea_ec_2024_2025.csv", index=False)

    n_pdfs = 2 if p24 is not None else 1
    return {
        "dataset_id": "nea_ec_reports",
        "status": "OK_LOCAL",
        "rows": len(out),
        "url": "https://www.nea.gov.ph/",
        "local_file": "e1_nea_ec_2024_2025.csv",
        "note": (
            f"Verified {n_pdfs} NEA Annual Report PDF(s) (121 ECs, excl. private DUs): "
            "17,080,992/18,665,648 served (91.51%; 1,584,656 unserved); "
            "BARMM 46.32%, Zamboanga 76.59%; Dec 2025 sys rate PHP 10.03/kWh (2024: 10.64), "
            "res implied 10.10 pre-VAT (~11.62 incl. ~11.4% eff. VAT + 0.37 UC/FiT-All); sales 31,636->32,569 GWh"
        ),
    }


# =============================================================================
# 3. PhilHealth Stats & Charts (2022 - 2026 1st Semester, 5 PDFs)
# =============================================================================
def _grab_amount(text: str, pattern: str, label: str, required: bool = True) -> float:
    m = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
    if not m:
        if required:
            raise ValueError(f"PhilHealth regex failed for {label}: {pattern}")
        return np.nan
    return _clean_float(m.group(1))


def _grab_int(text: str, pattern: str, label: str, required: bool = True) -> int | float:
    m = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
    if not m:
        if required:
            raise ValueError(f"PhilHealth regex failed for {label}: {pattern}")
        return np.nan
    return _clean_int(m.group(1))


def _parse_single_snc(period: str, pdf_path: Path, cfg: dict) -> dict:
    import pypdf

    reader = pypdf.PdfReader(str(pdf_path))
    pages_txt = [(pg.extract_text() or "") for pg in reader.pages]

    def _p(idx1: int) -> str:
        if idx1 < 1 or idx1 > len(pages_txt):
            raise IndexError(f"PhilHealth {period} page {idx1} out of range (1..{len(pages_txt)})")
        return pages_txt[idx1 - 1]

    t_ben = _p(cfg["p_ben"])
    t_prem = _p(cfg["p_prem"])
    t_clm = _p(cfg["p_clm"])
    t_bexp = _p(cfg["p_bexp"])
    t_all = "\n".join(pages_txt)

    # Projected population
    proj_pop = cfg.get("proj_pop_override")
    if proj_pop is None:
        m_pop = re.search(r"Projected Population is\s*([\d,]+)", t_ben, re.IGNORECASE)
        if m_pop:
            proj_pop = _clean_int(m_pop.group(1))
        else:
            m_pop2 = re.search(r"([\d.]+)\s*M\*{0,3}\s*Filipinos", t_ben, re.IGNORECASE)
            proj_pop = int(round(float(m_pop2.group(1)) * 1e6)) if m_pop2 else np.nan

    # Registered members, dependents, beneficiaries (handle kerning like "Direc t")
    m_dir = re.search(
        r"Direc\s*t\s+Contributors\s+([\d,]+)(?:\s+[\d.]+%)?\s+([\d,]+)(?:\s+[\d.]+%)?\s+([\d,]+)",
        t_ben, re.IGNORECASE,
    )
    m_ind = re.search(
        r"Indirec\s*t\s+Contributors\s+([\d,]+)(?:\s+[\d.]+%)?\s+([\d,]+)(?:\s+[\d.]+%)?\s+([\d,]+)",
        t_ben, re.IGNORECASE,
    )
    if not m_dir or not m_ind:
        raise ValueError(f"PhilHealth {period} beneficiary parse failed on p{cfg['p_ben']}")

    dir_mem, dir_dep, dir_ben = _clean_int(m_dir.group(1)), _clean_int(m_dir.group(2)), _clean_int(m_dir.group(3))
    ind_mem, ind_dep, ind_ben = _clean_int(m_ind.group(1)), _clean_int(m_ind.group(2)), _clean_int(m_ind.group(3))
    reg_mem = dir_mem + ind_mem
    reg_dep = dir_dep + ind_dep
    reg_ben = dir_ben + ind_ben

    # Premium contributions (PHP)
    prem_dir = _grab_amount(t_prem, r"Direc\s*t\s+Contributors\s+Php\.?\s*([\d,\s]+?)(?:\s+\d+\s*%|\n|$)", f"{period} prem_direct")
    prem_ind = _grab_amount(t_prem, r"Indirec\s*t\s+Contributors\s+Php\.?\s*([\d,\s]+?)(?:\s+\d+\s*%|\n|$)", f"{period} prem_indirect")
    prem_tot = _grab_amount(t_prem, r"Total\s+Php\.?\s*([\d,\s]+?)(?:\s+100%|\n|$)", f"{period} prem_total")

    # Claims paid by sector & illness type (handle optional PHP prefix, skip pie-chart %, handle "2 89,267,663,709")
    _amt = r"(\d{1,3}(?:\s\d{2})?(?:,\d{3}){2,3})(?=\s)"
    c_priv_amt = _grab_amount(t_clm, rf"Private[ \t]+(?:PHP\.?[ \t]*)?{_amt}", f"{period} clm_priv")
    c_govt_amt = _grab_amount(t_clm, rf"Government[ \t]+(?:PHP\.?[ \t]*)?{_amt}", f"{period} clm_govt")
    c_tot_m = re.search(
        rf"Total[ \t]+(?:PHP\.?[ \t]*)?{_amt}(?:[ \t]+100%)?[ \t]+([\d,]+)",
        t_clm, re.IGNORECASE,
    )
    if not c_tot_m:
        raise ValueError(f"PhilHealth {period} claims total parse failed on p{cfg['p_clm']}")
    c_tot_amt = _clean_float(c_tot_m.group(1))
    c_tot_cnt = _clean_int(c_tot_m.group(2))

    c_proc_amt = _grab_amount(t_clm, rf"Procedural[ \t]+(?:PHP\.?[ \t]*)?{_amt}", f"{period} clm_proc")
    c_med_amt = _grab_amount(t_clm, rf"Medical[ \t]+(?:PHP\.?[ \t]*)?{_amt}", f"{period} clm_med")
    c_oth_amt = _grab_amount(t_clm, rf"Others\*?[ \t]+(?:PHP\.?[ \t]*)?{_amt}", f"{period} clm_oth")

    # Benefit expense (Financial Statements — handle optional Php prefix & kerning & EOF)
    b_dir = _grab_amount(t_bexp, r"Direc\s*t\s+Contributors\s+(?:Php\.?\s*)?([\d,\s]+?)(?:\n|$)", f"{period} ben_direct")
    b_ind = _grab_amount(t_bexp, r"Indirec\s*t\s+Contributors\s+(?:Php\.?\s*)?([\d,\s]+?)(?:\n|$)", f"{period} ben_indirect")
    b_tot = _grab_amount(t_bexp, r"Total\s+(?:Php\.?\s*)?([\d,\s]+?)(?:\n|$)", f"{period} ben_total")
    b_yakap = _grab_amount(t_bexp, r"(?:YAKAP|Konsulta)\s+(?:Php\.?\s*)?([\d,\s]+?)(?:\n|$)", f"{period} ben_yakap", required=False)
    b_gamot = _grab_amount(t_bexp, r"GAMOT\s+(?:Php\.?\s*)?([\d,\s]+?)(?:\n|$)", f"{period} ben_gamot", required=False)
    b_ifm = _grab_amount(t_bexp, r"Interim\s+Financing\s+Mechanism(?:\s*\(IFM\))?\*?\s+(?:Php\.?\s*)?([\d,\s]+?)(?:\n|$)", f"{period} ben_ifm", required=False)
    b_gamot_val = 0.0 if (not np.isfinite(b_gamot)) else b_gamot
    b_ifm_val = 0.0 if (not np.isfinite(b_ifm)) else b_ifm

    # NBB / No Co-Payment compliance (CY 2025 explicitly reports 91%)
    nbb_pct = np.nan
    m_nbb = re.search(r"No\s+Co-Payment\s+Compliance\*?:\s*(\d+(?:\.\d+)?)\s*%", t_all, re.IGNORECASE)
    if m_nbb:
        nbb_pct = float(m_nbb.group(1))

    return {
        "period": period,
        "claims_months": int(cfg["claims_months"]),
        "fs_months": int(cfg["fs_months"]),
        "fs_period_note": cfg["fs_note"],
        "projected_pop": int(proj_pop) if np.isfinite(proj_pop) else np.nan,
        "reg_members": int(reg_mem),
        "reg_dependents": int(reg_dep),
        "reg_beneficiaries": int(reg_ben),
        "reg_coverage_pct": round(reg_ben / float(proj_pop) * 100.0, 2) if (np.isfinite(proj_pop) and proj_pop > 0) else np.nan,
        "direct_beneficiaries": int(dir_ben),
        "indirect_beneficiaries": int(ind_ben),
        "premium_total_php_b": round(prem_tot / 1e9, 4),
        "premium_direct_php_b": round(prem_dir / 1e9, 4),
        "premium_indirect_php_b": round(prem_ind / 1e9, 4),
        "claims_paid_total_php_b": round(c_tot_amt / 1e9, 4),
        "claims_count_m": round(c_tot_cnt / 1e6, 3),
        "claims_private_php_b": round(c_priv_amt / 1e9, 4),
        "claims_private_share_pct": round(c_priv_amt / c_tot_amt * 100.0, 2),
        "claims_govt_php_b": round(c_govt_amt / 1e9, 4),
        "claims_govt_share_pct": round(c_govt_amt / c_tot_amt * 100.0, 2),
        "claims_procedural_php_b": round(c_proc_amt / 1e9, 4),
        "claims_medical_php_b": round(c_med_amt / 1e9, 4),
        "claims_z_other_php_b": round(c_oth_amt / 1e9, 4),
        "benefit_expense_total_php_b": round(b_tot / 1e9, 4),
        "benefit_direct_php_b": round(b_dir / 1e9, 4),
        "benefit_indirect_php_b": round(b_ind / 1e9, 4),
        "ifm_expense_php_b": round(b_ifm_val / 1e9, 4),
        "yakap_konsulta_expense_php_b": round(b_yakap / 1e9, 4) if np.isfinite(b_yakap) else 0.0,
        "gamot_expense_php_b": round(b_gamot_val / 1e9, 4),
        "gamot_share_benefit_pct": round(b_gamot_val / b_tot * 100.0, 4) if b_tot > 0 else 0.0,
        "nbb_govt_compliance_pct": nbb_pct,
        "source_pdf": pdf_path.name,
    }


def build_philhealth_stats(depdev_dir: Path, manual_dir: Path, out_dir: Path) -> dict | None:
    """Parse PhilHealth Stats & Charts PDFs (2022 - 2026 1st Semester) into canonical e1 CSV."""
    specs = [
        ("2022", "snc2022_v2.pdf", {
            "p_ben": 4, "p_prem": 6, "p_clm": 16, "p_bexp": 22,
            "claims_months": 12, "fs_months": 12,
            "fs_note": "Full year Jan-Dec 2022 (Claims & FS)",
        }),
        ("2023", "SNC_2023_20240306.pdf", {
            "p_ben": 2, "p_prem": 4, "p_clm": 13, "p_bexp": 19,
            "claims_months": 12, "fs_months": 12,
            "fs_note": "CY 2023 FS Benefit Expense (PHP 75.77B) reflects accrual/prior-period adj. vs PHP 122.38B cash claims paid",
        }),
        ("2024", "SNC_2024_20250523_v1.3.pdf", {
            "p_ben": 2, "p_prem": 4, "p_clm": 13, "p_bexp": 19,
            "claims_months": 12, "fs_months": 12,
            "fs_note": "Full year Jan-Dec 2024 (Claims & FS)",
        }),
        ("2025", "SNC_2025_20260623.pdf", {
            "p_ben": 2, "p_prem": 4, "p_clm": 12, "p_bexp": 20,
            "claims_months": 12, "fs_months": 12,
            "fs_note": "Full year Jan-Dec 2025 (Claims & FS); zero NG indirect premium subsidy received in CY 2025 FS",
        }),
        ("2026_1H", "SNC2026_1stSem.pdf", {
            "p_ben": 2, "p_prem": 4, "p_clm": 12, "p_bexp": 19,
            "claims_months": 6, "fs_months": 3,
            "fs_note": "Claims/YAKAP: Jan-Jun 2026 (6 mos); FS Premium/Benefit Exp: Jan-Mar 2026 (3 mos)",
        }),
    ]

    rows = []
    for period, fname, cfg in specs:
        p = _find_local(manual_dir, depdev_dir, fname)
        if p is None:
            continue
        rec = _parse_single_snc(period, p, cfg)
        rows.append(rec)

    if not rows:
        return None

    out = pd.DataFrame(rows)

    # Hard sanity assertions on known verified totals (fail loudly if PDF parser drifts)
    if "2025" in out["period"].values:
        r25 = out.loc[out["period"] == "2025"].iloc[0]
        assert int(r25["reg_beneficiaries"]) == 108145788, f"2025 beneficiaries mismatch: {r25['reg_beneficiaries']}"
        assert abs(float(r25["premium_total_php_b"]) - 209.3677) < 0.05, f"2025 premiums mismatch: {r25['premium_total_php_b']}"
        assert abs(float(r25["claims_paid_total_php_b"]) - 289.2677) < 0.05, f"2025 claims mismatch: {r25['claims_paid_total_php_b']}"
        assert abs(float(r25["benefit_expense_total_php_b"]) - 323.5558) < 0.05, f"2025 benefit exp mismatch: {r25['benefit_expense_total_php_b']}"
        assert abs(float(r25["gamot_expense_php_b"]) - 0.0507) < 0.01, f"2025 GAMOT mismatch: {r25['gamot_expense_php_b']}"
        assert float(r25["nbb_govt_compliance_pct"]) == 91.0, f"2025 NBB mismatch: {r25['nbb_govt_compliance_pct']}"

    # Verify sum of Direct + Indirect premiums and claims sectors within rounding
    for _, r in out.iterrows():
        assert abs((r["premium_direct_php_b"] + r["premium_indirect_php_b"]) - r["premium_total_php_b"]) < 0.02, f"Premium sum err in {r['period']}"
        assert abs((r["claims_private_php_b"] + r["claims_govt_php_b"]) - r["claims_paid_total_php_b"]) < 0.05, f"Claims sector sum err in {r['period']}"

    atomic_to_csv(out, out_dir / "e1_philhealth_stats_2022_2026.csv", index=False)

    r25 = out.loc[out["period"] == "2025"].iloc[0] if "2025" in out["period"].values else out.iloc[-1]
    return {
        "dataset_id": "philhealth_stats",
        "status": "OK_LOCAL",
        "rows": len(out),
        "url": "https://www.philhealth.gov.ph/about_us/statsncharts/",
        "local_file": "e1_philhealth_stats_2022_2026.csv",
        "note": (
            f"Parsed {len(out)} PhilHealth SNC PDFs (2022-2026 1H): "
            f"2025 {int(r25['reg_beneficiaries']):,} reg. ({r25['reg_coverage_pct']:.1f}%), "
            f"benefit exp PHP {r25['benefit_expense_total_php_b']:.2f}B, claims PHP {r25['claims_paid_total_php_b']:.2f}B "
            f"({r25['claims_private_share_pct']:.1f}% private), GAMOT PHP {r25['gamot_expense_php_b']:.3f}B "
            f"({r25['gamot_share_benefit_pct']:.3f}%), NBB {r25['nbb_govt_compliance_pct']:.0f}%"
        ),
    }
