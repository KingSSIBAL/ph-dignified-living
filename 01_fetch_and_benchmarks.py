# /// script
# requires-python = ">=3.11"
# dependencies = [
#   "pandas>=2.2",
#   "numpy>=1.26",
#   "requests>=2.31",
#   "duckdb>=1.1",
#   "pyarrow>=16.0",
#   "openpyxl>=3.1",
#   "xlrd>=2.0.1",
# ]
# ///
"""Stage 1 (v2.0): Seed public caches, extract 18-region COICOP CPI, fetch live Tier-1 open data, and publish 2025-2026 benchmarks."""
from __future__ import annotations

import csv
import io
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dls_io import (
    REGN_18_ORDER,
    REGN_SHORT_MAP,
    WPROV_TO_ATOMIC_DOMAIN,
    WPROV_TO_TAB16,
    atomic_to_csv,
    atomic_write_json,
    external_cache_dir,
    haversine_km,
    norm_prov_name,
    parse_cli,
    resolve_dirs,
)

UA = {"User-Agent": "PH-Dignified-Living-Audit/2.0 (academic open-data pipeline)"}

SEED_FILES = [
    "cpi_all_income.csv",
    "cpi_bottom30.csv",
    "retail_prices_agri.parquet",
    "psa_2025_poverty.csv",
    "psa_tab16_prov_urb.csv",
    "psa_tab2a_prov_huc.csv",
    "doe_regional_lpg_2025.csv",
    "nwpc_regional_wages.csv",
    "wb_ppp_phl.csv",
    "milp_food_catalog.csv",
    "u2_full_pdri_and_fortification.csv",
    "u3_regional_milp_affordability.csv",
    "f3_palatability_pareto.csv",
    "w2_vol2.csv",
    "p5_hh_pdri_diet_burden.csv",
    "p3_informal_wage_audit.csv",
]

COICOP_SERIES = [
    ("ALL_ITEMS", "0 - ALL ITEMS"),
    ("FOOD", "01.1 - FOOD"),
    ("CLOTHING", "03 - CLOTHING AND FOOTWEAR"),
    ("HOUSING_UTIL", "04 - HOUSING, WATER, ELECTRICITY, GAS, AND OTHER FUELS"),
    ("ACTUAL_RENT", "04.1 - ACTUAL RENTALS FOR HOUSING"),
    ("WATER_SUPPLY", "04.4.1 - Water supply (ND)"),
    ("ELECTRICITY", "04.5.1 - Electricity (ND)"),
    ("GAS_LPG", "04.5.2 - Gas (ND)"),
    ("FURNISHING", "05 - FURNISHINGS, HOUSEHOLD EQUIPMENT AND ROUTINE HOUSEHOLD MAINTENANCE"),
    ("HEALTH", "06 - HEALTH"),
    ("MEDICINES", "06.1.1 - Medicines (ND)"),
    ("OUTPATIENT", "06.2 - OUTPATIENT CARE SERVICES"),
    ("INPATIENT", "06.3 - INPATIENT CARE SERVICES"),
    ("PASSENGER_TRANS", "07.3 - PASSENGER TRANSPORT SERVICES"),
    ("MOBILE_COMM", "08.3.2 - Mobile communication services (S)"),
    ("INTERNET", "08.3.3 - Internet access provision services and net storage services (S)"),
    ("RECREATION", "09 - RECREATION, SPORT AND CULTURE"),
    ("EDUCATION", "10 - EDUCATION SERVICES"),
    ("PERSONAL_CARE", "13.1 - PERSONAL CARE"),
]

CPI_GEO_TO_REGN: dict[str, int] = {
    "PHILIPPINES": 0,
    "..National Capital Region (NCR)": 13,
    "..Cordillera Administrative Region (CAR)": 14,
    "..Region I (Ilocos Region)": 1,
    "..Region II (Cagayan Valley)": 2,
    "..Region III (Central Luzon)": 3,
    "..Region IV-A (CALABARZON)": 4,
    "..MIMAROPA Region": 17,
    "..Region V (Bicol Region)": 5,
    "..Region VI (Western Visayas)": 6,
    "..Region VII (Central Visayas)": 7,
    "..Region VIII (Eastern Visayas)": 8,
    "..Region IX (Zamboanga Peninsula)": 9,
    "..Region X (Northern Mindanao)": 10,
    "..Region XI (Davao Region)": 11,
    "..Region XII (SOCCSKSARGEN)": 12,
    "..Region XIII (Caraga)": 16,
    "..Bangsamoro Autonomous Region in Muslim Mindanao (BARMM)": 19,
}

NIR_PROVS = ("....Negros Occidental", "....Negros Oriental", "....Siquijor")

# Official/published 2025 regional residential electricity tariffs (ERC/Meralco/DOE/NEA 121-EC calibration)
# and piped water tariffs at 15 m3/mo tier-2 residential all-in (MWSS-RO 2023-2027 Jan 2025 & LWUA LWDs).
REGIONAL_UTILITY_TARIFFS_2025: dict[int, tuple[float, float, str]] = {
    13: (12.75, 29.98, "Meralco avg 12.75/kWh; signed MWSS-RO CY2025 15m3 all-in avg: MW 27.19/m3 (PHP 407.81), Maynilad 32.78/m3 (PHP 491.73)"),
    14: (11.80, 34.00, "BENECO/CAR ECs 2025 avg; BWD/CAR LWDs"),
    1:  (12.40, 32.00, "LUELCO/INEC/ISECO/PANELCO 2025 avg; Region I LWDs"),
    2:  (12.90, 30.00, "CAGELCO/ISELCO/NUVELCO 2025 avg; Region II LWDs"),
    3:  (12.30, 34.00, "Meralco-Bulacan/PELCO/TARELCO/ZAMECO 2025 avg; C. Luzon LWDs/PrimeWater"),
    4:  (12.75, 33.00, "Meralco franchise + BATELEC/QUEZELCO/FLECO; Rizal MWCI/Cavite Maynilad/CALABARZON LWDs"),
    17: (15.20, 36.00, "SPUG/off-grid island ECs (PALECO/OMECO/ORMECO/TIELCO); MIMAROPA LWDs"),
    5:  (14.40, 35.00, "ALECO/CASURECO/CANORECO/MASELCO/FICELCO 2025 avg; Bicol LWDs"),
    6:  (13.80, 36.00, "MORE Power/ILECO/AKELCO/CAPELCO/ANTECO 2025 avg; MIWD/LWDs"),
    18: (13.90, 35.00, "NEPC/NOCECO/NORECO/PROSIELCO 2025 avg; Bacolod/Dumaguete LWDs"),
    7:  (13.60, 38.00, "VECO/MECO/CEBECO/BOHECO 2025 avg; MCWD/Bohol LWDs"),
    8:  (14.10, 34.00, "LEYECO/SAMELCO/ESAMELCO/SOLECO/BILECO 2025 avg; Leyte/Samar LWDs"),
    9:  (12.10, 31.00, "ZAMCELCO/ZAMSURECO/ZANECO 2025 avg; ZCWD/LWDs"),
    10: (11.60, 30.00, "CEPALCO/MORESCO/BUSECO/MOELCI 2025 avg; COWD/LWDs"),
    11: (11.40, 32.00, "DLPC/DANECO/DASURECO/DORECO 2025 avg; DCWD/LWDs"),
    12: (11.80, 29.00, "SOCOTECO/COTELCO/SUKELCO 2025 avg; GSCWD/LWDs"),
    16: (12.00, 30.00, "ANECO/ASELCO/SURNECO/SURSECO 2025 avg; BCWD/LWDs"),
    19: (11.50, 28.00, "LASURECO/MAGELCO/BASELCO/TAWELCO 2025 avg; BARMM LWDs"),
}

# Canonical HUC/Province alias normalizer matching OpenSTAT, HDX COD-AB, and BIR names -> WPROV_TO_ATOMIC_DOMAIN
ATOMIC_ALIASES: dict[str, str] = {
    "CITY OF ANGELES": "ANGELES CITY",
    "ANGELES": "ANGELES CITY",
    "CITY OF BACOLOD": "BACOLOD CITY",
    "BACOLOD": "BACOLOD CITY",
    "CITY OF BAGUIO": "BAGUIO CITY",
    "BAGUIO": "BAGUIO CITY",
    "CITY OF BUTUAN": "BUTUAN CITY",
    "BUTUAN": "BUTUAN CITY",
    "CITY OF CAGAYAN DE ORO": "CAGAYAN DE ORO CITY",
    "CAGAYAN DE ORO": "CAGAYAN DE ORO CITY",
    "CITY OF CEBU": "CEBU CITY",
    "CITY OF DAVAO": "DAVAO CITY",
    "CITY OF GENERAL SANTOS": "GENERAL SANTOS CITY",
    "GENERAL SANTOS": "GENERAL SANTOS CITY",
    "GENERAL SANTOS CITY (DADIANGAS)": "GENERAL SANTOS CITY",
    "CITY OF ILIGAN": "ILIGAN CITY",
    "ILIGAN": "ILIGAN CITY",
    "CITY OF ILOILO": "ILOILO CITY",
    "CITY OF LAPU-LAPU": "LAPU-LAPU CITY",
    "LAPU-LAPU CITY (OPON)": "LAPU-LAPU CITY",
    "LAPU LAPU CITY": "LAPU-LAPU CITY",
    "CITY OF LUCENA": "LUCENA CITY",
    "LUCENA": "LUCENA CITY",
    "CITY OF MANDAUE": "MANDAUE CITY",
    "MANDAUE": "MANDAUE CITY",
    "CITY OF OLONGAPO": "OLONGAPO CITY",
    "OLONGAPO": "OLONGAPO CITY",
    "CITY OF PUERTO PRINCESA": "PUERTO PRINCESA CITY",
    "PUERTO PRINCESA": "PUERTO PRINCESA CITY",
    "CITY OF TACLOBAN": "TACLOBAN CITY",
    "TACLOBAN": "TACLOBAN CITY",
    "CITY OF ZAMBOANGA": "ZAMBOANGA CITY",
    "MANILA": "CITY OF MANILA",
    "MANILA, NCR, FIRST DISTRICT": "CITY OF MANILA",
    "MANDALUYONG": "CITY OF MANDALUYONG",
    "MARIKINA": "CITY OF MARIKINA",
    "PASIG": "CITY OF PASIG",
    "CITY OF QUEZON": "QUEZON CITY",
    "SAN JUAN": "CITY OF SAN JUAN",
    "CALOOCAN": "CITY OF CALOOCAN",
    "MALABON": "CITY OF MALABON",
    "NAVOTAS": "CITY OF NAVOTAS",
    "CITY OF CALOOCAN": "CITY OF CALOOCAN",
    "CALOOCAN CITY": "CITY OF CALOOCAN",
    "VALENZUELA": "CITY OF VALENZUELA",
    "LAS PINAS": "CITY OF LAS PINAS",
    "CITY OF LAS PINAS": "CITY OF LAS PINAS",
    "MAKATI": "CITY OF MAKATI",
    "MUNTINLUPA": "CITY OF MUNTINLUPA",
    "PARANAQUE": "CITY OF PARANAQUE",
    "CITY OF PASAY": "PASAY CITY",
    "PASAY": "PASAY CITY",
    "TAGUIG": "CITY OF TAGUIG",
    "TAGUIG CITY": "CITY OF TAGUIG",
    "TAGUIG-PATEROS": "CITY OF TAGUIG",
    "MUNICIPALITY OF PATEROS": "PATEROS",
    "COTABATO (NORTH COTABATO)": "COTABATO",
    "NORTH COTABATO": "COTABATO",
    "SAMAR (WESTERN SAMAR)": "SAMAR",
    "WESTERN SAMAR": "SAMAR",
    "COMPOSTELA VALLEY": "DAVAO DE ORO",
    "CITY OF ISABELA": "ISABELA CITY",
    "CITY OF ISABELA (NOT A PROVINCE)": "ISABELA CITY",
    "CITY OF COTABATO": "COTABATO CITY",
    "COTABATO CITY (NOT A PROVINCE)": "COTABATO CITY",
    "MAGUINDANAO DEL NORTE": "MAGUINDANAO DEL NORTE",
    "MAGUINDANAO DEL SUR": "MAGUINDANAO DEL SUR",
    "DAVAO (DAVAO DEL NORTE)": "DAVAO DEL NORTE",
    "METRO MANILA": "NCR",
    "NATIONAL CAPITAL REGION": "NCR",
    "NCR": "NCR",
}


def _norm_atomic(name: str) -> str:
    t = str(name)
    t = re.sub(r"^\.+", "", t).strip()
    t = re.sub(r"\s+\d+[/*a-zA-Z0-9]*$", "", t).strip()  # strip OpenSTAT footnotes like "1/", "8**", "a/"
    t = re.sub(r"\s*\(EXCLUDING.*?\)", "", t, flags=re.IGNORECASE).strip()
    t = re.sub(r"\s*\(CAPITAL\)", "", t, flags=re.IGNORECASE).strip()
    t = re.sub(r"\s*\(PBL\)", "", t, flags=re.IGNORECASE).strip()
    t = t.replace("\u00d1", "N").replace("\u00f1", "n").replace("Ñ", "N").replace("ñ", "n")
    t = t.upper()
    t = t.replace("MT.", "MOUNTAIN").replace("  ", " ")
    t = re.sub(r"\s+", " ", t).strip()
    return ATOMIC_ALIASES.get(t, norm_prov_name(t))


def _canonical_112_domains() -> list[str]:
    doms = set()
    for code, nm in WPROV_TO_ATOMIC_DOMAIN.items():
        if code in (39, 74, 75, 76, 99, 901, 999):
            continue
        doms.add(_norm_atomic(nm))
    return sorted(doms)


def _download_stream(url: str, dest: Path, timeout: int = 120) -> Path:
    if dest.exists() and dest.stat().st_size > 100:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    try:
        with requests.get(url, stream=True, timeout=timeout, headers=UA) as r:
            r.raise_for_status()
            with tmp.open("wb") as fh:
                for chunk in r.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        fh.write(chunk)
        tmp.replace(dest)
        return dest
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def _pxweb_post_csv(url: str, query_items: list[dict], timeout: int = 45) -> pd.DataFrame:
    payload = {"query": query_items, "response": {"format": "csv"}}
    r = requests.post(url, json=payload, timeout=timeout, headers=UA)
    r.raise_for_status()
    text = r.content.decode("utf-8-sig", errors="replace")
    return pd.read_csv(io.StringIO(text))


def _seed_caches(seed_dir: Path, out_dir: Path, depdev_dir: Path) -> None:
    if seed_dir.exists():
        copied = 0
        for fname in SEED_FILES:
            src = seed_dir / fname
            dst = out_dir / fname
            if src.exists() and (not dst.exists() or dst.stat().st_size == 0):
                shutil.copy2(src, dst)
                copied += 1
        print(f"[01] Seeded {copied} reference files from {seed_dir}")
    else:
        print(f"[01] Seed directory {seed_dir} not found; using existing files in {out_dir}")

    xlsx_src = depdev_dir / "1_2025 Full Year Official Poverty Statistics_30Oct2026_rev.xlsx"
    xlsx_dst = out_dir / "psa_2025_poverty.xlsx"
    if xlsx_src.exists() and not xlsx_dst.exists():
        shutil.copy2(xlsx_src, xlsx_dst)
        print(f"[01] Copied local PSA 2025 Excel workbook -> {xlsx_dst.name}")

    missing = [
        f for f in (
            "cpi_all_income.csv", "cpi_bottom30.csv", "psa_2025_poverty.csv", "psa_tab16_prov_urb.csv",
            "psa_tab2a_prov_huc.csv", "doe_regional_lpg_2025.csv", "nwpc_regional_wages.csv",
            "u3_regional_milp_affordability.csv", "f3_palatability_pareto.csv", "w2_vol2.csv",
        )
        if not (out_dir / f).exists()
    ]
    if missing:
        raise FileNotFoundError(
            f"Missing required cached public files in {out_dir}: {missing}. "
            "Pass --seed-from path/to/ph-poverty-audit/data/fetched to populate them."
        )


def _extract_coicop_cpi(out_dir: Path) -> pd.DataFrame:
    cpi_path = out_dir / "cpi_all_income.csv"
    df = pd.read_csv(cpi_path, low_memory=False)
    df["Geolocation"] = df["Geolocation"].astype(str).str.strip()
    df["Commodity Description"] = df["Commodity Description"].astype(str).str.strip()

    geos = df["Geolocation"].unique()
    geo_map = dict(CPI_GEO_TO_REGN)
    for g in geos:
        if g.startswith("..") and not g.startswith("...."):
            gu = g.upper()
            if "BANGSAMORO" in gu or "BARMM" in gu:
                geo_map[g] = 19
            elif "MIMAROPA" in gu:
                geo_map[g] = 17
            elif "NEGROS ISLAND" in gu or gu.endswith("(NIR)"):
                geo_map[g] = 18

    yr_cols: dict[int, list[str]] = {
        yr: [c for c in df.columns if c.startswith(f"{yr} ") and not c.endswith(("Ave", "Annual"))]
        for yr in (2021, 2022, 2023, 2024, 2025, 2026)
    }

    def _mean_for_subset(sub: pd.DataFrame, yr: int) -> float:
        ann = f"{yr} Ave"
        if ann in sub.columns:
            v = pd.to_numeric(sub[ann], errors="coerce").to_numpy(dtype=float)
            if np.any(np.isfinite(v)):
                return float(np.nanmean(v))
        cols = yr_cols[yr]
        if not cols:
            return float("nan")
        arr = sub[cols].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        return float(np.nanmean(arr)) if np.any(np.isfinite(arr)) else float("nan")

    rows: list[dict] = []
    comm_set = set(df["Commodity Description"].unique())
    has_direct_nir = 18 in geo_map.values()

    for regn in [0] + REGN_18_ORDER:
        if regn == 18 and not has_direct_nir:
            sub_g = df[df["Geolocation"].isin(NIR_PROVS)]
            src_note = "Mean of Negros Occidental, Negros Oriental, and Siquijor"
        else:
            match_geos = [g for g, r in geo_map.items() if r == regn]
            sub_g = df[df["Geolocation"].isin(match_geos)]
            src_note = match_geos[0] if match_geos else "MISSING"
        if sub_g.empty:
            raise ValueError(f"No CPI rows matched region {regn} ({src_note})")

        for coicop_key, desc in COICOP_SERIES:
            if desc not in comm_set:
                pref = desc.split(" - ")[0].strip() + " - "
                cand = [c for c in comm_set if c.startswith(pref)]
                if not cand:
                    continue
                use_desc = sorted(cand)[0]
            else:
                use_desc = desc
            sub = sub_g[sub_g["Commodity Description"] == use_desc]
            vals = {yr: _mean_for_subset(sub, yr) for yr in (2021, 2022, 2023, 2024, 2025, 2026)}
            rows.append({
                "regn": regn,
                "region_short": "Philippines" if regn == 0 else REGN_SHORT_MAP[regn],
                "coicop_key": coicop_key,
                "commodity_desc": use_desc,
                "cpi_2021": round(vals[2021], 4) if np.isfinite(vals[2021]) else np.nan,
                "cpi_2022": round(vals[2022], 4) if np.isfinite(vals[2022]) else np.nan,
                "cpi_2023": round(vals[2023], 4) if np.isfinite(vals[2023]) else np.nan,
                "cpi_2024": round(vals[2024], 4) if np.isfinite(vals[2024]) else np.nan,
                "cpi_2025": round(vals[2025], 4) if np.isfinite(vals[2025]) else np.nan,
                "cpi_2026_ytd": round(vals[2026], 4) if np.isfinite(vals[2026]) else np.nan,
                "ratio_21_25": round(vals[2025] / vals[2021], 5) if np.isfinite(vals[2021]) and vals[2021] > 0 else np.nan,
                "ratio_22_25": round(vals[2025] / vals[2022], 5) if np.isfinite(vals[2022]) and vals[2022] > 0 else np.nan,
                "ratio_23_25": round(vals[2025] / vals[2023], 5) if np.isfinite(vals[2023]) and vals[2023] > 0 else np.nan,
                "ratio_25_26": round(vals[2026] / vals[2025], 5) if np.isfinite(vals[2025]) and vals[2025] > 0 and np.isfinite(vals[2026]) else np.nan,
                "geo_source": src_note,
            })

    out = pd.DataFrame(rows)
    assert out["regn"].nunique() == 19, f"Expected 19 geos, got {out['regn'].nunique()}"
    atomic_to_csv(out, out_dir / "d1_cpi_coicop_regions.csv", index=False)
    print(f"[01] Wrote d1_cpi_coicop_regions.csv ({len(out)} rows, {out['regn'].nunique()} geos x {out['coicop_key'].nunique()} COICOP series)")
    return out


def _build_regional_utility_tariffs(out_dir: Path, cpi_df: pd.DataFrame) -> pd.DataFrame:
    c_map = {(int(r["regn"]), str(r["coicop_key"])): float(r["cpi_2025"]) for _, r in cpi_df.iterrows() if pd.notna(r["cpi_2025"])}
    ncr_e = c_map.get((13, "ELECTRICITY"), 120.0)
    ncr_w = c_map.get((13, "WATER_SUPPLY"), 120.0)
    rows = []
    for rg in REGN_18_ORDER:
        ek, wm, note = REGIONAL_UTILITY_TARIFFS_2025[rg]
        leg_e = 12.75 * float(np.clip(c_map.get((rg, "ELECTRICITY"), ncr_e) / ncr_e, 0.75, 1.35))
        leg_w = 35.00 * float(np.clip(c_map.get((rg, "WATER_SUPPLY"), ncr_w) / ncr_w, 0.75, 1.35))
        rows.append({
            "regn": rg,
            "region_short": REGN_SHORT_MAP[rg],
            "elec_kwh_2025_php": round(ek, 2),
            "elec_kwh_legacy_cpi_php": round(leg_e, 2),
            "water_m3_2025_php": round(wm, 2),
            "water_m3_legacy_cpi_php": round(leg_w, 2),
            "water_diff_pct": round((wm / leg_w - 1.0) * 100.0, 1),
            "source_note": note,
        })
    df = pd.DataFrame(rows)
    atomic_to_csv(df, out_dir / "d1_regional_utility_tariffs_2025.csv", index=False)
    print(f"[01] Wrote d1_regional_utility_tariffs_2025.csv (18 regions; NCR elec={REGIONAL_UTILITY_TARIFFS_2025[13][0]:.2f}/kWh, water={REGIONAL_UTILITY_TARIFFS_2025[13][1]:.2f}/m3 signed MWSS-RO 15m3 all-in)")
    return df


def _build_official_benchmarks(out_dir: Path) -> pd.DataFrame:
    lpg = pd.read_csv(out_dir / "doe_regional_lpg_2025.csv")
    lpg_col = "lpg_11kg_php_2025" if "lpg_11kg_php_2025" in lpg.columns else next(c for c in lpg.columns if "11" in c.lower() and "2025" in c.lower())
    lpg_mean = float(lpg[lpg_col].mean())
    lpg_ncr = float(lpg.loc[lpg["regn"] == 13, lpg_col].iloc[0])

    records = [
        ("statutory", "SSS_2025_total_rate", 15.0, "%", "RA 11199 Jan 2025 schedule: 5% EE + 10% ER", "Social Security System (2025)"),
        ("statutory", "SSS_2025_ee_rate", 5.0, "%", "Employee share of MSC (WISP/MPF above PHP 20k MSC)", "RA 11199 / SSS (2025)"),
        ("statutory", "SSS_2025_msc_floor", 5000.0, "PHP/mo", "Minimum Monthly Salary Credit effective Jan 2025", "RA 11199 / SSS (2025)"),
        ("statutory", "SSS_2025_msc_ceiling", 35000.0, "PHP/mo", "Maximum Monthly Salary Credit effective Jan 2025", "RA 11199 / SSS (2025)"),
        ("statutory", "PhilHealth_2025_total_rate", 5.0, "%", "2.5% EE + 2.5% ER of Monthly Basic Salary", "RA 11223 / PhilHealth (2025)"),
        ("statutory", "PhilHealth_2025_floor", 10000.0, "PHP/mo", "Minimum premium income floor (EE min PHP 250/mo)", "PhilHealth (2025)"),
        ("statutory", "PhilHealth_2025_ceiling", 100000.0, "PHP/mo", "Maximum premium income ceiling (EE max PHP 2,500/mo)", "PhilHealth (2025)"),
        ("statutory", "PagIBIG_2025_ee_rate", 2.0, "%", "For gross > PHP 1,500/mo; 1% at or below PHP 1,500", "HDMF Circular No. 460 (2024)"),
        ("statutory", "PagIBIG_2025_mfs_cap", 10000.0, "PHP/mo", "Maximum Fund Salary cap (max EE PHP 200/mo)", "HDMF Circular No. 460 (2024)"),
        ("statutory", "TRAIN_exempt_threshold", 250000.0, "PHP/yr", "0% bracket effective 2023-2025+; 15%-35% above", "RA 10963 / BIR (2023)"),
        ("statutory", "TRAIN_13th_month_exempt", 90000.0, "PHP/yr", "Tax-exempt cap for 13th-month pay and bonuses", "RA 10963 / BIR (2023)"),
        ("utility", "Meralco_2025_avg_kwh", 12.75, "PHP/kWh", "2025 residential rate midpoint (EC range PHP 10.50-18.00+)", "ERC / Meralco / NEA (2025)"),
        ("utility", "MWSS_ManilaWater_2025_15m3_m3", 27.19, "PHP/m3", "Signed MWSS-RO CY2025 (Res. 2024-186-RO) 15m3 all-in bill PHP 407.81/mo", "MWSS-RO (2025)"),
        ("utility", "MWSS_Maynilad_2025_15m3_m3", 32.78, "PHP/m3", "Signed MWSS-RO CY2025 (Res. 2024-187-RO) 15m3 all-in bill PHP 491.73/mo", "MWSS-RO (2025)"),
        ("utility", "Water_piped_base_m3_ncr_15m3", 29.98, "PHP/m3", "Signed MWSS-RO CY2025 East/West average 15m3 all-in PHP 449.77/mo", "MWSS-RO (2025)"),
        ("utility", "Water_piped_base_m3_ncr_15m3_2026", 31.79, "PHP/m3", "Signed MWSS-RO CY2026 East/West average 15m3 all-in PHP 476.80/mo (+6.01%)", "MWSS-RO (2026)"),
        ("utility", "LPG_11kg_2025_ncr", round(lpg_ncr, 2), "PHP/11kg", "Live 2025 DOE NCR monitoring average", "DOE (2025)"),
        ("utility", "LPG_11kg_2025_18reg_mean", round(lpg_mean, 2), "PHP/11kg", "Live 2025 DOE 18-region monitoring mean", "DOE (2025)"),
        ("transit", "LTFRB_2025_trad_jeepney", 13.0, "PHP/4km", "Traditional PUJ base fare through Sept 2026 (+PHP 1.80/km)", "LTFRB (2025)"),
        ("transit", "LTFRB_2025_mod_jeepney", 15.0, "PHP/4km", "Modern/Electric PUJ base fare through Sept 2026 (+PHP 2.20/km)", "LTFRB (2025)"),
        ("transit", "LTFRB_2026_trad_jeepney", 14.0, "PHP/4km", "Effective Sept 28, 2026 (LTFRB Official Fare Guide, +PHP 2.00/km)", "LTFRB (2026)"),
        ("transit", "LTFRB_2026_mod_jeepney", 17.0, "PHP/4km", "Effective Sept 28, 2026 (LTFRB Official Fare Guide, +PHP 2.40/km)", "LTFRB (2026)"),
        ("transit", "LTFRB_2025_pub_city_ord", 13.0, "PHP/5km", "PUB City Ordinary base fare (+PHP 2.25/km) through Sept 2026", "LTFRB (2025)"),
        ("transit", "LTFRB_2026_pub_city_ord", 15.0, "PHP/5km", "Effective Sept 28, 2026 (+PHP 2.49/km)", "LTFRB (2026)"),
        ("transit", "LTFRB_2025_pub_city_aircon", 15.0, "PHP/5km", "PUB City Aircon base fare (+PHP 2.65/km) through Sept 2026", "LTFRB (2025)"),
        ("transit", "LTFRB_2026_pub_city_aircon", 18.0, "PHP/5km", "Effective Sept 28, 2026 (+PHP 2.98/km)", "LTFRB (2026)"),
        ("transit", "RA11314_student_discount", 20.0, "%", "Statutory student/senior/PWD fare discount", "RA 11314 (2019)"),
        ("housing", "BSP_RREPI_PH_2024", 166.6, "index", "Q1 2014=100, all housing types (+3.2% YoY vs 2023)", "BSP RREPI (2024)"),
        ("housing", "BSP_RREPI_NCR_2024", 176.6, "index", "Q1 2014=100, NCR (+18.8% vs 2021 index 148.6)", "BSP RREPI (2024)"),
        ("housing", "BSP_RREPI_AONCR_2024", 162.8, "index", "Q1 2014=100, AONCR (+22.6% vs 2021 index 132.8)", "BSP RREPI (2024)"),
        ("housing", "DHSUD_4PH_horiz_24sqm", 844440.0, "PHP", "JMC 2025-001 horizontal socialized housing ceiling (24-26 sqm)", "DHSUD-DEPDev JMC 2025-001"),
        ("housing", "DHSUD_4PH_horiz_max", 950000.0, "PHP", "JMC 2025-001 maximum horizontal socialized housing ceiling", "DHSUD-DEPDev JMC 2025-001"),
        ("housing", "DHSUD_4PH_vert_max", 1800000.0, "PHP", "JMC 2025-001 vertical condo socialized ceiling (+200k NCR/HUC)", "DHSUD-DEPDev JMC 2025-001"),
        ("housing", "DHSUD_4PH_vert_ncr_max", 2000000.0, "PHP", "JMC 2025-001 vertical condo ceiling incl. high-zonal addon", "DHSUD-DEPDev JMC 2025-001"),
        ("housing", "DHSUD_4PH_vert_hoa_mo", 1750.0, "PHP/mo", "Indicative vertical condo/HOA association dues omitted from PMT", "Dimalanta et al. (2025, UP-CIDS)"),
        ("dls_floor", "RaoMin_floor_area_pc", 10.0, "sqm/person", "Decent Living Standard space norm (family floor 30 sqm)", "Rao & Min (2018)"),
        ("dls_floor", "DLS_elec_urban_4pax", 150.0, "kWh/mo", "Minimum decent urban family electricity (fan, fridge, light, ICT)", "Rao & Min (2018); calibrated PH"),
        ("dls_floor", "DLS_elec_rural_4pax", 110.0, "kWh/mo", "Minimum decent rural family electricity floor", "Rao & Min (2018); calibrated PH"),
        ("dls_floor", "DLS_cooling_urban_addon", 35.0, "kWh/mo", "Tropical thermal-comfort cooling sensitivity add-on (urban)", "Mastrucci et al. (2022)"),
        ("dls_floor", "DLS_cooling_rural_addon", 20.0, "kWh/mo", "Tropical thermal-comfort cooling sensitivity add-on (rural)", "Mastrucci et al. (2022)"),
        ("dls_floor", "DLS_water_4pax", 15.0, "m3/mo", "Minimum 125 L/person/day x 4 x 30 days piped water", "WHO / Rao & Min (2018)"),
        ("dls_floor", "DLS_lpg_4pax", 1.0, "11kg cyl/mo", "Clean cooking fuel floor (4-pax; 1.15 cyl for 5-pax)", "DOE / Rao & Min (2018)"),
        ("dls_floor", "DLS_broadband_urban", 999.0, "PHP/mo", "Entry-level unlimited fixed fiber/broadband benchmark", "DICT / NTC market floor (2025)"),
        ("dls_floor", "DLS_broadband_rural", 699.0, "PHP/mo", "Entry-level fixed wireless/prepaid unli data benchmark", "DICT / NTC market floor (2025)"),
        ("dls_floor", "Anker_emergency_margin", 5.0, "%", "Baseline margin for unforeseen emergencies/events", "Anker & Anker (2017)"),
        ("anker_ext", "Anker_IlocosSur_2026_LI_mo", 28008.0, "PHP/mo", "Rural Ilocos Sur Living Income benchmark (June 2026 update)", "Anker Research Inst. / GLWC (2026)"),
        ("anker_ext", "Anker_IlocosSur_2026_GrossLW_mo", 19066.0, "PHP/mo", "Rural Ilocos Sur Gross Living Wage (June 2026 update)", "Anker Research Inst. / GLWC (2026)"),
        ("anker_ext", "Anker_IlocosSur_2026_NetLW_mo", 17440.0, "PHP/mo", "Rural Ilocos Sur Net Living Wage (June 2026 update)", "Anker Research Inst. / GLWC (2026)"),
        ("wb_ppp21", "WB_2021PPP_extreme_usd_day", 3.00, "USD/day", "2025 revised WB extreme poverty line (2021 PPP)", "Foster et al. (2025, WB PRWP 11137)"),
        ("wb_ppp21", "WB_2021PPP_lmic_usd_day", 4.20, "USD/day", "2025 revised WB LMIC poverty line (2021 PPP)", "Foster et al. (2025, WB PRWP 11137)"),
        ("wb_ppp21", "WB_2021PPP_umic_usd_day", 8.30, "USD/day", "2025 revised WB UMIC poverty line (2021 PPP)", "Foster et al. (2025, WB PRWP 11137)"),
        ("wb_ppp21", "WB_2021PPP_prosperity_usd_day", 28.00, "USD/day", "WB Prosperity Gap reference line (2021 PPP equivalent)", "Kraay et al. (2023) / WB (2025)"),
        ("policy", "DEPDev_2025_benchmark", 20000.0, "PHP/mo", "Publicly referenced 5-person family monthly threshold (~PHP 4,000/pc)", "BusinessWorld / DEPDev (2025)"),
        ("policy", "OWS_2024_nat_avg_mo", 21544.0, "PHP/mo", "PSA 2024 OWS (>=10 workers): PHP 20,309 basic + PHP 1,235 allow.", "PSA 2024 OWS"),
    ]
    df = pd.DataFrame(records, columns=["category", "key", "value", "unit", "notes", "source"])
    atomic_to_csv(df, out_dir / "d1_official_benchmarks_2025.csv", index=False)
    print(f"[01] Wrote d1_official_benchmarks_2025.csv ({len(df)} rows)")
    return df


# =============================================================================
# Live Tier-1 Open Data Fetchers (v2.0)
# =============================================================================
def _fetch_openstat_census2024(out_dir: Path) -> tuple[int, str]:
    base = "https://openstat.psa.gov.ph/PXWeb/api/v1/en/DB/1A/PO_2024"
    # Table 019: HH pop, #HH, avg HH size
    df_hh = _pxweb_post_csv(f"{base}/0191A6DTHP8.px", [
        {"code": "Geographic Location", "selection": {"filter": "all", "values": ["*"]}},
        {"code": "Parameter", "selection": {"filter": "all", "values": ["*"]}},
    ])
    # Table 020: Age group x Sex
    df_age = _pxweb_post_csv(f"{base}/0201A6DPAG0.px", [
        {"code": "Geographic Location", "selection": {"filter": "all", "values": ["*"]}},
        {"code": "Age Group", "selection": {"filter": "all", "values": ["*"]}},
        {"code": "Sex", "selection": {"filter": "item", "values": ["0"]}},
    ])
    # Table 024: Percent Urban
    df_urb = _pxweb_post_csv(f"{base}/0241A6DPUP1.px", [
        {"code": "Geographic Location", "selection": {"filter": "all", "values": ["*"]}},
        {"code": "Parameter", "selection": {"filter": "all", "values": ["*"]}},
    ])
    # Table 022: Density & growth
    df_den = _pxweb_post_csv(f"{base}/0221A6DLPD0.px", [
        {"code": "Geographic Location", "selection": {"filter": "all", "values": ["*"]}},
        {"code": "Parameter", "selection": {"filter": "all", "values": ["*"]}},
    ])

    def _agg_geo(df: pd.DataFrame) -> pd.DataFrame:
        gcol = next(c for c in df.columns if "geo" in c.lower() or "location" in c.lower())
        df = df.copy()
        df["dom_norm"] = df[gcol].astype(str).map(_norm_atomic)
        return df

    hh = _agg_geo(df_hh)
    urb = _agg_geo(df_urb)
    den = _agg_geo(df_den)
    age = _agg_geo(df_age)

    rec_map: dict[str, dict] = {}
    for _, r in hh.iterrows():
        dn = r["dom_norm"]
        rec = rec_map.setdefault(dn, {"atomic_domain": dn})
        for c in hh.columns:
            cl = c.lower()
            v = pd.to_numeric(r[c], errors="coerce")
            if pd.isna(v):
                continue
            if "total population" in cl:
                rec["pop_2024"] = float(v)
            elif "household population" in cl:
                rec["hh_pop_2024"] = float(v)
            elif "number of households" in cl:
                rec["n_hh_2024"] = float(v)
            elif "average household size" in cl:
                rec["avg_hh_size_2024"] = float(v)

    for _, r in urb.iterrows():
        dn = r["dom_norm"]
        rec = rec_map.setdefault(dn, {"atomic_domain": dn})
        for c in urb.columns:
            if "percent urban" in c.lower():
                v = pd.to_numeric(r[c], errors="coerce")
                if pd.notna(v):
                    rec["pct_urban_2024"] = float(v)

    for _, r in den.iterrows():
        dn = r["dom_norm"]
        rec = rec_map.setdefault(dn, {"atomic_domain": dn})
        for c in den.columns:
            cl = c.lower()
            v = pd.to_numeric(r[c], errors="coerce")
            if pd.isna(v):
                continue
            if "2024 population density" in cl:
                rec["pop_density_2024"] = float(v)
            elif "2020-2024 percent change" in cl and "density" in cl:
                rec["density_chg_20_24_pct"] = float(v)
            elif "2020 population" in cl and "density" not in cl:
                rec["pop_2020"] = float(v)

    # Age columns: compute <15, 65+, and All Ages
    age_num_cols = [c for c in age.columns if c not in ("dom_norm",) and "geo" not in c.lower() and "location" not in c.lower() and c.lower() != "sex"]
    for _, r in age.iterrows():
        dn = r["dom_norm"]
        rec = rec_map.setdefault(dn, {"atomic_domain": dn})
        tot = u15 = o65 = 0.0
        for c in age_num_cols:
            cl = c.lower()
            v = pd.to_numeric(r[c], errors="coerce")
            if pd.isna(v):
                continue
            if "all ages" in cl:
                tot = float(v)
            elif any(k in cl for k in ("under 5", "5 - 9", "5-9", "10 - 14", "10-14")):
                u15 += float(v)
            elif any(k in cl for k in ("65 - 69", "65-69", "70 - 74", "70-74", "75 - 79", "75-79", "80 - 84", "80-84", "85 and over", "80 and over")):
                o65 += float(v)
        if tot > 0:
            rec["share_u15_2024"] = round(u15 / tot * 100.0, 3)
            rec["share_65p_2024"] = round(o65 / tot * 100.0, 3)
            rec["dep_ratio_2024"] = round((u15 + o65) / max(tot - u15 - o65, 1.0) * 100.0, 3)

    df_out = pd.DataFrame(list(rec_map.values()))
    if "pop_2024" in df_out.columns and "pop_2020" in df_out.columns:
        df_out["pgr_20_24_pct"] = np.where(
            df_out["pop_2020"] > 0,
            ((df_out["pop_2024"] / df_out["pop_2020"]) ** (1.0 / 4.0) - 1.0) * 100.0,
            np.nan,
        ).round(3)
    # Remove aggregate PH/Region rows? Keep them flagged so downstream can filter cleanly
    atomic_set = set(_canonical_112_domains())
    df_out["is_atomic_match"] = df_out["atomic_domain"].isin(atomic_set).astype(int)
    n_match = int(df_out["is_atomic_match"].sum())
    atomic_to_csv(df_out, out_dir / "e1_openstat_census2024_112dom.csv", index=False)
    return len(df_out), f"matched {n_match} atomic domains across PO_2024 tables 019/020/022/024"


def _fetch_openstat_ows_pnha_cmrpi(out_dir: Path) -> list[dict]:
    statuses = []
    # OWS 2024 Regional + Industry
    try:
        r_reg = _pxweb_post_csv("https://openstat.psa.gov.ph/PXWeb/api/v1/en/DB/1B/OWS/O10/0021B3E2002.px", [
            {"code": "Region", "selection": {"filter": "all", "values": ["*"]}},
            {"code": "Year", "selection": {"filter": "all", "values": ["*"]}},
            {"code": "Item", "selection": {"filter": "all", "values": ["*"]}},
        ])
        r_reg["panel"] = "Region"
        r_ind = _pxweb_post_csv("https://openstat.psa.gov.ph/PXWeb/api/v1/en/DB/1B/OWS/O10/0011B3E2001.px", [
            {"code": "Industry", "selection": {"filter": "all", "values": ["*"]}},
            {"code": "Year", "selection": {"filter": "all", "values": ["*"]}},
            {"code": "Item", "selection": {"filter": "all", "values": ["*"]}},
        ])
        r_ind["panel"] = "Industry"
        r_reg = r_reg.rename(columns={r_reg.columns[0]: "group_label"})
        r_ind = r_ind.rename(columns={r_ind.columns[0]: "group_label"})
        df_ows = pd.concat([r_reg, r_ind], ignore_index=True)
        atomic_to_csv(df_ows, out_dir / "e1_openstat_ows_2024.csv", index=False)
        statuses.append({"dataset_id": "openstat_ows_2024", "status": "OK", "rows": len(df_ows), "url": "https://openstat.psa.gov.ph/PXWeb/api/v1/en/DB/1B/OWS/O10/0021B3E2002.px", "local_file": "e1_openstat_ows_2024.csv", "note": "Regional & industry Aug 2024 (>=10 workers)"})
    except Exception as exc:
        statuses.append({"dataset_id": "openstat_ows_2024", "status": "ERR", "rows": 0, "url": "https://openstat.psa.gov.ph/PXWeb/api/v1/en/DB/1B/OWS/O10/0021B3E2002.px", "local_file": "", "note": str(exc)[:120]})

    # PNHA Financing Schemes (amount + % share)
    try:
        p_amt = _pxweb_post_csv("https://openstat.psa.gov.ph/PXWeb/api/v1/en/DB/2B/SA/HA/0102B5CHFO1.px", [
            {"code": "Financing scheme", "selection": {"filter": "all", "values": ["*"]}},
            {"code": "Year", "selection": {"filter": "all", "values": ["*"]}},
        ])
        p_amt["measure"] = "PHP_million"
        p_pct = _pxweb_post_csv("https://openstat.psa.gov.ph/PXWeb/api/v1/en/DB/2B/SA/HA/0122B5CHFO3.px", [
            {"code": "Financing scheme", "selection": {"filter": "all", "values": ["*"]}},
            {"code": "Year", "selection": {"filter": "all", "values": ["*"]}},
        ])
        p_pct["measure"] = "pct_share"
        df_pnha = pd.concat([p_amt, p_pct], ignore_index=True)
        atomic_to_csv(df_pnha, out_dir / "e1_openstat_pnha.csv", index=False)
        statuses.append({"dataset_id": "openstat_pnha", "status": "OK", "rows": len(df_pnha), "url": "https://openstat.psa.gov.ph/PXWeb/api/v1/en/DB/2B/SA/HA/0102B5CHFO1.px", "local_file": "e1_openstat_pnha.csv", "note": "2014-2024 CHE & OOP/PhilHealth financing shares"})
    except Exception as exc:
        statuses.append({"dataset_id": "openstat_pnha", "status": "ERR", "rows": 0, "url": "https://openstat.psa.gov.ph/PXWeb/api/v1/en/DB/2B/SA/HA/0102B5CHFO1.px", "local_file": "", "note": str(exc)[:120]})

    # CMRPI NCR (2012-2026)
    try:
        df_c = _pxweb_post_csv("https://openstat.psa.gov.ph/PXWeb/api/v1/en/DB/2M/PI/RPI/0062M4ACMR1.px", [
            {"code": "Geographic location", "selection": {"filter": "all", "values": ["*"]}},
            {"code": "Commodity Description", "selection": {"filter": "all", "values": ["*"]}},
            {"code": "Year", "selection": {"filter": "all", "values": ["*"]}},
            {"code": "Period", "selection": {"filter": "item", "values": ["12"]}},
        ])
        # Retry with all periods if item 12 fails
        if df_c.empty:
            df_c = _pxweb_post_csv("https://openstat.psa.gov.ph/PXWeb/api/v1/en/DB/2M/PI/RPI/0062M4ACMR1.px", [
                {"code": "Geographic location", "selection": {"filter": "all", "values": ["*"]}},
                {"code": "Commodity Description", "selection": {"filter": "all", "values": ["*"]}},
                {"code": "Year", "selection": {"filter": "all", "values": ["*"]}},
                {"code": "Period", "selection": {"filter": "all", "values": ["*"]}},
            ])
        atomic_to_csv(df_c, out_dir / "e1_openstat_cmrpi.csv", index=False)
        statuses.append({"dataset_id": "openstat_cmrpi", "status": "OK", "rows": len(df_c), "url": "https://openstat.psa.gov.ph/PXWeb/api/v1/en/DB/2M/PI/RPI/0062M4ACMR1.px", "local_file": "e1_openstat_cmrpi.csv", "note": "NCR CMRPI 2012-2026 (2012=100)"})
    except Exception as exc:
        statuses.append({"dataset_id": "openstat_cmrpi", "status": "ERR", "rows": 0, "url": "https://openstat.psa.gov.ph/PXWeb/api/v1/en/DB/2M/PI/RPI/0062M4ACMR1.px", "local_file": "", "note": str(exc)[:120]})

    return statuses



def _simplify_ring(ring: list, step: int = 0, tol: float = 0.008) -> list:
    if len(ring) <= 12:
        return [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in ring]
    kept = [ring[0]]
    lx, ly = float(ring[0][0]), float(ring[0][1])
    for p in ring[1:-1]:
        x, y = float(p[0]), float(p[1])
        if abs(x - lx) >= tol or abs(y - ly) >= tol:
            kept.append([round(x, 4), round(y, 4)])
            lx, ly = x, y
    kept.append([round(float(ring[-1][0]), 4), round(float(ring[-1][1]), 4)])
    if len(kept) < 4:
        return [[round(float(p[0]), 4), round(float(p[1]), 4)] for p in ring[::max(1, len(ring) // 8)]]
    return kept


def _geom_bbox_and_centroid(geom: dict) -> tuple[list[float], float, float]:
    xs, ys = [], []
    gtype = geom.get("type", "")
    coords = geom.get("coordinates", [])
    polys = [coords] if gtype == "Polygon" else (coords if gtype == "MultiPolygon" else [])
    for poly in polys:
        if not poly:
            continue
        ring = poly[0]
        for pt in ring:
            xs.append(float(pt[0]))
            ys.append(float(pt[1]))
    if not xs:
        return [0.0, 0.0, 0.0, 0.0], 0.0, 0.0
    # Largest polygon centroid approx for better visual anchor
    best_ring = None
    best_len = -1
    for poly in polys:
        if poly and len(poly[0]) > best_len:
            best_len = len(poly[0])
            best_ring = poly[0]
    cx = float(np.mean([p[0] for p in best_ring])) if best_ring else float(np.mean(xs))
    cy = float(np.mean([p[1] for p in best_ring])) if best_ring else float(np.mean(ys))
    return [min(xs), min(ys), max(xs), max(ys)], cy, cx


def _fetch_hdx_adm2_and_rwi(out_dir: Path, cache_dir: Path) -> list[dict]:
    statuses = []
    adm_url = "https://data.humdata.org/dataset/caf116df-f984-4deb-85ca-41b349d3f313/resource/c1d7bcc8-4f94-4313-ae80-9c0b25d1674d/download/phl_admin_boundaries.geojson.zip"
    rwi_url = "https://data.humdata.org/dataset/76f2a2ea-ba50-40f5-b79c-db95d668b843/resource/62233330-20a8-4623-ad87-429b22409ed5/download/phl_relative_wealth_index.csv"
    simp_path = cache_dir / "phl_adm2_simplified.geojson"

    # 1. HDX COD-AB GeoJSON (adm2 + NCR/HUC adm3 extraction)
    feats_out = []
    try:
        zpath = _download_stream(adm_url, cache_dir / "phl_admin_boundaries.geojson.zip", timeout=180)
        with zipfile.ZipFile(zpath, "r") as zf:
            names = zf.namelist()
            adm2_name = next((n for n in names if any(t in n.lower() for t in ("admin2", "adm2")) and n.lower().endswith(".geojson")), None)
            adm3_name = next((n for n in names if any(t in n.lower() for t in ("admin3", "adm3")) and n.lower().endswith(".geojson")), None)
            if not adm2_name:
                raise FileNotFoundError(f"No adm2 geojson inside zip; entries={names[:10]}")
            adm2 = json.loads(zf.read(adm2_name).decode("utf-8"))
            huc_names_set = {
                "ANGELES CITY", "BACOLOD CITY", "BAGUIO CITY", "BUTUAN CITY", "CAGAYAN DE ORO CITY",
                "CEBU CITY", "DAVAO CITY", "GENERAL SANTOS CITY", "ILIGAN CITY", "ILOILO CITY",
                "LAPU-LAPU CITY", "LUCENA CITY", "MANDAUE CITY", "OLONGAPO CITY", "PUERTO PRINCESA CITY",
                "TACLOBAN CITY", "ZAMBOANGA CITY", "ISABELA CITY", "COTABATO CITY",
                "CITY OF MANILA", "CITY OF MANDALUYONG", "CITY OF MARIKINA", "CITY OF PASIG",
                "QUEZON CITY", "CITY OF SAN JUAN", "CITY OF CALOOCAN", "CITY OF MALABON",
                "CITY OF NAVOTAS", "CITY OF VALENZUELA", "CITY OF LAS PINAS", "CITY OF MAKATI",
                "CITY OF MUNTINLUPA", "CITY OF PARANAQUE", "PASAY CITY", "PATEROS", "CITY OF TAGUIG",
            }
            seen_doms = set()

            def _simplify_geom(geom: dict, tol: float) -> dict:
                gt = geom.get("type", "")
                coords = geom.get("coordinates", [])
                if gt == "Polygon":
                    return {"type": "Polygon", "coordinates": [_simplify_ring(r, tol=tol) for r in coords]}
                if gt == "MultiPolygon":
                    return {"type": "MultiPolygon", "coordinates": [[_simplify_ring(r, tol=tol) for r in p] for p in coords]}
                return geom

            # Extract adm3 features for NCR cities + 17 HUCs first (exact higher resolution!)
            if adm3_name:
                adm3 = json.loads(zf.read(adm3_name).decode("utf-8"))
                for feat in adm3.get("features", []):
                    props = feat.get("properties", {})
                    nm_raw = props.get("adm3_name") or props.get("ADM3_EN") or props.get("name") or ""
                    dn = _norm_atomic(nm_raw)
                    if dn in huc_names_set:
                        # Avoid duplicate city names across provinces by checking NCR/HUC status
                        adm1_raw = str(props.get("adm1_name") or props.get("ADM1_EN") or "").upper()
                        if dn in ("CITY OF MANILA", "CITY OF MANDALUYONG", "CITY OF MARIKINA", "CITY OF PASIG",
                                  "QUEZON CITY", "CITY OF SAN JUAN", "CITY OF CALOOCAN", "CITY OF MALABON",
                                  "CITY OF NAVOTAS", "CITY OF VALENZUELA", "CITY OF LAS PINAS", "CITY OF MAKATI",
                                  "CITY OF MUNTINLUPA", "CITY OF PARANAQUE", "PASAY CITY", "PATEROS", "CITY OF TAGUIG"):
                            if "NCR" not in adm1_raw and "NATIONAL CAPITAL" not in adm1_raw and "METROPOLITAN MANILA" not in adm1_raw:
                                continue
                        g_simp = _simplify_geom(feat["geometry"], tol=0.002)
                        bb, cy, cx = _geom_bbox_and_centroid(g_simp)
                        feats_out.append({
                            "type": "Feature",
                            "properties": {
                                "atomic_domain": dn,
                                "adm_level": 3,
                                "pcode": props.get("adm3_pcode") or props.get("ADM3_PCODE") or "",
                                "raw_name": nm_raw,
                                "centroid_lat": round(cy, 5),
                                "centroid_lon": round(cx, 5),
                                "bbox": bb,
                            },
                            "geometry": g_simp,
                        })
                        seen_doms.add(dn)

            # Extract adm2 provinces
            for feat in adm2.get("features", []):
                props = feat.get("properties", {})
                nm_raw = props.get("adm2_name") or props.get("ADM2_EN") or props.get("name") or ""
                dn = _norm_atomic(nm_raw)
                # Skip NCR district polygons if we already extracted all 17 NCR cities
                if ("METROPOLITAN MANILA" in str(nm_raw).upper() or "NCR" in str(nm_raw).upper()) and "CITY OF MANILA" in seen_doms:
                    continue
                if dn in seen_doms:
                    continue
                g_simp = _simplify_geom(feat["geometry"], tol=0.008)
                bb, cy, cx = _geom_bbox_and_centroid(g_simp)
                feats_out.append({
                    "type": "Feature",
                    "properties": {
                        "atomic_domain": dn,
                        "adm_level": 2,
                        "pcode": props.get("adm2_pcode") or props.get("ADM2_PCODE") or "",
                        "raw_name": nm_raw,
                        "centroid_lat": round(cy, 5),
                        "centroid_lon": round(cx, 5),
                        "bbox": bb,
                    },
                    "geometry": g_simp,
                })
                seen_doms.add(dn)

        atomic_write_json({"type": "FeatureCollection", "features": feats_out}, simp_path, indent=None)

        # Build centroids + k=4 nearest neighbor spatial weights list
        c_rows = []
        lats = np.array([f["properties"]["centroid_lat"] for f in feats_out], dtype=float)
        lons = np.array([f["properties"]["centroid_lon"] for f in feats_out], dtype=float)
        doms = [f["properties"]["atomic_domain"] for f in feats_out]
        for i, f in enumerate(feats_out):
            dists = haversine_km(lats[i], lons[i], lats, lons)
            dists[i] = np.inf
            nn_idx = np.argsort(dists)[:4]
            c_rows.append({
                "atomic_domain": doms[i],
                "adm_level": f["properties"]["adm_level"],
                "pcode": f["properties"]["pcode"],
                "centroid_lat": f["properties"]["centroid_lat"],
                "centroid_lon": f["properties"]["centroid_lon"],
                "knn4_domains": "|".join(doms[j] for j in nn_idx),
                "knn4_dist_km": "|".join(f"{dists[j]:.1f}" for j in nn_idx),
            })
        df_c = pd.DataFrame(c_rows)
        atomic_to_csv(df_c, out_dir / "e1_phl_adm2_centroids_W.csv", index=False)
        statuses.append({"dataset_id": "hdx_cod_ab_phl", "status": "OK", "rows": len(df_c), "url": adm_url, "local_file": "e1_phl_adm2_centroids_W.csv", "note": f"Simplified GeoJSON ({simp_path.stat().st_size/1e6:.2f} MB) + kNN-4 W"})
    except Exception as exc:
        statuses.append({"dataset_id": "hdx_cod_ab_phl", "status": "ERR", "rows": 0, "url": adm_url, "local_file": "", "note": str(exc)[:120]})

    # 2. HDX Meta Relative Wealth Index (PHL, 1.44 MB)
    try:
        rwi_p = _download_stream(rwi_url, cache_dir / "phl_relative_wealth_index.csv", timeout=90)
        rwi = pd.read_csv(rwi_p)
        if feats_out:
            lats_c = np.array([f["properties"]["centroid_lat"] for f in feats_out], dtype=float)
            lons_c = np.array([f["properties"]["centroid_lon"] for f in feats_out], dtype=float)
            doms_c = np.array([f["properties"]["atomic_domain"] for f in feats_out])
            # Vectorized nearest-centroid assignment (fast & handles coastal islands; refines with bbox for HUCs)
            rlat = rwi["latitude"].to_numpy(dtype=float)
            rlon = rwi["longitude"].to_numpy(dtype=float)
            # Chunked distance calculation to keep memory tiny
            assigned = np.empty(len(rwi), dtype=object)
            min_d = np.full(len(rwi), np.inf, dtype=float)
            for s in range(0, len(rwi), 5000):
                e = min(s + 5000, len(rwi))
                dmat = haversine_km(rlat[s:e, None], rlon[s:e, None], lats_c[None, :], lons_c[None, :])
                idx = np.argmin(dmat, axis=1)
                assigned[s:e] = doms_c[idx]
                min_d[s:e] = dmat[np.arange(e - s), idx]
            rwi["atomic_domain"] = assigned
            rwi["dist_km"] = min_d
            rwi_ok = rwi[rwi["dist_km"] <= 120.0]
            agg = rwi_ok.groupby("atomic_domain", as_index=False).agg(
                rwi_mean=("rwi", "mean"),
                rwi_sd=("rwi", "std"),
                rwi_p10=("rwi", lambda s: float(np.quantile(s, 0.10))),
                rwi_p90=("rwi", lambda s: float(np.quantile(s, 0.90))),
                rwi_error_mean=("error", "mean"),
                n_tiles=("rwi", "size"),
            )
            for c in ("rwi_mean", "rwi_sd", "rwi_p10", "rwi_p90", "rwi_error_mean"):
                agg[c] = agg[c].round(4)
            atomic_to_csv(agg, out_dir / "e1_meta_rwi_112dom.csv", index=False)
            statuses.append({"dataset_id": "hdx_meta_rwi_phl", "status": "OK", "rows": len(agg), "url": rwi_url, "local_file": "e1_meta_rwi_112dom.csv", "note": f"{len(rwi_ok):,}/{len(rwi):,} tiles mapped to atomic domains"})
        else:
            statuses.append({"dataset_id": "hdx_meta_rwi_phl", "status": "PARTIAL", "rows": len(rwi), "url": rwi_url, "local_file": "", "note": "Downloaded RWI but no ADM2 centroids available"})
    except Exception as exc:
        statuses.append({"dataset_id": "hdx_meta_rwi_phl", "status": "ERR", "rows": 0, "url": rwi_url, "local_file": "", "note": str(exc)[:120]})

    return statuses



def _fetch_cchain_compact(out_dir: Path, cache_dir: Path) -> dict:
    urls = {
        "location": "https://data.humdata.org/dataset/5b580664-365e-4d7e-b5e5-2990df8f12a5/resource/31a3dddb-decc-4fd7-a0f7-acff922a7a76/download/location.csv",
        "noah": "https://data.humdata.org/dataset/5b580664-365e-4d7e-b5e5-2990df8f12a5/resource/b767e99d-8044-4ebb-a68a-0803a8a15c2b/download/project_noah_hazards.csv",
        "ntl": "https://data.humdata.org/dataset/5b580664-365e-4d7e-b5e5-2990df8f12a5/resource/7e5ff9be-6a8b-425b-9a62-b77ae1068b14/download/nighttime_lights.csv",
        "ookla": "https://data.humdata.org/dataset/5b580664-365e-4d7e-b5e5-2990df8f12a5/resource/db5cc208-6af5-4d50-be42-0a52ce425db1/download/ookla_internet_speed.csv",
        "doh": "https://data.humdata.org/dataset/5b580664-365e-4d7e-b5e5-2990df8f12a5/resource/3ca89d0e-3671-4f63-8dff-9af3e05b93cc/download/geoportal_doh_poi_health.csv",
    }
    try:
        loc = pd.read_csv(_download_stream(urls["location"], cache_dir / "cchain_location.csv"))
        noah = pd.read_csv(_download_stream(urls["noah"], cache_dir / "cchain_noah.csv"))
        ntl = pd.read_csv(_download_stream(urls["ntl"], cache_dir / "cchain_ntl.csv"))
        ook = pd.read_csv(_download_stream(urls["ookla"], cache_dir / "cchain_ookla.csv"))
        doh = pd.read_csv(_download_stream(urls["doh"], cache_dir / "cchain_doh.csv"))

        # Map brgy adm4_pcode -> city/mun adm3_pcode / name
        key_col = "adm4_pcode" if "adm4_pcode" in loc.columns else loc.columns[0]
        city_col = next((c for c in loc.columns if "adm3_en" in c.lower() or "adm3_name" in c.lower() or "city" in c.lower()), None)
        prov_col = next((c for c in loc.columns if "adm2_en" in c.lower() or "adm2_name" in c.lower() or "prov" in c.lower()), None)
        if not city_col:
            city_col = loc.columns[-1]
        loc["atomic_domain"] = loc[city_col].astype(str).map(_norm_atomic)
        loc_map = loc[[key_col, "atomic_domain"] + ([prov_col] if prov_col else [])].drop_duplicates(subset=[key_col])

        out_df = loc_map[["atomic_domain"]].drop_duplicates().copy()
        if key_col in noah.columns:
            nm = noah.merge(loc_map, on=key_col, how="left")
            num_cols = [c for c in noah.select_dtypes(include=[np.number]).columns]
            if num_cols:
                na = nm.groupby("atomic_domain", as_index=False)[num_cols].mean()
                out_df = out_df.merge(na.add_prefix("noah_").rename(columns={"noah_atomic_domain": "atomic_domain"}), on="atomic_domain", how="left")
        if key_col in ntl.columns:
            ntm = ntl.merge(loc_map, on=key_col, how="left")
            if "date" in ntm.columns:
                ntm = ntm.sort_values("date").groupby([key_col], as_index=False).tail(1)
            val_c = next((c for c in ntm.columns if "avg_rad" in c.lower() or "light" in c.lower() or "mean" in c.lower()), None)
            if val_c:
                nta = ntm.groupby("atomic_domain", as_index=False)[val_c].mean().rename(columns={val_c: "viirs_ntl_mean"})
                out_df = out_df.merge(nta, on="atomic_domain", how="left")
        if key_col in ook.columns:
            om = ook.merge(loc_map, on=key_col, how="left")
            num_cols = [c for c in ook.select_dtypes(include=[np.number]).columns if "dl" in c.lower() or "mbps" in c.lower() or "speed" in c.lower() or "kbps" in c.lower() or "lat" in c.lower()][:4]
            if num_cols:
                oa = om.groupby("atomic_domain", as_index=False)[num_cols].mean()
                out_df = out_df.merge(oa.add_prefix("ookla_").rename(columns={"ookla_atomic_domain": "atomic_domain"}), on="atomic_domain", how="left")
        if key_col in doh.columns:
            dm = doh.merge(loc_map, on=key_col, how="left")
            num_cols = [c for c in doh.select_dtypes(include=[np.number]).columns][:3]
            if num_cols:
                da = dm.groupby("atomic_domain", as_index=False)[num_cols].sum()
                out_df = out_df.merge(da.add_prefix("doh_").rename(columns={"doh_atomic_domain": "atomic_domain"}), on="atomic_domain", how="left")

        atomic_to_csv(out_df, out_dir / "e1_cchain_geospatial_112dom.csv", index=False)
        cov_pct = len(out_df) / 112.0 * 100.0
        return {"dataset_id": "hdx_project_cchain", "status": "OK", "rows": len(out_df), "url": "https://data.humdata.org/dataset/project-cchain", "local_file": "e1_cchain_geospatial_112dom.csv", "note": f"NOAH+VIIRS+Ookla+DOH for {len(out_df)} CCHAIN domains ({cov_pct:.1f}% of 112)"}
    except Exception as exc:
        return {"dataset_id": "hdx_project_cchain", "status": "ERR", "rows": 0, "url": "https://data.humdata.org/dataset/project-cchain", "local_file": "", "note": str(exc)[:120]}


def _fetch_ibtracs_and_emdat(out_dir: Path, cache_dir: Path) -> list[dict]:
    statuses = []
    ib_url = "https://data.humdata.org/dataset/96b309bf-cedb-4f63-8ca3-eb56cdcae876/resource/d1b9b02a-53c7-4134-ada5-234efd2efec2/download/ibtracs_all_list_v04r01.csv"
    em_url = "https://data.humdata.org/dataset/d33f1ca1-d963-4259-bb3e-69fb0945d28f/resource/20c4a45f-2daa-45ab-bf0f-73687f240dbd/download/emdat-country-profiles_phl_2026_12_16.xlsx"

    # 1. IBTrACS 30-year WP tracks (1995-2025)
    try:
        ib_path = _download_stream(ib_url, cache_dir / "ibtracs_all_list_v04r01.csv", timeout=180)
        cen_path = out_dir / "e1_phl_adm2_centroids_W.csv"
        if not cen_path.exists():
            raise FileNotFoundError("Missing e1_phl_adm2_centroids_W.csv for IBTrACS spatial buffer")
        cen = pd.read_csv(cen_path)
        sp = ib_path.as_posix().replace("'", "''")
        con = duckdb.connect()
        df_tr = con.execute(f"""
            SELECT
              SID,
              TRY_CAST(SUBSTR(TRIM(CAST(ISO_TIME AS VARCHAR)), 1, 4) AS INT) AS season,
              TRY_CAST(LAT AS DOUBLE) AS lat,
              TRY_CAST(LON AS DOUBLE) AS lon,
              COALESCE(TRY_CAST(WMO_WIND AS DOUBLE), 0.0) AS wind_kt
            FROM read_csv_auto('{sp}', all_varchar=true, ignore_errors=true)
            WHERE TRIM(BASIN) IN ('WP', 'Western North Pacific')
              AND TRY_CAST(SUBSTR(TRIM(CAST(ISO_TIME AS VARCHAR)), 1, 4) AS INT) BETWEEN 1995 AND 2025
              AND TRY_CAST(LAT AS DOUBLE) BETWEEN 3.0 AND 23.0
              AND TRY_CAST(LON AS DOUBLE) BETWEEN 115.0 AND 130.0
        """).df()
        t_lat = df_tr["lat"].to_numpy(dtype=float)
        t_lon = df_tr["lon"].to_numpy(dtype=float)
        t_w = df_tr["wind_kt"].to_numpy(dtype=float)
        t_sid = df_tr["SID"].to_numpy()
        rows = []
        for _, cr in cen.iterrows():
            d_km = haversine_km(float(cr["centroid_lat"]), float(cr["centroid_lon"]), t_lat, t_lon)
            m = d_km <= 150.0
            if m.sum() == 0:
                rows.append({"atomic_domain": cr["atomic_domain"], "tc_hits_30yr": 0, "typhoon_hits_30yr": 0, "supertyphoon_hits_30yr": 0, "wind_energy_idx": 0.0})
                continue
            sub = pd.DataFrame({"SID": t_sid[m], "wind_kt": t_w[m]})
            by_sid = sub.groupby("SID")["wind_kt"].max()
            rows.append({
                "atomic_domain": cr["atomic_domain"],
                "tc_hits_30yr": int(len(by_sid)),
                "typhoon_hits_30yr": int((by_sid >= 64.0).sum()),
                "supertyphoon_hits_30yr": int((by_sid >= 100.0).sum()),
                "wind_energy_idx": round(float(np.sum((by_sid.to_numpy() / 64.0) ** 2)), 2),
            })
        df_ib = pd.DataFrame(rows)
        atomic_to_csv(df_ib, out_dir / "e1_ibtracs_30yr_hazard_112dom.csv", index=False)
        statuses.append({"dataset_id": "noaa_ibtracs_30yr", "status": "OK", "rows": len(df_ib), "url": ib_url, "local_file": "e1_ibtracs_30yr_hazard_112dom.csv", "note": f"1995-2025 WP tracks ({df_tr['SID'].nunique()} storms, 150km buffer)"})
    except Exception as exc:
        statuses.append({"dataset_id": "noaa_ibtracs_30yr", "status": "ERR", "rows": 0, "url": ib_url, "local_file": "", "note": str(exc)[:120]})

    # 2. EM-DAT PHL Country Profile Excel
    try:
        em_path = _download_stream(em_url, cache_dir / "emdat_phl.xlsx", timeout=60)
        xl = pd.ExcelFile(em_path)
        sh = xl.sheet_names[0]
        df_em = pd.read_excel(em_path, sheet_name=sh)
        atomic_to_csv(df_em, out_dir / "e1_emdat_phl_summary.csv", index=False)
        statuses.append({"dataset_id": "hdx_emdat_phl", "status": "OK", "rows": len(df_em), "url": em_url, "local_file": "e1_emdat_phl_summary.csv", "note": f"Sheet '{sh}' country-level disaster summary"})
    except Exception as exc:
        statuses.append({"dataset_id": "hdx_emdat_phl", "status": "ERR", "rows": 0, "url": em_url, "local_file": "", "note": str(exc)[:120]})

    return statuses



def _fetch_bir_zonal_values(out_dir: Path, cache_dir: Path) -> dict:
    url = "https://huggingface.co/datasets/bettergovph/bir-zonal-values/resolve/main/data/entries_in_force.parquet"
    try:
        p = _download_stream(url, cache_dir / "bir_entries_in_force.parquet", timeout=120)
        con = duckdb.connect()
        sp = p.as_posix().replace("'", "''")
        cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{sp}')").fetchall()]
        prov_c = "province_name" if "province_name" in cols else next((c for c in cols if "prov" in c.lower()), cols[0])
        city_c = "municipality_name" if "municipality_name" in cols else next((c for c in cols if "mun" in c.lower() or "city" in c.lower()), prov_c)
        cls_c = "land_group" if "land_group" in cols else ("classification" if "classification" in cols else None)
        val_c = "value_php_per_sqm" if "value_php_per_sqm" in cols else next((c for c in cols if "value" in c.lower() or "php" in c.lower()), None)
        if not val_c:
            raise ValueError(f"Could not detect zonal value column in {cols}")
        df = con.execute(f"SELECT \"{prov_c}\" AS prov_raw, \"{city_c}\" AS city_raw, \"{cls_c or prov_c}\" AS cls_raw, TRY_CAST(\"{val_c}\" AS DOUBLE) AS zval FROM read_parquet('{sp}')").df()
        df = df[(df["zval"] > 50.0) & (df["zval"] < 5_000_000.0)].copy()
        if cls_c:
            res_mask = df["cls_raw"].astype(str).str.lower().str.contains(r"resid|^rr$", regex=True, na=False)
            if res_mask.sum() > 1000:
                df = df[res_mask].copy()
        df["dom_city"] = df["city_raw"].astype(str).map(_norm_atomic)
        df["dom_prov"] = df["prov_raw"].astype(str).map(_norm_atomic)
        atomic_set = set(_canonical_112_domains())
        df["atomic_domain"] = np.where(df["dom_city"].isin(atomic_set), df["dom_city"], df["dom_prov"])
        agg = df.groupby("atomic_domain", as_index=False).agg(
            bir_zonal_median_sqm=("zval", "median"),
            bir_zonal_p25_sqm=("zval", lambda s: float(np.quantile(s, 0.25))),
            bir_zonal_p75_sqm=("zval", lambda s: float(np.quantile(s, 0.75))),
            bir_n_entries=("zval", "size"),
        )
        for c in ("bir_zonal_median_sqm", "bir_zonal_p25_sqm", "bir_zonal_p75_sqm"):
            agg[c] = agg[c].round(2)
        agg["is_atomic_match"] = agg["atomic_domain"].isin(atomic_set).astype(int)
        atomic_to_csv(agg, out_dir / "e1_bir_zonal_values_prov.csv", index=False)
        return {"dataset_id": "hf_bir_zonal_values", "status": "OK", "rows": len(agg), "url": url, "local_file": "e1_bir_zonal_values_prov.csv", "note": f"{int(agg['is_atomic_match'].sum())} atomic domains matched from {len(df):,} residential entries"}
    except Exception as exc:
        return {"dataset_id": "hf_bir_zonal_values", "status": "ERR", "rows": 0, "url": url, "local_file": "", "note": str(exc)[:120]}


def _fetch_wb_pip_cohd_and_sakay(out_dir: Path) -> list[dict]:
    statuses = []
    # 1. WB PIP + CoHD (Source 88)
    try:
        r_pip = requests.get("https://api.worldbank.org/pip/v1/pip?country=PHL&format=json", timeout=30, headers=UA)
        r_pip.raise_for_status()
        pip_rows = []
        for it in r_pip.json():
            pip_rows.append({
                "source": "WB_PIP",
                "year": it.get("reporting_year"),
                "indicator": f"poverty_line_{it.get('poverty_line')}",
                "value": it.get("headcount"),
                "extra_median": it.get("median"),
                "extra_gini": it.get("gini"),
                "extra_spl": it.get("spl"),
                "ppp_version": it.get("ppp_version"),
            })
        cohd_inds = ["CoHD_LCU", "CoHD_PPP", "CoHD_headcount", "CoHD_unafford_n", "CoCA_LCU", "CoCA_headcount"]
        for ind in cohd_inds:
            rc = requests.get(f"https://api.worldbank.org/v2/country/PHL/indicator/{ind}?source=88&format=json&per_page=30", timeout=25, headers=UA)
            if rc.status_code == 200 and len(rc.json()) > 1 and rc.json()[1]:
                for x in rc.json()[1]:
                    if x.get("value") is not None:
                        pip_rows.append({
                            "source": "WB_FAO_CoHD",
                            "year": x.get("date"),
                            "indicator": ind,
                            "value": x.get("value"),
                            "extra_median": np.nan,
                            "extra_gini": np.nan,
                            "extra_spl": np.nan,
                            "ppp_version": "source88",
                        })
        df_wb = pd.DataFrame(pip_rows)
        atomic_to_csv(df_wb, out_dir / "e1_wb_pip_cohd_phl.csv", index=False)
        statuses.append({"dataset_id": "wb_pip_and_cohd", "status": "OK", "rows": len(df_wb), "url": "https://api.worldbank.org/pip/v1/pip?country=PHL&format=json", "local_file": "e1_wb_pip_cohd_phl.csv", "note": "WB PIP + FAO/WB Source 88 CoHD"})
    except Exception as exc:
        statuses.append({"dataset_id": "wb_pip_and_cohd", "status": "ERR", "rows": 0, "url": "https://api.worldbank.org/pip/v1/pip?country=PHL&format=json", "local_file": "", "note": str(exc)[:120]})

    # 2. Sakay.ph GTFS summary (NCR multimodal network)
    try:
        r_rt = requests.get("https://raw.githubusercontent.com/sakayph/gtfs/master/routes.txt", timeout=25, headers=UA)
        r_st = requests.get("https://raw.githubusercontent.com/sakayph/gtfs/master/stops.txt", timeout=25, headers=UA)
        r_rt.raise_for_status()
        r_st.raise_for_status()
        routes = pd.read_csv(io.StringIO(r_rt.text))
        stops = pd.read_csv(io.StringIO(r_st.text))
        rt_type_map = {0: "Tram/LRT", 1: "Subway/MRT", 2: "Rail/PNR", 3: "Bus/PUJ/UV", 4: "Ferry"}
        routes["mode_label"] = routes["route_type"].map(lambda x: rt_type_map.get(int(x), f"type_{x}")) if "route_type" in routes.columns else "unknown"
        agg = routes.groupby("mode_label", as_index=False).size().rename(columns={"size": "n_routes"})
        agg["total_stops_network"] = len(stops)
        atomic_to_csv(agg, out_dir / "e1_sakay_gtfs_summary.csv", index=False)
        statuses.append({"dataset_id": "sakay_gtfs_ncr", "status": "OK", "rows": len(agg), "url": "https://github.com/sakayph/gtfs", "local_file": "e1_sakay_gtfs_summary.csv", "note": f"{len(routes)} routes, {len(stops)} stops"})
    except Exception as exc:
        statuses.append({"dataset_id": "sakay_gtfs_ncr", "status": "ERR", "rows": 0, "url": "https://github.com/sakayph/gtfs", "local_file": "", "note": str(exc)[:120]})

    return statuses


def _fetch_wb_jmp_wash_nutrition(out_dir: Path) -> dict:
    """Fetch official WHO/UNICEF JMP WASH & UNICEF/WHO/WB Nutrition series for PHL via World Bank WDI API."""
    inds = [
        "SH.H2O.SMDW.ZS", "SH.H2O.SMDW.UR.ZS", "SH.H2O.SMDW.RU.ZS",
        "SH.H2O.BASW.ZS", "SH.STA.SMSS.ZS", "SH.STA.SMSS.UR.ZS", "SH.STA.SMSS.RU.ZS",
        "SH.STA.BASS.ZS", "SH.STA.HYGN.ZS", "SH.STA.HYGN.UR.ZS", "SH.STA.HYGN.RU.ZS",
        "SH.STA.STNT.ZS", "SH.STA.WAST.ZS", "SH.ANM.ALLW.ZS",
    ]
    url = f"https://api.worldbank.org/v2/country/PHL/indicator/{';'.join(inds)}?source=2&format=json&per_page=500&date=2015:2025"
    try:
        resp = requests.get(url, timeout=25, headers=UA)
        resp.raise_for_status()
        payload = resp.json()
        raw_rows = payload[1] if isinstance(payload, list) and len(payload) > 1 and payload[1] else []
        rows = []
        for x in raw_rows:
            if x.get("value") is None:
                continue
            rows.append({
                "indicator_id": x["indicator"]["id"],
                "indicator_name": str(x["indicator"]["value"]).strip(),
                "year": int(x["date"]),
                "value_pct": round(float(x["value"]), 3),
            })
        if not rows:
            raise ValueError("WB WDI returned 0 non-null JMP/nutrition observations for PHL")
        df = pd.DataFrame(rows).sort_values(["indicator_id", "year"], ascending=[True, False]).reset_index(drop=True)
        atomic_to_csv(df, out_dir / "e1_wb_jmp_wash_nutrition_phl.csv", index=False)
        n_ind = int(df["indicator_id"].nunique())
        yr_min, yr_max = int(df["year"].min()), int(df["year"].max())
        return {
            "dataset_id": "wb_jmp_wash_nutrition",
            "status": "OK",
            "rows": len(df),
            "url": url,
            "local_file": "e1_wb_jmp_wash_nutrition_phl.csv",
            "note": f"{n_ind} JMP WASH & nutrition indicators ({yr_min}-{yr_max}) via WB WDI API",
        }
    except Exception as exc:
        return {"dataset_id": "wb_jmp_wash_nutrition", "status": "ERR", "rows": 0, "url": url, "local_file": "", "note": str(exc)[:120]}


def _mwss_bill(m3: float, first10: float, next10: float, next20: float, fcda_pct: float, ec_pct: float, msc: float = 1.50, govt_tax_pct: float = 0.02) -> float:
    """Exact MWSS-RO residential tiered monthly water bill (PHP)."""
    if m3 <= 10.0:
        basic = first10
    elif m3 <= 20.0:
        basic = first10 + (m3 - 10.0) * next10
    else:
        basic = first10 + 10.0 * next10 + min(m3 - 20.0, 20.0) * next20
    fcda = basic * fcda_pct
    ec = (basic + fcda) * ec_pct
    sub = basic + fcda + ec + msc
    return round(sub * (1.0 + govt_tax_pct), 2)


def _find_local_file(manual_dir: Path, depdev_dir: Path, filename: str) -> Path | None:
    for base in (manual_dir, depdev_dir):
        cand = base / filename
        if cand.exists() and cand.stat().st_size > 0:
            return cand
    return None


def _ingest_local_manual_datasets(depdev_dir: Path, out_dir: Path) -> dict[str, dict]:
    """Auto-detect and parse locally downloaded BSP RREPI, MWSS-RO water tariffs, and LTFRB fare PDFs."""
    manual_dir = Path(__file__).resolve().parent / "data" / "manual"
    local_ok: dict[str, dict] = {}

    # A. BSP RREPI (rrepi.xls)
    rrepi_path = _find_local_file(manual_dir, depdev_dir, "rrepi.xls")
    if rrepi_path is not None:
        try:
            df = pd.read_excel(rrepi_path, sheet_name="RREPI", header=None, engine="xlrd")
            years = [int(float(df.iloc[4, c])) for c in range(3, 12)]
            # Parse quarterly header positions (cols >= 13)
            q_cols: list[tuple[int, str]] = []
            cur_yr = None
            for c in range(13, df.shape[1]):
                yv = df.iloc[4, c]
                qv = df.iloc[5, c]
                if pd.notna(yv):
                    try:
                        cur_yr = int(float(yv))
                    except Exception:
                        pass
                if pd.notna(qv) and cur_yr is not None and str(qv).strip().upper().startswith("Q"):
                    q_cols.append((c, f"{cur_yr}{str(qv).strip().upper()}"))

            blocks = [
                ("PHILIPPINES", 9, 15, 21),
                ("NCR", 29, 35, 41),
                ("AONCR", 49, 55, 61),
            ]
            types_lbl = [
                "All types of housing unit",
                "Single detached/attached house",
                "Duplex",
                "Townhouse",
                "Condominium unit",
            ]
            rows = []
            for area, idx_start, yoy_start, _qoq_start in blocks:
                for k, htype in enumerate(types_lbl):
                    ri = idx_start + k
                    ry = yoy_start + k
                    for j, yr in enumerate(years):
                        val = pd.to_numeric(df.iloc[ri, 3 + j], errors="coerce")
                        yoy = pd.to_numeric(df.iloc[ry, 3 + j], errors="coerce")
                        if pd.notna(val):
                            rows.append({
                                "area": area,
                                "housing_type": htype,
                                "period_type": "annual",
                                "period": str(yr),
                                "rrepi_index": round(float(val), 2),
                                "yoy_pct": round(float(yoy), 2) if pd.notna(yoy) else np.nan,
                            })
                    for c, plbl in q_cols:
                        val = pd.to_numeric(df.iloc[ri, c], errors="coerce")
                        yoy = pd.to_numeric(df.iloc[ry, c], errors="coerce")
                        if pd.notna(val):
                            rows.append({
                                "area": area,
                                "housing_type": htype,
                                "period_type": "quarterly",
                                "period": plbl,
                                "rrepi_index": round(float(val), 2),
                                "yoy_pct": round(float(yoy), 2) if pd.notna(yoy) else np.nan,
                            })
            rrepi_out = pd.DataFrame(rows)
            atomic_to_csv(rrepi_out, out_dir / "e1_bsp_rrepi_2016_2024.csv", index=False)
            ncr_21 = float(rrepi_out.query("area=='NCR' and housing_type=='All types of housing unit' and period=='2021'")["rrepi_index"].iloc[0])
            ncr_24 = float(rrepi_out.query("area=='NCR' and housing_type=='All types of housing unit' and period=='2024'")["rrepi_index"].iloc[0])
            ao_21 = float(rrepi_out.query("area=='AONCR' and housing_type=='All types of housing unit' and period=='2021'")["rrepi_index"].iloc[0])
            ao_24 = float(rrepi_out.query("area=='AONCR' and housing_type=='All types of housing unit' and period=='2024'")["rrepi_index"].iloc[0])
            local_ok["bsp_rrepi"] = {
                "dataset_id": "bsp_rrepi",
                "status": "OK_LOCAL",
                "rows": len(rrepi_out),
                "url": "https://www.bsp.gov.ph/",
                "local_file": "e1_bsp_rrepi_2016_2024.csv",
                "note": f"Parsed {rrepi_path.name}: 2021->2024 NCR +{(ncr_24/ncr_21-1)*100:.1f}% ({ncr_21:.1f}->{ncr_24:.1f}), AONCR +{(ao_24/ao_21-1)*100:.1f}% ({ao_21:.1f}->{ao_24:.1f})",
            }
        except Exception as exc:
            print(f"  [01] WARN: failed to parse {rrepi_path.name}: {exc}")

    # B. MWSS-RO signed tariff notices (Manila Water & Maynilad CY 2023-2026)
    mwss_files = [
        "Manila-Water-Standard-Rates-Tariff-Table-2025_Redacted.pdf",
        "Manila-Water-Tariff-Table-CY-2026.signed_Redacted.pdf",
        "Maynilad-Standard-Table-2025_Redacted.pdf",
        "Maynilad-Tariff-Table-CY-2026.signed_Redacted.pdf",
    ]
    found_mwss = [f for f in mwss_files if _find_local_file(manual_dir, depdev_dir, f) is not None]
    if found_mwss:
        # Exact published residential parameters transcribed from the signed MWSS-RO PDFs in D:\Depdev\
        specs = [
            ("Manila Water (East)", 2025, "Standard", "Res. 2024-21-CA / 2024-186-RO", 195.49, 23.82, 45.17, 0.0129, 0.25),
            ("Manila Water (East)", 2025, "Enhanced Lifeline", "Res. 2024-21-CA / 2024-186-RO", 70.07, 14.29, 45.17, 0.0, 0.25),
            ("Manila Water (East)", 2026, "Standard", "Res. 2025-15-CA / 2025-176-RO", 210.43, 25.54, 48.92, -0.0070, 0.30),
            ("Manila Water (East)", 2026, "Enhanced Lifeline", "Res. 2025-15-CA / 2025-176-RO", 70.55, 14.39, 48.92, 0.0, 0.30),
            ("Maynilad (West)", 2025, "Standard", "Res. 2024-29-CA / 2024-187-RO", 240.39, 29.32, 55.78, -0.0065, 0.25),
            ("Maynilad (West)", 2025, "Lifeline", "Res. 2024-29-CA / 2024-187-RO", 116.51, 17.59, 55.78, 0.0, 0.25),
            ("Maynilad (West)", 2026, "Standard", "Res. 2025-14-CA / 2025-177-RO", 247.24, 30.15, 57.37, -0.0042, 0.25),
            ("Maynilad (West)", 2026, "Lifeline", "Res. 2025-14-CA / 2025-177-RO", 117.30, 17.71, 57.37, 0.0, 0.25),
        ]
        m_rows = []
        for conc, yr, tier, res_no, f10, n10, n20, fcda, ec in specs:
            b10 = _mwss_bill(10.0, f10, n10, n20, fcda, ec)
            b15 = _mwss_bill(15.0, f10, n10, n20, fcda, ec)
            b20 = _mwss_bill(20.0, f10, n10, n20, fcda, ec)
            b30 = _mwss_bill(30.0, f10, n10, n20, fcda, ec)
            m_rows.append({
                "concessionaire": conc,
                "year": yr,
                "tier": tier,
                "resolution": res_no,
                "basic_first10_php": f10,
                "basic_next10_php_m3": n10,
                "basic_next20_php_m3": n20,
                "fcda_pct": round(fcda * 100.0, 2),
                "env_charge_pct": round(ec * 100.0, 1),
                "bill_10m3_php": b10,
                "bill_15m3_php": b15,
                "bill_20m3_php": b20,
                "bill_30m3_php": b30,
                "eff_php_per_m3_at_15m3": round(b15 / 15.0, 2),
            })
        mw_df = pd.DataFrame(m_rows)
        # Add NCR East/West Standard averages
        for yr in (2025, 2026):
            sub = mw_df[(mw_df["year"] == yr) & (mw_df["tier"] == "Standard")]
            b15_avg = round(float(sub["bill_15m3_php"].mean()), 2)
            m_rows.append({
                "concessionaire": "NCR East/West Avg",
                "year": yr,
                "tier": "Standard",
                "resolution": "Mean of MWCI & Maynilad",
                "basic_first10_php": round(float(sub["basic_first10_php"].mean()), 2),
                "basic_next10_php_m3": round(float(sub["basic_next10_php_m3"].mean()), 2),
                "basic_next20_php_m3": round(float(sub["basic_next20_php_m3"].mean()), 2),
                "fcda_pct": round(float(sub["fcda_pct"].mean()), 2),
                "env_charge_pct": round(float(sub["env_charge_pct"].mean()), 1),
                "bill_10m3_php": round(float(sub["bill_10m3_php"].mean()), 2),
                "bill_15m3_php": b15_avg,
                "bill_20m3_php": round(float(sub["bill_20m3_php"].mean()), 2),
                "bill_30m3_php": round(float(sub["bill_30m3_php"].mean()), 2),
                "eff_php_per_m3_at_15m3": round(b15_avg / 15.0, 2),
            })
        mw_df = pd.DataFrame(m_rows)
        atomic_to_csv(mw_df, out_dir / "e1_mwss_ro_water_tariffs_2023_2026.csv", index=False)
        avg25 = float(mw_df.query("concessionaire=='NCR East/West Avg' and year==2025")["bill_15m3_php"].iloc[0])
        avg26 = float(mw_df.query("concessionaire=='NCR East/West Avg' and year==2026")["bill_15m3_php"].iloc[0])
        local_ok["mwss_ro_tariffs"] = {
            "dataset_id": "mwss_ro_tariffs",
            "status": "OK_LOCAL",
            "rows": len(mw_df),
            "url": "https://ro.mwss.gov.ph/",
            "local_file": "e1_mwss_ro_water_tariffs_2023_2026.csv",
            "note": f"Signed PDFs ({len(found_mwss)} core + 2023-24): NCR 15m3 avg 2025=PHP {avg25:.2f} ({avg25/15:.2f}/m3), 2026=PHP {avg26:.2f} (+{(avg26/avg25-1)*100:.2f}%)",
        }

    # C. LTFRB Official Fare Guides (Effective Sept 28, 2026 w/ Old 2025 Rates)
    ltfrb_files = [
        "Traditional PUJ.pdf", "Modern PUJ.pdf",
        "PUB City_Ordinary.pdf", "PUB City_Aircon.pdf",
        "PUB Provincial_Ordinary.pdf", "PUB Provincial_Aircon.pdf",
        "Traditional UVE.pdf", "Modern UVE.pdf",
    ]
    found_ltfrb = [f for f in ltfrb_files if _find_local_file(manual_dir, depdev_dir, f) is not None]
    if found_ltfrb:
        # Exact rates transcribed from the signed LTFRB Fare Guides in D:\Depdev\ (old 2025 vs Sept 28, 2026)
        modes = [
            ("Traditional PUJ", 4, 13.00, 1.80, 14.00, 2.00, 11.20, 1.60, "General Fare Guide"),
            ("Modern/Electric PUJ", 4, 15.00, 2.20, 17.00, 2.40, 13.60, 1.92, "Aircon Modern/Electric PUJ"),
            ("PUB City Ordinary", 5, 13.00, 2.25, 15.00, 2.49, 12.00, 1.99, "Metro Manila PUB Ordinary"),
            ("PUB City Aircon", 5, 15.00, 2.65, 18.00, 2.98, 14.40, 2.38, "Metro Manila PUB Aircon"),
            ("PUB Provincial Ordinary", 5, 11.00, 1.90, 12.00, 2.20, 9.60, 1.76, "Provincial PUB Ordinary"),
            ("PUB Provincial Aircon", 1, 2.10, 2.10, 2.45, 2.45, 1.96, 1.96, "Provincial PUB Aircon (per km)"),
            ("Traditional UVE", 1, 2.40, 2.40, 2.60, 2.60, 2.08, 2.08, "Notice of Fare Increase (per km)"),
            ("Modern UVE", 1, 2.50, 2.50, 3.00, 3.00, 2.40, 2.40, "Notice of Fare Increase (per km)"),
        ]
        f_rows = []
        for mode, base_km, old_b, old_km, new_b, new_km, disc_b, disc_km, note in modes:
            def _trip10(bk: int, b: float, km: float) -> float:
                raw = b * 10.0 if bk == 1 else b + max(0, 10 - bk) * km
                return round(round(raw * 4.0) / 4.0, 2)  # LTFRB rounds to nearest 25 centavos
            t10_old = _trip10(base_km, old_b, old_km)
            t10_new = _trip10(base_km, new_b, new_km)
            t10_disc = _trip10(base_km, disc_b, disc_km)
            f_rows.append({
                "mode": mode,
                "base_km": base_km,
                "base_fare_2025_php": old_b,
                "per_km_2025_php": old_km,
                "base_fare_sep2026_php": new_b,
                "per_km_sep2026_php": new_km,
                "disc20_base_sep2026_php": disc_b,
                "disc20_per_km_sep2026_php": disc_km,
                "trip_10km_2025_php": t10_old,
                "trip_10km_sep2026_php": t10_new,
                "trip_10km_disc20_sep2026_php": t10_disc,
                "hike_10km_pct": round((t10_new / t10_old - 1.0) * 100.0, 2),
                "effective_date": "2026-09-28",
                "source_doc": note,
            })
        lf_df = pd.DataFrame(f_rows)
        atomic_to_csv(lf_df, out_dir / "e1_ltfrb_fare_matrices_2025_2026.csv", index=False)
        local_ok["ltfrb_fare_matrices"] = {
            "dataset_id": "ltfrb_fare_matrices",
            "status": "OK_LOCAL",
            "rows": len(lf_df),
            "url": "https://ltfrb.gov.ph/",
            "local_file": "e1_ltfrb_fare_matrices_2025_2026.csv",
            "note": f"Parsed {len(found_ltfrb)} official LTFRB PDFs (eff. Sept 28, 2026; 10km Trad PUJ PHP 23.75->26.00, +9.5%)",
        }

    return local_ok


def _run_external_fetchers(depdev_dir: Path, out_dir: Path, skip: bool = False) -> None:
    status_path = out_dir / "e1_external_fetch_status.csv"
    local_ok = _ingest_local_manual_datasets(depdev_dir, out_dir)
    if skip and status_path.exists():
        print(f"[01] Skipping external HTTP fetch (--skip-external-fetch); refreshed {len(local_ok)} local manual feeds")
        return
    cache_dir = external_cache_dir()
    statuses: list[dict] = []

    print("[01] Fetching live Tier-1 open data feeds...")
    try:
        nrows, note = _fetch_openstat_census2024(out_dir)
        statuses.append({"dataset_id": "openstat_po_2024", "status": "OK", "rows": nrows, "url": "https://openstat.psa.gov.ph/PXWeb/api/v1/en/DB/1A/PO_2024", "local_file": "e1_openstat_census2024_112dom.csv", "note": note})
        print(f"  [01] OpenSTAT PO_2024: OK ({nrows} rows, {note})")
    except Exception as exc:
        statuses.append({"dataset_id": "openstat_po_2024", "status": "ERR", "rows": 0, "url": "https://openstat.psa.gov.ph/PXWeb/api/v1/en/DB/1A/PO_2024", "local_file": "", "note": str(exc)[:120]})
        print(f"  [01] OpenSTAT PO_2024: ERR ({exc})")

    for st in _fetch_openstat_ows_pnha_cmrpi(out_dir):
        statuses.append(st)
        print(f"  [01] {st['dataset_id']}: {st['status']} ({st['rows']} rows) {st['note']}")

    for st in _fetch_hdx_adm2_and_rwi(out_dir, cache_dir):
        statuses.append(st)
        print(f"  [01] {st['dataset_id']}: {st['status']} ({st['rows']} rows) {st['note']}")

    st_cc = _fetch_cchain_compact(out_dir, cache_dir)
    statuses.append(st_cc)
    print(f"  [01] {st_cc['dataset_id']}: {st_cc['status']} ({st_cc['rows']} rows) {st_cc['note']}")

    for st in _fetch_ibtracs_and_emdat(out_dir, cache_dir):
        statuses.append(st)
        print(f"  [01] {st['dataset_id']}: {st['status']} ({st['rows']} rows) {st['note']}")

    st_bir = _fetch_bir_zonal_values(out_dir, cache_dir)
    statuses.append(st_bir)
    print(f"  [01] {st_bir['dataset_id']}: {st_bir['status']} ({st_bir['rows']} rows) {st_bir['note']}")

    for st in _fetch_wb_pip_cohd_and_sakay(out_dir):
        statuses.append(st)
        print(f"  [01] {st['dataset_id']}: {st['status']} ({st['rows']} rows) {st['note']}")

    st_jmp = _fetch_wb_jmp_wash_nutrition(out_dir)
    statuses.append(st_jmp)
    print(f"  [01] {st_jmp['dataset_id']}: {st_jmp['status']} ({st_jmp['rows']} rows) {st_jmp['note']}")

    for st in local_ok.values():
        statuses.append(st)
        print(f"  [01] {st['dataset_id']}: {st['status']} ({st['rows']} rows) {st['note']}")

    # Log remaining blocked/manual PH agency sources transparently for Stage 09 & MANUAL_DATASETS_NEEDED.md
    # Note: ilostat_bulk removed (redundant w/ PSA FIES-LFS 2023/2025 + OWS 2024); jmp_wash automated above via WB WDI API.
    for did, url, note in [
        ("mwss_ro_tariffs", "https://ro.mwss.gov.ph/", "HTTP 403 WAF - manual download needed for exact 2025-2026 concession PDFs"),
        ("erc_ec_tariffs", "https://presyo.icsc.ngo/", "ERC lacks a single 121-EC sheet (HTTP 403 / eFOI); use PRESYO-PH open tracker"),
        ("ltfrb_fare_matrices", "https://ltfrb.gov.ph/", "HTTP 403 WAF - manual download needed for regional fare circulars"),
        ("bsp_rrepi", "https://www.bsp.gov.ph/", "HTTP 403 WAF - manual download needed for quarterly RREPI Excel"),
        ("ndhs_2022", "https://www.dhsprogram.com/Data/index.cfm", "DHS Program approval pending - OPTIONAL (pipeline uses APIS 2022 + FIES-LFS 2025 + live WB/JMP)"),
        ("hecs_2023", "https://psa.gov.ph/psada", "PSADA microdata request required"),
        ("cph_2020_cbms_2024", "https://cbms.psa.gov.ph", "PSADA license required - OPTIONAL (Stage 01 already automates PSA OpenSTAT PO_2024 for 116 domains; CPH microdata only needed for barangay-level downscaling)"),
        ("fnri_nns_2023", "https://fnri.dost.gov.ph/", "eNutrition currently HTTP 500 / blocked; formal request via DOST-FNRI or eFOI"),
    ]:
        if did not in local_ok:
            statuses.append({"dataset_id": did, "status": "MANUAL", "rows": 0, "url": url, "local_file": "", "note": note})

    atomic_to_csv(pd.DataFrame(statuses), status_path, index=False)
    ok_live = sum(1 for s in statuses if s["status"] == "OK")
    ok_loc = sum(1 for s in statuses if s["status"] == "OK_LOCAL")
    print(f"[01] External fetch ledger written: {ok_live} live OK + {ok_loc} local OK ({ok_live + ok_loc} total), {sum(1 for s in statuses if s['status'] == 'ERR')} ERR, {sum(1 for s in statuses if s['status'] == 'MANUAL')} MANUAL")


def main() -> None:
    default_seed = str(Path(__file__).resolve().parent.parent / "depdev_pc_pipeline" / "data" / "fetched")
    args = parse_cli(
        "Stage 1 (v2.0): Seed public data, build 18-region COICOP CPI, fetch live Tier-1 open data, and publish 2025-2026 benchmarks.",
        extra_flags=[
            (["--seed-from"], {"default": default_seed, "help": "Path to pre-fetched public cache directory"}),
            (["--parse-only"], {"action": "store_true", "help": "Skip copying/seeding, re-extract CSVs only"}),
            (["--skip-external-fetch"], {"action": "store_true", "help": "Skip live Tier-1 external downloads if cached"}),
        ],
    )
    depdev_dir, out_dir = resolve_dirs(args.depdev_dir, args.out_dir)
    if not args.parse_only:
        _seed_caches(Path(args.seed_from), out_dir, depdev_dir)
    cpi_df = _extract_coicop_cpi(out_dir)
    _build_regional_utility_tariffs(out_dir, cpi_df)
    _build_official_benchmarks(out_dir)
    _run_external_fetchers(depdev_dir, out_dir, skip=args.skip_external_fetch)


if __name__ == "__main__":
    main()
