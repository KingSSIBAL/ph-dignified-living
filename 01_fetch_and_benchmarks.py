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
#   "pypdf>=4.0",
# ]
# ///
"""Stage 1 (v2.0): Seed public caches, extract 18-region COICOP CPI, fetch live Tier-1 open data, and publish 2025-2026 benchmarks."""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dls_io import (
    REGN_18_ORDER,
    REGN_SHORT_MAP,
    atomic_path,
    atomic_to_csv,
    external_cache_dir,
    parse_cli,
    resolve_dirs,
)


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
    13: (12.75, 29.98, "Meralco 2025 12-mo avg 150kWh NL=12.74/kWh (200kWh=12.70); signed MWSS-RO CY2025 15m3 all-in avg: MW 27.19/m3 (PHP 407.81), Maynilad 32.78/m3 (PHP 491.73)"),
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
from stage01_external import (
    fetch_bir_zonal_values,
    fetch_cchain_compact,
    fetch_hdx_adm2_and_rwi,
    fetch_ibtracs_and_emdat,
    fetch_openstat_census2024,
    fetch_openstat_ows_pnha_cmrpi,
    fetch_wb_jmp_wash_nutrition,
    fetch_wb_pip_cohd_and_sakay,
)
from stage01_manual import ingest_local_manual_datasets

def _seed_caches(seed_dir: Path, out_dir: Path, depdev_dir: Path) -> None:
    if seed_dir.exists():
        copied = 0
        for fname in SEED_FILES:
            src = seed_dir / fname
            dst = out_dir / fname
            if src.exists() and (not dst.exists() or dst.stat().st_size == 0):
                with atomic_path(dst) as tmp:
                    shutil.copy2(src, tmp)
                copied += 1
        print(f"[01] Seeded {copied} reference files from {seed_dir}")
    else:
        print(f"[01] Seed directory {seed_dir} not found; using existing files in {out_dir}")

    xlsx_src = depdev_dir / "1_2025 Full Year Official Poverty Statistics_30Oct2026_rev.xlsx"
    xlsx_dst = out_dir / "psa_2025_poverty.xlsx"
    if xlsx_src.exists() and not xlsx_dst.exists():
        with atomic_path(xlsx_dst) as tmp:
            shutil.copy2(xlsx_src, tmp)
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
        ("utility", "Meralco_2025_150kwh_nl_avg", 12.74, "PHP/kWh", "Exact 12-mo 2025 Meralco 150 kWh non-lifeline average (PHP 1,910.91/mo)", "Meralco Rates Archive (2025)"),
        ("utility", "Meralco_2025_200kwh_avg", 12.70, "PHP/kWh", "Exact 12-mo 2025 Meralco 200 kWh effective average (PHP 2,539.86/mo)", "Meralco Rates Archive (2025)"),
        ("utility", "Meralco_2026_200kwh_avg", 14.47, "PHP/kWh", "Exact 12-mo 2026 Meralco 200 kWh effective average (+13.96% vs 2025)", "Meralco Rates Archive (2026)"),
        ("utility", "Meralco_Dec2026_200kwh", 15.59, "PHP/kWh", "Dec 2026 Meralco 200 kWh (+22.76% vs 2025 avg; GC PHP 11.4943/kWh)", "Meralco Rates Archive (Dec 2026)"),
        ("utility", "NEA_2025_EC_res_pre_vat", 10.10, "PHP/kWh", "121 ECs residential implied rate (PHP 179.8B / 17,800 GWh; ~PHP 11.62 incl. ~11.4% eff. VAT + 0.37 UC/FiT-All)", "NEA 2025 Annual Report"),
        ("health", "PhilHealth_2025_benefit_exp_b", 323.56, "PHP B", "CY 2025 FS Benefit Expense (61.1% private claims; GAMOT PHP 0.051B)", "PhilHealth Stats & Charts 2025"),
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
        ("dls_floor", "DLS_cooling_urban_addon", 35.0, "kWh/mo", "Tropical thermal-comfort cooling sensitivity add-on (urban)", "Mastrucci et al. (2021)"),
        ("dls_floor", "DLS_cooling_rural_addon", 20.0, "kWh/mo", "Tropical thermal-comfort cooling sensitivity add-on (rural)", "Mastrucci et al. (2021)"),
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
def _run_external_fetchers(depdev_dir: Path, out_dir: Path, skip: bool = False) -> None:
    status_path = out_dir / "e1_external_fetch_status.csv"
    local_ok = ingest_local_manual_datasets(depdev_dir, out_dir)
    if skip and status_path.exists():
        prev = pd.read_csv(status_path)
        if "nea_ec_reports" in local_ok:
            m_erc = prev["dataset_id"] == "erc_ec_tariffs"
            prev.loc[m_erc, "note"] = "NEA 2024-2025 regional EC reports ingested (nea_ec_reports); ERC lacks a single 121-EC monthly sheet (HTTP 403 / eFOI); use PRESYO-PH open tracker"
        prev = prev[~prev["dataset_id"].isin(list(local_ok))]
        atomic_to_csv(pd.concat([prev, pd.DataFrame(list(local_ok.values()))], ignore_index=True), status_path, index=False)
        print(f"[01] Skipping external HTTP fetch (--skip-external-fetch); refreshed {len(local_ok)} local manual feeds")
        return
    cache_dir = external_cache_dir()
    statuses: list[dict] = []

    print("[01] Fetching live Tier-1 open data feeds...")
    try:
        nrows, note = fetch_openstat_census2024(out_dir)
        statuses.append({"dataset_id": "openstat_po_2024", "status": "OK", "rows": nrows, "url": "https://openstat.psa.gov.ph/PXWeb/api/v1/en/DB/1A/PO_2024", "local_file": "e1_openstat_census2024_112dom.csv", "note": note})
        print(f"  [01] OpenSTAT PO_2024: OK ({nrows} rows, {note})")
    except Exception as exc:
        statuses.append({"dataset_id": "openstat_po_2024", "status": "ERR", "rows": 0, "url": "https://openstat.psa.gov.ph/PXWeb/api/v1/en/DB/1A/PO_2024", "local_file": "", "note": str(exc)[:120]})
        print(f"  [01] OpenSTAT PO_2024: ERR ({exc})")

    for st in fetch_openstat_ows_pnha_cmrpi(out_dir):
        statuses.append(st)
        print(f"  [01] {st['dataset_id']}: {st['status']} ({st['rows']} rows) {st['note']}")

    for st in fetch_hdx_adm2_and_rwi(out_dir, cache_dir):
        statuses.append(st)
        print(f"  [01] {st['dataset_id']}: {st['status']} ({st['rows']} rows) {st['note']}")

    st_cc = fetch_cchain_compact(out_dir, cache_dir)
    statuses.append(st_cc)
    print(f"  [01] {st_cc['dataset_id']}: {st_cc['status']} ({st_cc['rows']} rows) {st_cc['note']}")

    for st in fetch_ibtracs_and_emdat(out_dir, cache_dir):
        statuses.append(st)
        print(f"  [01] {st['dataset_id']}: {st['status']} ({st['rows']} rows) {st['note']}")

    st_bir = fetch_bir_zonal_values(out_dir, cache_dir)
    statuses.append(st_bir)
    print(f"  [01] {st_bir['dataset_id']}: {st_bir['status']} ({st_bir['rows']} rows) {st_bir['note']}")

    for st in fetch_wb_pip_cohd_and_sakay(out_dir):
        statuses.append(st)
        print(f"  [01] {st['dataset_id']}: {st['status']} ({st['rows']} rows) {st['note']}")

    st_jmp = fetch_wb_jmp_wash_nutrition(out_dir)
    statuses.append(st_jmp)
    print(f"  [01] {st_jmp['dataset_id']}: {st_jmp['status']} ({st_jmp['rows']} rows) {st_jmp['note']}")

    for st in local_ok.values():
        statuses.append(st)
        print(f"  [01] {st['dataset_id']}: {st['status']} ({st['rows']} rows) {st['note']}")

    # Log remaining blocked/manual PH agency sources transparently for Stage 09 & MANUAL_DATASETS_NEEDED.md
    # Note: ilostat_bulk removed (redundant w/ PSA FIES-LFS 2023/2025 + OWS 2024); jmp_wash automated above via WB WDI API.
    for did, url, note in [
        ("mwss_ro_tariffs", "https://ro.mwss.gov.ph/", "HTTP 403 WAF - manual download needed for exact 2025-2026 concession PDFs"),
        ("erc_ec_tariffs", "https://presyo.icsc.ngo/", "NEA 2024-2025 regional EC reports ingested (nea_ec_reports); ERC lacks a single 121-EC monthly sheet (HTTP 403 / eFOI); use PRESYO-PH open tracker"),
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
    args = parse_cli(
        "Stage 1 (v2.0): Seed public data, build 18-region COICOP CPI, fetch live Tier-1 open data, and publish 2025-2026 benchmarks.",
        extra_flags=[
            (["--seed-from"], {"default": None, "help": "Optional path to pre-fetched public cache directory"}),
            (["--parse-only"], {"action": "store_true", "help": "Skip copying/seeding, re-extract CSVs only"}),
            (["--skip-external-fetch"], {"action": "store_true", "help": "Skip live Tier-1 external downloads if cached"}),
        ],
    )
    depdev_dir, out_dir = resolve_dirs(args.depdev_dir, args.out_dir)
    if not args.parse_only and args.seed_from:
        _seed_caches(Path(args.seed_from), out_dir, depdev_dir)
    cpi_df = _extract_coicop_cpi(out_dir)
    _build_regional_utility_tariffs(out_dir, cpi_df)
    _build_official_benchmarks(out_dir)
    _run_external_fetchers(depdev_dir, out_dir, skip=args.skip_external_fetch)


if __name__ == "__main__":
    main()
