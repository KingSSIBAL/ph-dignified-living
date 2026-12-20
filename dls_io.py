"""Canonical I/O, survey-weighted estimators, PAVA, and 2025 PH statutory tax engine for the Dignified Living Cost pipeline."""
from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

SCRIPT_DIR = Path(__file__).resolve().parent

# Official PSA national per-capita annual thresholds (FT, PT) in PHP
# Source: PSA 2025 Full Year Official Poverty Statistics (tab1 & tab3, PHILIPPINES row)
PSA_THRESH: dict[int, tuple[float, float]] = {
    2021: (20046.07, 28794.05),
    2023: (22994.18, 33295.99),
    2025: (24385.23, 35120.89),
}

# Canonical 18 Philippine regions (2025 PSGC / RA 12000 NIR=18, Sulu in Reg IX=9, BARMM=19)
REGN_18_ORDER: list[int] = [13, 14, 1, 2, 3, 4, 17, 5, 6, 18, 7, 8, 9, 10, 11, 12, 16, 19]

REGN_NAME_MAP: dict[int, tuple[str, ...]] = {
    1: ("ILOCOS",), 2: ("CAGAYAN VALLEY",), 3: ("CENTRAL LUZON",), 4: ("CALABARZON",),
    5: ("BICOL",), 6: ("WESTERN VISAYAS",), 7: ("CENTRAL VISAYAS",), 8: ("EASTERN VISAYAS",),
    9: ("ZAMBOANGA",), 10: ("NORTHERN MINDANAO",), 11: ("DAVAO REGION",), 12: ("SOCCSKSARGEN",),
    13: ("NATIONAL CAPITAL",), 14: ("CORDILLERA",), 15: ("BANGSAMORO",),
    16: ("CARAGA",), 17: ("MIMAROPA",), 18: ("NEGROS ISLAND",), 19: ("BANGSAMORO",),
}

REGN_SHORT_MAP: dict[int, str] = {
    1: "Ilocos", 2: "Cagayan Valley", 3: "Central Luzon", 4: "CALABARZON",
    5: "Bicol", 6: "W. Visayas", 7: "C. Visayas", 8: "E. Visayas",
    9: "Zamboanga", 10: "N. Mindanao", 11: "Davao", 12: "SOCCSKSARGEN",
    13: "NCR", 14: "CAR", 15: "BARMM", 16: "Caraga", 17: "MIMAROPA",
    18: "NIR", 19: "BARMM",
}

REGN_FULL_MAP: dict[int, str] = {
    13: "National Capital Region (NCR)",
    14: "Cordillera Administrative Region (CAR)",
    1: "Region I (Ilocos Region)",
    2: "Region II (Cagayan Valley)",
    3: "Region III (Central Luzon)",
    4: "Region IV-A (CALABARZON)",
    17: "MIMAROPA Region",
    5: "Region V (Bicol Region)",
    6: "Region VI (Western Visayas)",
    18: "Negros Island Region (NIR)",
    7: "Region VII (Central Visayas)",
    8: "Region VIII (Eastern Visayas)",
    9: "Region IX (Zamboanga Peninsula)",
    10: "Region X (Northern Mindanao)",
    11: "Region XI (Davao Region)",
    12: "Region XII (SOCCSKSARGEN)",
    16: "Region XIII (Caraga)",
    19: "Bangsamoro (BARMM)",
}

# Canonical PSA PSGC 2-digit W_PROV -> normalized tab16 province name
WPROV_TO_TAB16: dict[int, str] = {
    1: "ABRA", 2: "AGUSAN DEL NORTE", 3: "AGUSAN DEL SUR", 4: "AKLAN", 5: "ALBAY",
    6: "ANTIQUE", 7: "BASILAN", 8: "BATAAN", 9: "BATANES", 10: "BATANGAS",
    11: "BENGUET", 12: "BOHOL", 13: "BUKIDNON", 14: "BULACAN", 15: "CAGAYAN",
    16: "CAMARINES NORTE", 17: "CAMARINES SUR", 18: "CAMIGUIN", 19: "CAPIZ", 20: "CATANDUANES",
    21: "CAVITE", 22: "CEBU", 23: "DAVAO DEL NORTE", 24: "DAVAO DEL SUR", 25: "DAVAO ORIENTAL",
    26: "EASTERN SAMAR", 27: "IFUGAO", 28: "ILOCOS NORTE", 29: "ILOCOS SUR", 30: "ILOILO",
    31: "ISABELA", 32: "KALINGA", 33: "LA UNION", 34: "LAGUNA", 35: "LANAO DEL NORTE",
    36: "LANAO DEL SUR", 37: "LEYTE", 38: "MAGUINDANAO", 39: "NCR", 40: "MARINDUQUE",
    41: "MASBATE", 42: "MISAMIS OCCIDENTAL", 43: "MISAMIS ORIENTAL", 44: "MOUNTAIN PROVINCE",
    45: "NEGROS OCCIDENTAL", 46: "NEGROS ORIENTAL", 47: "COTABATO", 48: "NORTHERN SAMAR",
    49: "NUEVA ECIJA", 50: "NUEVA VIZCAYA", 51: "OCCIDENTAL MINDORO", 52: "ORIENTAL MINDORO",
    53: "PALAWAN", 54: "PAMPANGA", 55: "PANGASINAN", 56: "QUEZON", 57: "QUIRINO",
    58: "RIZAL", 59: "ROMBLON", 60: "SAMAR", 61: "SIQUIJOR", 62: "SORSOGON",
    63: "SOUTH COTABATO", 64: "SOUTHERN LEYTE", 65: "SULTAN KUDARAT", 66: "SULU",
    67: "SURIGAO DEL NORTE", 68: "SURIGAO DEL SUR", 69: "TARLAC", 70: "TAWI-TAWI",
    71: "ZAMBALES", 72: "ZAMBOANGA DEL NORTE", 73: "ZAMBOANGA DEL SUR",
    74: "NCR", 75: "NCR", 76: "NCR", 77: "AURORA", 78: "BILIRAN", 79: "GUIMARAS",
    80: "SARANGANI", 81: "APAYAO", 82: "DAVAO DE ORO", 83: "ZAMBOANGA SIBUGAY",
    85: "DINAGAT ISLANDS", 86: "DAVAO OCCIDENTAL",
    87: "MAGUINDANAO DEL NORTE", 88: "MAGUINDANAO DEL SUR",
    97: "ISABELA CITY", 98: "COTABATO CITY", 99: "COTABATO",
    301: "PAMPANGA", 302: "NEGROS OCCIDENTAL", 303: "BENGUET", 304: "AGUSAN DEL NORTE",
    305: "MISAMIS ORIENTAL", 306: "CEBU", 307: "DAVAO DEL SUR", 308: "SOUTH COTABATO",
    309: "LANAO DEL NORTE", 310: "ILOILO", 311: "CEBU", 312: "QUEZON", 313: "CEBU",
    314: "ZAMBALES", 315: "PALAWAN", 316: "LEYTE", 317: "ZAMBOANGA DEL SUR",
    901: "ISABELA CITY", 999: "COTABATO",
    **{c: "NCR" for c in range(801, 818)},
}

# Canonical PSA W_PROV -> atomic province/HUC domain label (112 domains in PSA tab2a / FIES-LFS 2025)
WPROV_TO_ATOMIC_DOMAIN: dict[int, str] = {
    **WPROV_TO_TAB16,
    39: "MANILA",
    74: "MANDALUYONG/MARIKINA/PASIG/QUEZON CITY",
    75: "CALOOCAN/MALABON/NAVOTAS/VALENZUELA",
    76: "LAS PINAS/MAKATI/MUNTINLUPA/PARANAQUE/PASAY/PATEROS/TAGUIG",
    301: "ANGELES CITY",
    302: "BACOLOD CITY",
    303: "BAGUIO CITY",
    304: "BUTUAN CITY",
    305: "CAGAYAN DE ORO CITY",
    306: "CEBU CITY",
    307: "DAVAO CITY",
    308: "GENERAL SANTOS CITY",
    309: "ILIGAN CITY",
    310: "ILOILO CITY",
    311: "LAPU-LAPU CITY",
    312: "LUCENA CITY",
    313: "MANDAUE CITY",
    314: "OLONGAPO CITY",
    315: "PUERTO PRINCESA CITY",
    316: "TACLOBAN CITY",
    317: "ZAMBOANGA CITY",
    801: "CITY OF MANILA",
    802: "CITY OF MANDALUYONG",
    803: "CITY OF MARIKINA",
    804: "CITY OF PASIG",
    805: "QUEZON CITY",
    806: "CITY OF SAN JUAN",
    807: "CITY OF CALOOCAN",
    808: "CITY OF MALABON",
    809: "CITY OF NAVOTAS",
    810: "CITY OF VALENZUELA",
    811: "CITY OF LAS PINAS",
    812: "CITY OF MAKATI",
    813: "CITY OF MUNTINLUPA",
    814: "CITY OF PARANAQUE",
    815: "PASAY CITY",
    816: "PATEROS",
    817: "CITY OF TAGUIG",
}


def wprov_to_atomic_domain(wprov: int) -> str:
    c = int(wprov)
    return WPROV_TO_ATOMIC_DOMAIN.get(c, WPROV_TO_TAB16.get(c, f"PROV_{c}"))


def external_cache_dir() -> Path:
    d = SCRIPT_DIR / "data" / "external_cache"
    d.mkdir(parents=True, exist_ok=True)
    return d


def atomic_write_json(obj, path: Path, indent: int = 2) -> None:
    tmp = _atomic_tmp(path)
    try:
        tmp.write_text(json.dumps(obj, indent=indent), encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def haversine_km(lat1, lon1, lat2, lon2) -> np.ndarray:
    """Vectorized great-circle distance in kilometers."""
    r = 6371.0088
    p1 = np.radians(np.asarray(lat1, dtype=float))
    p2 = np.radians(np.asarray(lat2, dtype=float))
    dp = p2 - p1
    dl = np.radians(np.asarray(lon2, dtype=float) - np.asarray(lon1, dtype=float))
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def resolve_dirs(depdev_dir: str | None = None, out_dir: str | None = None) -> tuple[Path, Path]:
    d_root = Path(depdev_dir).resolve() if depdev_dir else SCRIPT_DIR.parent
    o_dir = Path(out_dir).resolve() if out_dir else (SCRIPT_DIR / "data" / "fetched")
    o_dir.mkdir(parents=True, exist_ok=True)
    return d_root, o_dir


def parse_cli(desc: str, extra_flags: list[tuple] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--depdev-dir", default=None, help="Root folder containing PSA PUF CSVs (default: parent folder)")
    p.add_argument("--out-dir", default=None, help="Output folder for derived CSVs (default: data/fetched)")
    for args, kwargs in (extra_flags or []):
        p.add_argument(*args, **kwargs)
    return p.parse_args()


def _atomic_tmp(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    os.close(fd)
    return Path(tmp_name)


def atomic_to_csv(df: pd.DataFrame, path: Path, **kwargs) -> None:
    tmp = _atomic_tmp(path)
    try:
        df.to_csv(tmp, **kwargs)
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def atomic_write_text(text: str, path: Path, encoding: str = "utf-8") -> None:
    tmp = _atomic_tmp(path)
    try:
        tmp.write_text(text, encoding=encoding)
        os.replace(tmp, path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise


def sql_ident(name: str) -> str:
    return '"' + str(name).replace('"', '""') + '"'


def sql_path(path: Path) -> str:
    return path.as_posix().replace("'", "''")


def pick_col(cols: Iterable[str], aliases: Iterable[str], required: bool = True) -> str | None:
    cmap = {c.upper(): c for c in cols}
    for a in aliases:
        if a.upper() in cmap:
            return cmap[a.upper()]
    if required:
        raise KeyError(f"Required column not found; tried {list(aliases)} in {len(cmap)} columns")
    return None


def _all_csv_files(root: Path) -> list[Path]:
    if not root.exists():
        return []
    return sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() == ".csv")


def find_vol1(depdev_dir: Path, year: int) -> Path:
    yr_s = str(year)
    for p in _all_csv_files(depdev_dir):
        u = p.name.upper()
        if "DICT" in u or "METADATA" in u:
            continue
        if yr_s in u and "FIES" in u and any(tok in u for tok in ("VOL1", "VOL_1", "VOL 1", "VOLUME1", "VOLUME 1")):
            return p
    for p in sorted(depdev_dir.rglob("*")):
        if not p.is_file() or p.suffix.lower() != ".csv":
            continue
        u = p.name.upper()
        if "DICT" in u or "METADATA" in u:
            continue
        if yr_s in u and "FIES" in u and any(tok in u for tok in ("VOL1", "VOL_1", "VOL 1", "VOLUME1", "VOLUME 1")):
            return p
    raise FileNotFoundError(f"FIES {year} Vol. 1 CSV not found under {depdev_dir}")


def find_vol2(depdev_dir: Path, year: int) -> list[Path]:
    yr_s = str(year)
    hits: list[Path] = []
    for p in _all_csv_files(depdev_dir):
        u = p.name.upper()
        if "DICT" in u or "METADATA" in u or yr_s not in u:
            continue
        if any(tok in u for tok in ("VOL2", "VOL_2", "VOL 2", "VOLUME2", "VOLUME 2", "FOOD_EX", "NONFOOD")) and ("FIES" in u or year == 2021):
            hits.append(p)
    return sorted(set(hits))


def find_fies_lfs(depdev_dir: Path, year: int) -> tuple[Path, Path]:
    yr_s = str(year)
    f_hh, f_mem = None, None
    for p in _all_csv_files(depdev_dir):
        u = p.name.upper()
        if yr_s in u and "FIES" in u and "LFS" in u:
            if "SUMMARY" in u:
                f_hh = p
            elif "MEMBER" in u:
                f_mem = p
    if f_hh is None or f_mem is None:
        raise FileNotFoundError(f"Merged FIES-LFS {year} CSVs not found under {depdev_dir}")
    return f_hh, f_mem


def harmonize_regn_18(regn_arr: np.ndarray, wprov_arr: np.ndarray) -> np.ndarray:
    """Map FIES/APIS region code + W_PROV into exact 2025 18-region topology (NIR=18, Sulu->9, BARMM=19)."""
    r = np.asarray(regn_arr, dtype=int).copy()
    wp = np.asarray(wprov_arr, dtype=int)
    r[r == 15] = 19
    nir_mask = np.isin(wp, [45, 46, 61, 302])
    r[nir_mask] = 18
    r[wp == 66] = 9
    return r


def norm_prov_name(s: str) -> str:
    t = str(s).upper().strip()
    t = re.sub(r"\s*\(EXCLUDING.*?\)", "", t)
    t = re.sub(r"\s*R\d+\s*$", "", t)
    t = t.replace("\u00d1", "N").replace("MT.", "MOUNTAIN")
    t = t.replace("COTABATO (NORTH COTABATO)", "COTABATO").replace("SAMAR (WESTERN SAMAR)", "SAMAR")
    t = re.sub(r"\s+", " ", t)
    aliases = {
        "COMPOSTELA VALLEY": "DAVAO DE ORO",
        "NORTH COTABATO": "COTABATO",
        "WESTERN SAMAR": "SAMAR",
        "CITY OF ISABELA": "ISABELA CITY",
        "DAVAO (DAVAO DEL NORTE)": "DAVAO DEL NORTE",
        "SHARIFF KABUNSUAN": "MAGUINDANAO",
        "METRO MANILA": "NCR",
    }
    return aliases.get(t, t)


def load_tab16_thresholds(out_dir: Path) -> dict[str, dict[str, float]]:
    p = Path(out_dir) / "psa_tab16_prov_urb.csv"
    if not p.exists():
        raise FileNotFoundError(f"Missing {p}; run Stage 01 first.")
    df = pd.read_csv(p)
    out: dict[str, dict[str, float]] = {}
    for _, r in df.iterrows():
        key = norm_prov_name(r["prov_norm"])
        out[key] = {
            c: float(r[c]) if pd.notna(r[c]) else float("nan")
            for c in df.columns
            if c.startswith(("ft_", "pt_"))
        }
    return out


def attach_prov_urb_thresholds(df: pd.DataFrame, year: int, tab16_map: dict[str, dict[str, float]]) -> tuple[np.ndarray, np.ndarray]:
    yr2 = str(year)[-2:]
    ft_u_k, ft_r_k = f"ft_u_{yr2}", f"ft_r_{yr2}"
    pt_u_k, pt_r_k = f"pt_u_{yr2}", f"pt_r_{yr2}"
    wprov_arr = df["wprov"].to_numpy(dtype=int)
    urb_arr = df["urb"].to_numpy(dtype=int)
    ft_out = np.empty(len(df), dtype=float)
    pt_out = np.empty(len(df), dtype=float)
    missing: set[int] = set()
    for i in range(len(df)):
        wp = int(wprov_arr[i])
        nm = WPROV_TO_TAB16.get(wp)
        rec = tab16_map.get(nm) if nm else None
        if rec is None:
            missing.add(wp)
            ft_out[i] = float("nan")
            pt_out[i] = float("nan")
            continue
        if int(urb_arr[i]) == 1 or not np.isfinite(rec[pt_r_k]):
            ft_out[i] = rec[ft_u_k]
            pt_out[i] = rec[pt_u_k]
        else:
            ft_out[i] = rec[ft_r_k]
            pt_out[i] = rec[pt_r_k]
    if missing:
        raise KeyError(f"Unmapped FIES {year} W_PROV codes in tab16 lookup: {sorted(missing)}")
    return ft_out, pt_out


def load_nwpc_wages(out_dir: Path) -> pd.DataFrame:
    p = Path(out_dir) / "nwpc_regional_wages.csv"
    if not p.exists():
        raise FileNotFoundError(f"Missing {p}; run Stage 01 first.")
    return pd.read_csv(p)


def load_regional_lpg_2025(out_dir: Path) -> pd.DataFrame:
    p = Path(out_dir) / "doe_regional_lpg_2025.csv"
    if not p.exists():
        raise FileNotFoundError(f"Missing {p}; run Stage 01 first.")
    return pd.read_csv(p)


def load_wb_ppp(out_dir: Path, year: int = 2021, fallback: float = 19.63) -> float:
    f = Path(out_dir) / "wb_ppp_phl.csv"
    if not f.exists():
        return fallback
    try:
        df = pd.read_csv(f)
        ycol = next((c for c in df.columns if "year" in c.lower() or "date" in c.lower()), None)
        vcol = next((c for c in df.columns if "val" in c.lower() or "ppp" in c.lower()), None)
        if ycol and vcol:
            df[ycol] = pd.to_numeric(df[ycol], errors="coerce")
            df[vcol] = pd.to_numeric(df[vcol], errors="coerce")
            sub = df.dropna(subset=[ycol, vcol])
            hit = sub[sub[ycol].astype(int) == int(year)]
            if len(hit):
                return float(hit[vcol].iloc[0])
            if len(sub):
                return float(sub.sort_values(ycol)[vcol].iloc[-1])
    except Exception:
        pass
    return fallback


def load_fies_coicop(con, depdev_dir: Path, year: int) -> pd.DataFrame:
    """Load FIES Vol. 1 with full COICOP divisions using all_varchar=true + TRY_CAST."""
    f = find_vol1(depdev_dir, year)
    sp = sql_path(f)
    cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_csv_auto('{sp}', all_varchar=true, sample_size=5000)").fetchall()]
    qi = sql_ident

    def num_expr(aliases: list[str], alias: str, default: str = "0.0") -> str:
        c = pick_col(cols, aliases, required=False)
        if c:
            return f"COALESCE(TRY_CAST(TRIM(CAST({qi(c)} AS VARCHAR)) AS DOUBLE), {default}) AS {alias}"
        return f"{default} AS {alias}"

    c_seq = pick_col(cols, ["SEQ_NO", "SEQNO", "W_ID", "HHID"])
    c_reg = pick_col(cols, ["W_REGN", "REGN", "REGION"])
    c_reg_sulu = pick_col(cols, ["W_REGN_R9SULU"], required=False)
    c_wprov = pick_col(cols, ["W_PROV", "PROV"], required=False)
    c_rprov = pick_col(cols, ["RPROV", "W_PROV", "PROV"], required=False)
    c_psu = pick_col(cols, ["RPSU", "PSU"], required=False)
    c_urb = pick_col(cols, ["URB", "URBAN", "W_URB"])
    c_fsz = pick_col(cols, ["FSIZE", "MEM_CNT", "HHSIZE"])
    c_rf = pick_col(cols, ["RFACT", "W_RFACT"])
    c_memw = pick_col(cols, ["MEM_RFACT"], required=False)
    c_rfpop = pick_col(cols, ["RFACT_POP"], required=False)
    c_pc = pick_col(cols, ["PERCAPITA", "PCINC"], required=False)
    c_alc = pick_col(cols, ["ALCOHOL"], required=False)
    c_tob = pick_col(cols, ["TOBACCO"], required=False)

    alc_expr = f"COALESCE(TRY_CAST(TRIM(CAST({qi(c_alc)} AS VARCHAR)) AS DOUBLE), 0.0)" if c_alc else "0.0"
    tob_expr = f"COALESCE(TRY_CAST(TRIM(CAST({qi(c_tob)} AS VARCHAR)) AS DOUBLE), 0.0)" if c_tob else "0.0"

    sel = [
        f"TRIM(CAST({qi(c_seq)} AS VARCHAR)) AS seq_no",
        f"TRY_CAST(TRIM(CAST({qi(c_reg)} AS VARCHAR)) AS INTEGER) AS regn",
        (f"TRY_CAST(TRIM(CAST({qi(c_reg_sulu)} AS VARCHAR)) AS INTEGER)" if c_reg_sulu else f"TRY_CAST(TRIM(CAST({qi(c_reg)} AS VARCHAR)) AS INTEGER)") + " AS regn_r9sulu",
        (f"TRY_CAST(TRIM(CAST({qi(c_wprov)} AS VARCHAR)) AS INTEGER)" if c_wprov else "-1") + " AS wprov",
        (f"TRIM(CAST({qi(c_rprov)} AS VARCHAR))" if c_rprov else "'NA'") + " AS rprov",
        (f"TRIM(CAST({qi(c_psu)} AS VARCHAR))" if c_psu else "CAST(NULL AS VARCHAR)") + " AS rpsu",
        f"TRY_CAST(TRIM(CAST({qi(c_urb)} AS VARCHAR)) AS INTEGER) AS urb",
        f"TRY_CAST(TRIM(CAST({qi(c_fsz)} AS VARCHAR)) AS DOUBLE) AS fsize",
        f"TRY_CAST(TRIM(CAST({qi(c_rf)} AS VARCHAR)) AS DOUBLE) AS rfact",
        (f"TRY_CAST(TRIM(CAST({qi(c_memw)} AS VARCHAR)) AS DOUBLE)" if c_memw else "CAST(NULL AS DOUBLE)") + " AS mem_w_raw",
        (f"TRY_CAST(TRIM(CAST({qi(c_rfpop)} AS VARCHAR)) AS DOUBLE)" if c_rfpop else "CAST(NULL AS DOUBLE)") + " AS rfact_pop_raw",
        num_expr(["TOINC", "TOTINC"], "toinc", "NULL"),
        num_expr(["TOTEX", "TOTEXP"], "totex", "NULL"),
        (f"TRY_CAST(TRIM(CAST({qi(c_pc)} AS VARCHAR)) AS DOUBLE)" if c_pc else "CAST(NULL AS DOUBLE)") + " AS pcinc_raw",
        num_expr(["FOOD", "TFOOD", "FOOD_EX"], "food"),
        num_expr(["FOOD_HOME"], "food_home"),
        num_expr(["FOOD_OUTSIDE"], "food_outside"),
        f"({alc_expr} + {tob_expr}) AS alc_tob",
        num_expr(["CLOTH"], "cloth"),
        num_expr(["HOUSING_WATER"], "housing_water"),
        num_expr(["ACTRENT"], "actrent"),
        num_expr(["RENTVAL"], "rentval"),
        num_expr(["IMPUTED_RENT", "IMPRENT"], "imp_rent"),
        num_expr(["BIMPUTED_RENT"], "bimp_rent"),
        num_expr(["FURNISHING"], "furnishing"),
        num_expr(["HEALTH"], "health"),
        num_expr(["TRANSPORT"], "transport"),
        num_expr(["COMMUNICATION"], "communication"),
        num_expr(["RECREATION"], "recreation"),
        num_expr(["EDUCATION"], "education"),
        num_expr(["INSURANCE"], "insurance"),
        num_expr(["MISCELLANEOUS"], "miscellaneous"),
        num_expr(["DURABLE"], "durable"),
        num_expr(["OCCASION"], "occasion"),
        num_expr(["FOOD_ACCOM_SRVC"], "food_accom_srvc"),
        num_expr(["NFOOD"], "nfood"),
        num_expr(["WAGES"], "wages"),
        num_expr(["EAINC"], "eainc"),
        num_expr(["PENSION"], "pension"),
        num_expr(["CASH_ABROAD"], "cash_abroad"),
        num_expr(["CASH_DOMESTIC"], "cash_domestic"),
    ]

    df = con.execute(f"SELECT {', '.join(sel)} FROM read_csv_auto('{sp}', all_varchar=true, sample_size=20000)").df()
    mask = (df["fsize"] > 0) & (df["rfact"] > 0) & df["totex"].notna() & df["toinc"].notna() & (df["totex"] >= 0) & (df["toinc"] >= 0)
    df = df.loc[mask].copy()
    df["pop_w"] = df["rfact"] * df["fsize"]
    df["mem_w"] = np.where(np.isfinite(df["mem_w_raw"]) & (df["mem_w_raw"] > 0), df["mem_w_raw"], df["pop_w"])
    df["pcinc"] = np.where(np.isfinite(df["pcinc_raw"]), df["pcinc_raw"], df["toinc"] / df["fsize"])
    df["pcexp"] = df["totex"] / df["fsize"]
    df["regn_18"] = harmonize_regn_18(df["regn_r9sulu"].fillna(-1).to_numpy(), df["wprov"].fillna(-1).to_numpy())
    df["domain_id"] = df["regn"].fillna(-1).astype(int).astype(str) + "_" + df["rprov"].astype(str)
    if df["rpsu"].notna().all():
        df["psu_id"] = df["domain_id"] + "_" + df["rpsu"].astype(str)
    else:
        df["psu_id"] = df["seq_no"].astype(str)
    return df


def load_apis_2022_bundle(depdev_dir: Path) -> pd.DataFrame:
    """Safely load and merge APIS 2022 Household, Housing (RTI), WASH (RTJ), Social Prot/Disaster (RTG5), Member illness, and RTK."""
    d = Path(depdev_dir)
    hh_p = d / "APIS PUF 2022 Household Record.CSV"
    rti_p = d / "APIS PUF 2022 RTI - Housing.CSV"
    rtj_p = d / "APIS PUF 2022 RTJ - Water Sanitation and Hygiene.CSV"
    rtg5_p = d / "APIS PUF 2022 RTG5 - Social Protection - Philhealth, Children, Disaster Preparedness and Recovery.CSV"
    rtk_p = d / "APIS PUF 2022 RTK - Other Relevant Information.CSV"
    mem_p = d / "APIS PUF 2022 Member Record.CSV"

    hh = pd.read_csv(hh_p, low_memory=False)
    for c in ["REG", "HHID", "FSIZE", "CHLD_6_11", "CHLD_12_15", "EDUC_6_11", "EDUC_12_15", "H04_SEX", "H05_AGE", "H12_HGC", "URB", "RPSU", "RFACT"]:
        if c in hh.columns:
            hh[c] = pd.to_numeric(hh[c], errors="coerce")

    rti = pd.read_csv(rti_p, usecols=["REG", "HHID", "I1", "I2", "I3", "I4", "I5", "I6", "I7", "I8", "I9J", "I9K", "I9N", "I9BB", "I10"], low_memory=False)
    for c in rti.columns:
        rti[c] = pd.to_numeric(rti[c], errors="coerce")

    rtj = pd.read_csv(rtj_p, usecols=["REG", "HHID", "WS1", "WS3", "WS4", "WS7", "WS11A", "WS15", "HW2", "HW3"], low_memory=False)
    for c in rtj.columns:
        rtj[c] = pd.to_numeric(rtj[c], errors="coerce")

    rtg5_cols = ["REG", "HHID", "G13_PHEALTH", "G13A_ASSISTANCE", "G15_KIT", "G16_NAT_DISAS", "G16A_EVAC", "G16B_RECOV",
                 "G16C_HELP_A", "G16C_HELP_B", "G16C_HELP_C", "G16C_HELP_D", "G16C_HELP_E"]
    rtg5 = pd.read_csv(rtg5_p, usecols=rtg5_cols, low_memory=False)
    for c in rtg5.columns:
        rtg5[c] = pd.to_numeric(rtg5[c], errors="coerce")

    # Safe line-by-line parser for RTK because K8_OTHERS contains unquoted commas
    rows = []
    with rtk_p.open("r", encoding="utf-8", errors="replace") as fh:
        hdr = [h.strip() for h in fh.readline().rstrip("\r\n").split(",")]
        # Verify tail offsets from header
        k10_from_right = len(hdr) - hdr.index("K10")
        k11_from_right = len(hdr) - hdr.index("K11")
        for line in fh:
            line = line.rstrip("\r\n")
            if not line:
                continue
            parts = line.split(",")
            if len(parts) < 15:
                continue
            rows.append({
                "REG": parts[0].strip(),
                "HHID": parts[1].strip(),
                "K1": parts[2].strip(),
                "K3": parts[4].strip(),
                "K4": parts[5].strip(),
                "K5": parts[6].strip(),
                "K6": parts[7].strip(),
                "K10": parts[-k10_from_right].strip() if len(parts) >= k10_from_right else "",
                "K11": parts[-k11_from_right].strip() if len(parts) >= k11_from_right else "",
            })
    rtk = pd.DataFrame(rows)
    for c in rtk.columns:
        rtk[c] = pd.to_numeric(rtk[c], errors="coerce")
    if len(rtk) != len(hh):
        raise ValueError(f"APIS 2022 RTK row count {len(rtk)} != Household row count {len(hh)}")
    if not rtk["K5"].notna().all():
        n_miss = int(rtk["K5"].isna().sum())
        raise ValueError(f"APIS 2022 RTK has {n_miss} missing K5 values after safe parse")

    # Member-level health flags aggregated to HH
    mem = pd.read_csv(mem_p, usecols=["REG", "HHID", "C05_AGE", "D44_DISEASE", "D44_TIMES_ILL", "D47_DAYS_ILL"], low_memory=False)
    for c in mem.columns:
        mem[c] = pd.to_numeric(mem[c], errors="coerce")
    mem["has_chronic"] = (mem["D44_DISEASE"] == 1).astype(int)
    mem["has_ill"] = (mem["D44_TIMES_ILL"] == 1).astype(int)
    mem["days_ill"] = mem["D47_DAYS_ILL"].fillna(0).clip(lower=0, upper=31)
    mem["is_elderly_65"] = (mem["C05_AGE"] >= 65).astype(int)
    mem_hh = mem.groupby(["REG", "HHID"], as_index=False).agg(
        hh_any_chronic=("has_chronic", "max"),
        hh_any_ill=("has_ill", "max"),
        hh_days_ill=("days_ill", "sum"),
        hh_n_elderly65=("is_elderly_65", "sum"),
    )

    df = hh.merge(rti, on=["REG", "HHID"], how="left") \
           .merge(rtj, on=["REG", "HHID"], how="left") \
           .merge(rtg5, on=["REG", "HHID"], how="left") \
           .merge(rtk, on=["REG", "HHID"], how="left") \
           .merge(mem_hh, on=["REG", "HHID"], how="left")
    df["pop_w"] = df["RFACT"] * df["FSIZE"]
    df["regn_18"] = df["REG"].replace({15: 19}).astype(int)
    df["psu_id"] = df["REG"].astype(int).astype(str) + "_" + df["RPSU"].fillna(0).astype(int).astype(str)
    return df


def load_fies_lfs_2023_hh_and_members(con, depdev_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load Merged FIES-LFS 2023 harmonized to the exact 2025 schema (18-region PSGC RA 12000)."""
    f_hh, f_mem = find_fies_lfs(depdev_dir, 2023)
    sp_hh = sql_path(f_hh)
    sp_mem = sql_path(f_mem)

    q_mem = f"""
    SELECT
      TRIM(CAST(m.W_REGN AS VARCHAR)) AS w_regn_key,
      TRIM(CAST(m.W_PROV AS VARCHAR)) AS w_prov_key,
      TRIM(CAST(m.SEQ_NO AS VARCHAR)) AS seq_no,
      TRY_CAST(TRIM(CAST(h.W_REGN AS VARCHAR)) AS INT) AS regn_raw,
      TRY_CAST(TRIM(CAST(h.W_PROV AS VARCHAR)) AS INT) AS wprov,
      TRY_CAST(TRIM(CAST(h.URB AS VARCHAR)) AS INT) AS urb,
      TRY_CAST(TRIM(CAST(m.LC03_REL AS VARCHAR)) AS INT) AS rel,
      TRY_CAST(TRIM(CAST(m.LC04_SEX AS VARCHAR)) AS INT) AS sex,
      TRY_CAST(TRIM(CAST(m.LC05_AGE AS VARCHAR)) AS INT) AS age,
      TRY_CAST(TRIM(CAST(m.LC07_HGC_LEVEL AS VARCHAR)) AS INT) AS hgc_level,
      TRY_CAST(TRIM(CAST(m.LC07_GRADE AS VARCHAR)) AS INT) AS grade,
      TRY_CAST(TRIM(CAST(m.LC08_CURSCH AS VARCHAR)) AS INT) AS cursch,
      TRY_CAST(TRIM(CAST(m.NEWEMPSTAT AS VARCHAR)) AS INT) AS empstat,
      TRY_CAST(TRIM(CAST(m.LC23_PCLASS AS VARCHAR)) AS INT) AS pclass,
      TRY_CAST(TRIM(CAST(m.LC17_NATEM AS VARCHAR)) AS INT) AS natem,
      TRY_CAST(TRIM(CAST(m.LC14_PROCC AS VARCHAR)) AS INT) AS occ_raw,
      TRY_CAST(TRIM(CAST(m.LC16_PKB AS VARCHAR)) AS INT) AS ind_raw,
      TRY_CAST(TRIM(CAST(m.LC18_PNWHRS AS VARCHAR)) AS DOUBLE) AS nhrs_day,
      TRY_CAST(TRIM(CAST(m.LC25_PBASIC AS VARCHAR)) AS DOUBLE) AS daily_pay,
      TRY_CAST(TRIM(CAST(m.LC28_THOURS AS VARCHAR)) AS DOUBLE) AS thours_wk,
      COALESCE(TRY_CAST(TRIM(CAST(m.PWGTPRV AS VARCHAR)) AS DOUBLE), TRY_CAST(TRIM(CAST(h.RFACT AS VARCHAR)) AS DOUBLE)) AS pw
    FROM read_csv_auto('{sp_mem}', all_varchar=true) m
    INNER JOIN read_csv_auto('{sp_hh}', all_varchar=true) h
      ON TRIM(CAST(m.W_REGN AS VARCHAR)) = TRIM(CAST(h.W_REGN AS VARCHAR))
     AND TRIM(CAST(m.W_PROV AS VARCHAR)) = TRIM(CAST(h.W_PROV AS VARCHAR))
     AND TRIM(CAST(m.SEQ_NO AS VARCHAR)) = TRIM(CAST(h.SEQ_NO AS VARCHAR))
    """
    mdf = con.execute(q_mem).df()
    mdf["regn_18"] = harmonize_regn_18(mdf["regn_raw"].fillna(-1).to_numpy(), mdf["wprov"].fillna(-1).to_numpy())
    # Derive harmonized years of schooling proxy from LC07_HGC_LEVEL / LC07_GRADE
    lvl = mdf["hgc_level"].fillna(0).to_numpy(dtype=float)
    grd = mdf["grade"].fillna(0).to_numpy(dtype=float)
    # Approximate mapping: 0=none, 1=elem(0-6), 2=JHS(7-10), 3=SHS(11-12), 4/5=postsec/college(12-16)
    yrs = np.where(
        grd >= 10000,
        np.where(grd >= 60000, 14.0, np.where(grd >= 40000, 12.0, np.where(grd >= 34000, 12.0, np.where(grd >= 24000, 10.0, np.where(grd >= 10000, 6.0, 0.0))))),
        np.where(lvl == 1, 4.0, np.where(lvl == 2, 10.0, np.where(lvl == 3, 12.0, np.where(lvl >= 4, 14.0, 0.0)))),
    )
    mdf["yrs_school"] = yrs
    mdf["occ_major"] = np.where(mdf["occ_raw"].fillna(-1) >= 10, (mdf["occ_raw"].fillna(0) // 1000), mdf["occ_raw"].fillna(-1)).astype(int)
    mdf["ind_major"] = np.where(mdf["ind_raw"].fillna(-1) >= 100, (mdf["ind_raw"].fillna(0) // 100), mdf["ind_raw"].fillna(-1)).astype(int)

    q_hh = f"""
    WITH mr AS (
      SELECT
        TRIM(CAST(W_REGN AS VARCHAR)) AS w_regn_key,
        TRIM(CAST(W_PROV AS VARCHAR)) AS w_prov_key,
        TRIM(CAST(SEQ_NO AS VARCHAR)) AS seq_no,
        TRY_CAST(TRIM(CAST(LC03_REL AS VARCHAR)) AS INT) AS rel,
        TRY_CAST(TRIM(CAST(LC04_SEX AS VARCHAR)) AS INT) AS sex,
        TRY_CAST(TRIM(CAST(LC05_AGE AS VARCHAR)) AS INT) AS age,
        TRY_CAST(TRIM(CAST(LC07_HGC_LEVEL AS VARCHAR)) AS INT) AS hgc_level,
        TRY_CAST(TRIM(CAST(LC07_GRADE AS VARCHAR)) AS INT) AS grade,
        TRY_CAST(TRIM(CAST(LC08_CURSCH AS VARCHAR)) AS INT) AS cursch,
        TRY_CAST(TRIM(CAST(NEWEMPSTAT AS VARCHAR)) AS INT) AS emp,
        TRY_CAST(TRIM(CAST(LC23_PCLASS AS VARCHAR)) AS INT) AS pcls,
        TRY_CAST(TRIM(CAST(LC17_NATEM AS VARCHAR)) AS INT) AS nat,
        LEAST(GREATEST(COALESCE(TRY_CAST(TRIM(CAST(LC28_THOURS AS VARCHAR)) AS DOUBLE), 0.0), 0.0), 112.0) AS thrs
      FROM read_csv_auto('{sp_mem}', all_varchar=true)
    ),
    mh AS (
      SELECT
        w_regn_key, w_prov_key, seq_no,
        COUNT(*) AS n_mem,
        MAX(CASE WHEN rel=1 THEN age END) AS head_age,
        MAX(CASE WHEN rel=1 THEN CASE WHEN sex=2 THEN 1 ELSE 0 END END) AS head_female,
        MAX(CASE WHEN rel=1 THEN grade END) AS head_grade_raw,
        MAX(CASE WHEN rel=1 THEN hgc_level END) AS head_hgc_level,
        SUM(CASE WHEN sex=1 AND age >= 15 THEN 1 ELSE 0 END) AS n_men_15p,
        SUM(CASE WHEN sex=2 AND age >= 15 THEN 1 ELSE 0 END) AS n_women_15p,
        SUM(CASE WHEN sex=2 AND age BETWEEN 15 AND 49 THEN 1 ELSE 0 END) AS n_women_15_49,
        SUM(CASE WHEN sex=2 AND age >= 50 THEN 1 ELSE 0 END) AS n_women_50p,
        SUM(CASE WHEN age < 15 THEN 1 ELSE 0 END) AS n_children_lt15,
        SUM(CASE WHEN age < 6 THEN 1 ELSE 0 END) AS n_lt6,
        SUM(CASE WHEN age BETWEEN 6 AND 14 THEN 1 ELSE 0 END) AS n_6_14,
        SUM(CASE WHEN age BETWEEN 15 AND 17 THEN 1 ELSE 0 END) AS n_15_17,
        SUM(CASE WHEN age >= 65 THEN 1 ELSE 0 END) AS n_65p,
        SUM(CASE WHEN age BETWEEN 18 AND 64 THEN 1 ELSE 0 END) AS n_18_64,
        SUM(CASE WHEN emp=1 THEN 1 ELSE 0 END) AS n_emp,
        SUM(CASE WHEN emp=1 AND pcls IN (1,2) AND nat=1 THEN 1 ELSE 0 END) AS n_formal,
        SUM(CASE WHEN age >= 15 AND COALESCE(cursch, 2) <> 1 THEN thrs ELSE 0.0 END) AS sum_adult_hrs
      FROM mr
      GROUP BY 1, 2, 3
    )
    SELECT
      TRIM(CAST(h.W_REGN AS VARCHAR)) AS w_regn_key,
      TRIM(CAST(h.W_PROV AS VARCHAR)) AS w_prov_key,
      TRIM(CAST(h.SEQ_NO AS VARCHAR)) AS seq_no,
      TRY_CAST(TRIM(CAST(h.W_REGN AS VARCHAR)) AS INT) AS regn_raw,
      TRY_CAST(TRIM(CAST(h.W_PROV AS VARCHAR)) AS INT) AS wprov,
      TRIM(CAST(h.RPROV AS VARCHAR)) AS rprov,
      TRIM(CAST(h.RPSU AS VARCHAR)) AS rpsu,
      TRY_CAST(TRIM(CAST(h.URB AS VARCHAR)) AS INT) AS urb,
      TRY_CAST(TRIM(CAST(h.FSIZE AS VARCHAR)) AS DOUBLE) AS fsize,
      TRY_CAST(TRIM(CAST(h.RFACT AS VARCHAR)) AS DOUBLE) AS rfact,
      COALESCE(TRY_CAST(TRIM(CAST(h.MEM_RFACT AS VARCHAR)) AS DOUBLE), TRY_CAST(TRIM(CAST(h.RFACT AS VARCHAR)) AS DOUBLE) * TRY_CAST(TRIM(CAST(h.FSIZE AS VARCHAR)) AS DOUBLE)) AS mem_w,
      TRY_CAST(TRIM(CAST(h.TOINC AS VARCHAR)) AS DOUBLE) AS toinc,
      TRY_CAST(TRIM(CAST(h.TOTEX AS VARCHAR)) AS DOUBLE) AS totex,
      COALESCE(TRY_CAST(TRIM(CAST(h.FOOD AS VARCHAR)) AS DOUBLE), 0.0) AS food,
      COALESCE(TRY_CAST(TRIM(CAST(h.HEALTH AS VARCHAR)) AS DOUBLE), 0.0) AS health,
      COALESCE(TRY_CAST(TRIM(CAST(h.CLOTH AS VARCHAR)) AS DOUBLE), 0.0) AS cloth,
      COALESCE(TRY_CAST(TRIM(CAST(h.RENTVAL AS VARCHAR)) AS DOUBLE), 0.0) AS rentval,
      m.* EXCLUDE (w_regn_key, w_prov_key, seq_no)
    FROM read_csv_auto('{sp_hh}', all_varchar=true) h
    INNER JOIN mh m
      ON TRIM(CAST(h.W_REGN AS VARCHAR)) = m.w_regn_key
     AND TRIM(CAST(h.W_PROV AS VARCHAR)) = m.w_prov_key
     AND TRIM(CAST(h.SEQ_NO AS VARCHAR)) = m.seq_no
    WHERE TRY_CAST(TRIM(CAST(h.RFACT AS VARCHAR)) AS DOUBLE) > 0
      AND TRY_CAST(TRIM(CAST(h.FSIZE AS VARCHAR)) AS DOUBLE) > 0
      AND TRY_CAST(TRIM(CAST(h.TOINC AS VARCHAR)) AS DOUBLE) >= 0
      AND TRY_CAST(TRIM(CAST(h.TOTEX AS VARCHAR)) AS DOUBLE) > 0
    """
    hdf = con.execute(q_hh).df()
    hdf["regn_18"] = harmonize_regn_18(hdf["regn_raw"].fillna(-1).to_numpy(), hdf["wprov"].fillna(-1).to_numpy())
    hdf["domain_id"] = hdf["regn_18"].astype(str) + "_" + hdf["rprov"].astype(str)
    hdf["psu_id"] = hdf["domain_id"] + "_" + hdf["rpsu"].astype(str)
    hdf["pcinc"] = hdf["toinc"] / hdf["fsize"]
    hdf["pcexp"] = hdf["totex"] / hdf["fsize"]
    hg = hdf["head_grade_raw"].fillna(0).to_numpy(dtype=float)
    hl = hdf["head_hgc_level"].fillna(0).to_numpy(dtype=float)
    hdf["head_yrs_sch"] = np.where(
        hg >= 10000,
        np.where(hg >= 60000, 14.0, np.where(hg >= 40000, 12.0, np.where(hg >= 34000, 12.0, np.where(hg >= 24000, 10.0, np.where(hg >= 10000, 6.0, 0.0))))),
        np.where(hl == 1, 4.0, np.where(hl == 2, 10.0, np.where(hl == 3, 12.0, np.where(hl >= 4, 14.0, 0.0)))),
    )
    return hdf, mdf


# =============================================================================
# Survey-Weighted & Monotone Estimators
# =============================================================================
def fgt(y: np.ndarray, z: float | np.ndarray, w: np.ndarray, alpha: int = 0) -> float:
    y = np.asarray(y, dtype=float)
    w = np.asarray(w, dtype=float)
    z_arr = np.asarray(z, dtype=float)
    ok = np.isfinite(y) & np.isfinite(w) & (w > 0) & np.isfinite(z_arr) & (z_arr > 0)
    if not np.any(ok):
        return float("nan")
    yk, wk = y[ok], w[ok]
    zk = z_arr[ok] if z_arr.ndim > 0 else float(z_arr)
    wsum = float(np.sum(wk))
    if wsum <= 0:
        return float("nan")
    if alpha == 0:
        ind = (yk < zk).astype(float)
    else:
        gap = np.maximum(0.0, (zk - yk) / zk)
        ind = np.where(yk < zk, gap ** alpha, 0.0)
    return float(np.sum(wk * ind) / wsum)


def weighted_mean(vals, w) -> float:
    v = np.asarray(vals, dtype=float)
    wt = np.asarray(w, dtype=float)
    ok = np.isfinite(v) & np.isfinite(wt) & (wt > 0)
    if not np.any(ok):
        return float("nan")
    return float(np.sum(v[ok] * wt[ok]) / np.sum(wt[ok]))


def weighted_quantile(vals, q, w):
    v = np.asarray(vals, dtype=float)
    wt = np.asarray(w, dtype=float)
    m = np.isfinite(v) & np.isfinite(wt) & (wt > 0)
    if not np.any(m):
        return float("nan") if np.isscalar(q) else np.full_like(np.asarray(q, float), np.nan)
    uv, inv = np.unique(v[m], return_inverse=True)
    uwt = np.bincount(inv, weights=wt[m])
    cw = np.cumsum(uwt)
    p = (cw - 0.5 * uwt) / cw[-1]
    res = np.interp(q, p, uv)
    return float(res) if np.isscalar(q) else res


def weighted_corr(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> float:
    x, y, w = np.asarray(x, float), np.asarray(y, float), np.asarray(w, float)
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(w) & (w > 0)
    x, y, w = x[ok], y[ok], w[ok]
    ws = w.sum()
    if ws <= 0:
        return float("nan")
    mx, my = np.sum(w * x) / ws, np.sum(w * y) / ws
    vx = np.sum(w * (x - mx) ** 2) / ws
    vy = np.sum(w * (y - my) ** 2) / ws
    if vx <= 0 or vy <= 0:
        return float("nan")
    return float(np.sum(w * (x - mx) * (y - my)) / (ws * np.sqrt(vx * vy)))


def taylor_se_ratio(
    num: np.ndarray,
    den: np.ndarray,
    strata: np.ndarray,
    clusters: np.ndarray | None = None,
) -> float:
    """Stratified ultimate-cluster Taylor linearization SE for R = sum(num) / sum(den)."""
    num = np.asarray(num, dtype=float)
    den = np.asarray(den, dtype=float)
    st = np.asarray(strata)
    ok = np.isfinite(num) & np.isfinite(den)
    num, den, st = num[ok], den[ok], st[ok]
    tot_den = float(np.sum(den))
    if tot_den == 0:
        return float("nan")
    r_hat = float(np.sum(num) / tot_den)
    u = (num - r_hat * den) / tot_den
    if clusters is not None:
        cl = np.asarray(clusters)[ok]
        agg = pd.DataFrame({"st": st, "cl": cl, "u": u}).groupby(["st", "cl"], sort=False)["u"].sum()
        st_u = agg.index.get_level_values(0).to_numpy()
        u_vals = agg.to_numpy(dtype=float)
    else:
        st_u, u_vals = st, u
    var_sum = 0.0
    for s in np.unique(st_u):
        us = u_vals[st_u == s]
        n_s = len(us)
        if n_s > 1:
            var_sum += (n_s / (n_s - 1.0)) * float(np.sum((us - us.mean()) ** 2))
    return float(np.sqrt(max(var_sum, 0.0)))


def wls_clustered_se(X: np.ndarray, y: np.ndarray, w: np.ndarray, clusters: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Weighted Least Squares with exact cluster-robust CR1 sandwich covariance matrix."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.asarray(w, dtype=float)
    cl = np.asarray(clusters)
    n, k = X.shape
    sw = np.sqrt(w)
    Xw = X * sw[:, None]
    XtWX = Xw.T @ Xw
    bread = np.linalg.pinv(XtWX)
    beta = bread @ (Xw.T @ (y * sw))
    resid = y - X @ beta
    scores = X * (w * resid)[:, None]
    # Aggregate scores by cluster
    _, inv = np.unique(cl, return_inverse=True)
    G = int(inv.max()) + 1
    S = np.zeros((G, k), dtype=float)
    np.add.at(S, inv, scores)
    meat = S.T @ S
    dfc = (G / max(G - 1, 1)) * ((n - 1) / max(n - k, 1))
    V = dfc * (bread @ meat @ bread)
    return beta, V


def pava_isotonic(y: np.ndarray, w: np.ndarray, increasing: bool = True) -> np.ndarray:
    """Exact weighted Pool Adjacent Violators Algorithm (Barlow et al., 1972)."""
    vals = np.asarray(y, dtype=float).copy()
    wts = np.asarray(w, dtype=float).copy()
    if not increasing:
        vals = -vals
    blocks_v: list[float] = []
    blocks_w: list[float] = []
    blocks_n: list[int] = []
    for v, wt in zip(vals, wts):
        blocks_v.append(float(v))
        blocks_w.append(float(wt))
        blocks_n.append(1)
        while len(blocks_v) >= 2 and blocks_v[-2] > blocks_v[-1]:
            w1, w2 = blocks_w[-2], blocks_w[-1]
            v_new = (blocks_v[-2] * w1 + blocks_v[-1] * w2) / max(w1 + w2, 1e-12)
            blocks_v[-2] = v_new
            blocks_w[-2] = w1 + w2
            blocks_n[-2] += blocks_n[-1]
            blocks_v.pop()
            blocks_w.pop()
            blocks_n.pop()
    out = np.empty(len(vals), dtype=float)
    idx = 0
    for v, cnt in zip(blocks_v, blocks_n):
        out[idx:idx + cnt] = v
        idx += cnt
    return out if increasing else -out


# =============================================================================
# 2025 Philippine Statutory Gross-to-Net / Net-to-Gross Engine
# Sources: RA 11199 (SSS Jan 2025), RA 11223 (PhilHealth 2025),
#          HDMF Circular No. 460 (Pag-IBIG), RA 10963 (TRAIN 2023-2025+)
# =============================================================================
def sss_2025(gross_mo: float) -> dict[str, float]:
    """Jan 2025 SSS schedule (RA 11199): 15% total (5% EE, 10% ER), MSC PHP 5,000-35,000."""
    g = max(0.0, float(gross_mo))
    msc = float(np.clip(np.floor((g + 250.0) / 500.0) * 500.0, 5000.0, 35000.0))
    return {
        "msc": msc,
        "ee": round(0.05 * msc, 2),
        "er": round(0.10 * msc, 2),
        "ec": 10.0 if msc < 15000.0 else 30.0,
    }


def philhealth_2025(gross_mo: float) -> dict[str, float]:
    """2025 PhilHealth schedule (RA 11223): 5% total (2.5% EE, 2.5% ER), floor PHP 10k, cap PHP 100k."""
    base = float(np.clip(max(0.0, float(gross_mo)), 10000.0, 100000.0))
    return {
        "base": base,
        "ee": round(0.025 * base, 2),
        "er": round(0.025 * base, 2),
    }


def pagibig_2025(gross_mo: float) -> dict[str, float]:
    """Pag-IBIG schedule (HDMF Circ. No. 460): 2% EE (>PHP 1,500) capped at PHP 10,000 MFS (max PHP 200)."""
    g = max(0.0, float(gross_mo))
    mfs = min(g, 10000.0)
    ee_rate = 0.01 if g <= 1500.0 else 0.02
    return {
        "mfs": mfs,
        "ee": round(ee_rate * mfs, 2),
        "er": round(0.02 * mfs, 2),
    }


def train_2025_annual_tax(taxable_annual: float) -> float:
    """RA 10963 (TRAIN Law) personal income tax schedule effective 2023-2025+."""
    x = max(0.0, float(taxable_annual))
    if x <= 250000.0:
        return 0.0
    if x <= 400000.0:
        return 0.15 * (x - 250000.0)
    if x <= 800000.0:
        return 22500.0 + 0.20 * (x - 400000.0)
    if x <= 2000000.0:
        return 102500.0 + 0.25 * (x - 800000.0)
    if x <= 8000000.0:
        return 402500.0 + 0.30 * (x - 2000000.0)
    return 2202500.0 + 0.35 * (x - 8000000.0)


def gross_to_net_2025(gross_mo: float, include_13th_month: bool = False) -> dict[str, float]:
    """Compute exact 2025 monthly take-home pay, statutory deductions, withholding tax, and employer cost."""
    g = max(0.0, float(gross_mo))
    s = sss_2025(g)
    ph = philhealth_2025(g)
    pi = pagibig_2025(g)
    ee_contrib = s["ee"] + ph["ee"] + pi["ee"]
    er_contrib = s["er"] + s["ec"] + ph["er"] + pi["er"]

    # Statutory EE contributions are tax-exempt; 13th month exempt up to PHP 90,000/yr
    base_taxable_yr = max(0.0, 12.0 * (g - ee_contrib))
    excess_13th = max(0.0, g - 90000.0) if include_13th_month else 0.0
    tax_yr = train_2025_annual_tax(base_taxable_yr + excess_13th)
    tax_mo = tax_yr / 12.0

    net_basic_mo = g - ee_contrib - (train_2025_annual_tax(base_taxable_yr) / 12.0)
    if include_13th_month:
        net_eff_mo = (12.0 * (g - ee_contrib) + g - tax_yr) / 12.0
        er_cost_mo = g * (13.0 / 12.0) + er_contrib
    else:
        net_eff_mo = net_basic_mo
        er_cost_mo = g + er_contrib

    return {
        "gross_mo": round(g, 2),
        "sss_ee": s["ee"],
        "sss_er": s["er"],
        "sss_ec": s["ec"],
        "philhealth_ee": ph["ee"],
        "philhealth_er": ph["er"],
        "pagibig_ee": pi["ee"],
        "pagibig_er": pi["er"],
        "ee_contrib_mo": round(ee_contrib, 2),
        "er_contrib_mo": round(er_contrib, 2),
        "tax_mo": round(tax_mo, 2),
        "net_mo": round(net_eff_mo, 2),
        "net_basic_mo": round(net_basic_mo, 2),
        "total_wedge_mo": round(g - net_basic_mo, 2),
        "employer_cost_mo": round(er_cost_mo, 2),
    }


def solve_gross_from_net_2025(target_net_mo: float, include_13th_month: bool = False) -> dict[str, float]:
    """Invert 2025 PH statutory deduction & tax schedule via exact bisection (tol < PHP 0.005)."""
    target = max(0.0, float(target_net_mo))
    lo = 0.0
    hi = max(target * 1.8 + 5000.0, 20000.0)
    while gross_to_net_2025(hi, include_13th_month=include_13th_month)["net_mo"] < target:
        hi *= 1.5
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if gross_to_net_2025(mid, include_13th_month=include_13th_month)["net_mo"] < target:
            lo = mid
        else:
            hi = mid
        if hi - lo < 1e-4:
            break
    # Evaluate exact ceiling rounded to centavos
    res = gross_to_net_2025(round(hi, 2), include_13th_month=include_13th_month)
    return res


def _self_test_statutory() -> None:
    for tgt in (12000.0, 20000.0, 30000.0, 45000.0, 80000.0, 150000.0):
        r = solve_gross_from_net_2025(tgt, include_13th_month=False)
        err = abs(r["net_mo"] - tgt)
        assert err < 0.05, f"Tax inversion mismatch at {tgt}: got {r['net_mo']} (err={err})"
        r13 = solve_gross_from_net_2025(tgt, include_13th_month=True)
        err13 = abs(r13["net_mo"] - tgt)
        assert err13 < 0.05, f"13th-mo inversion mismatch at {tgt}: got {r13['net_mo']} (err={err13})"
    # Verify spot checks: MSC floor/cap, PhilHealth floor/cap, Pag-IBIG cap
    assert sss_2025(4000)["ee"] == 250.0 and sss_2025(40000)["ee"] == 1750.0
    assert philhealth_2025(8000)["ee"] == 250.0 and philhealth_2025(120000)["ee"] == 2500.0
    assert pagibig_2025(25000)["ee"] == 200.0
    assert train_2025_annual_tax(250000) == 0.0
    assert abs(train_2025_annual_tax(400000) - 22500.0) < 1e-6
    print("[dls_io] Statutory 2025 tax/SSS/PhilHealth/Pag-IBIG self-test PASSED.")


if __name__ == "__main__":
    _self_test_statutory()
