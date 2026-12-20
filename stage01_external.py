"""Stage 1 live Tier-1 external open-data HTTP fetchers (OpenSTAT, HDX/RWI, CCHAIN, IBTrACS/EM-DAT, BIR, WB/JMP)."""
from __future__ import annotations

import io
import json
import re
import zipfile
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import requests

from dls_io import (
    WPROV_TO_ATOMIC_DOMAIN,
    atomic_path,
    atomic_to_csv,
    atomic_write_json,
    haversine_km,
    norm_prov_name,
    sql_ident,
    sql_path,
)

UA = {"User-Agent": "PH-Dignified-Living-Audit/2.0 (academic open-data pipeline)"}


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
    with atomic_path(dest) as tmp:
        with requests.get(url, stream=True, timeout=timeout, headers=UA) as r:
            r.raise_for_status()
            with tmp.open("wb") as fh:
                for chunk in r.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        fh.write(chunk)
    return dest


def _pxweb_post_csv(url: str, query_items: list[dict], timeout: int = 45) -> pd.DataFrame:
    payload = {"query": query_items, "response": {"format": "csv"}}
    r = requests.post(url, json=payload, timeout=timeout, headers=UA)
    r.raise_for_status()
    text = r.content.decode("utf-8-sig", errors="replace")
    return pd.read_csv(io.StringIO(text))


def fetch_openstat_census2024(out_dir: Path) -> tuple[int, str]:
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


def fetch_openstat_ows_pnha_cmrpi(out_dir: Path) -> list[dict]:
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


def fetch_hdx_adm2_and_rwi(out_dir: Path, cache_dir: Path) -> list[dict]:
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



def fetch_cchain_compact(out_dir: Path, cache_dir: Path) -> dict:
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


def fetch_ibtracs_and_emdat(out_dir: Path, cache_dir: Path) -> list[dict]:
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
        sp = sql_path(ib_path)
        with duckdb.connect() as con:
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



def fetch_bir_zonal_values(out_dir: Path, cache_dir: Path) -> dict:
    url = "https://huggingface.co/datasets/bettergovph/bir-zonal-values/resolve/main/data/entries_in_force.parquet"
    try:
        p = _download_stream(url, cache_dir / "bir_entries_in_force.parquet", timeout=120)
        sp = sql_path(p)
        with duckdb.connect() as con:
            cols = [r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{sp}')").fetchall()]
            prov_c = "province_name" if "province_name" in cols else next((c for c in cols if "prov" in c.lower()), cols[0])
            city_c = "municipality_name" if "municipality_name" in cols else next((c for c in cols if "mun" in c.lower() or "city" in c.lower()), prov_c)
            cls_c = "land_group" if "land_group" in cols else ("classification" if "classification" in cols else None)
            val_c = "value_php_per_sqm" if "value_php_per_sqm" in cols else next((c for c in cols if "value" in c.lower() or "php" in c.lower()), None)
            if not val_c:
                raise ValueError(f"Could not detect zonal value column in {cols}")
            df = con.execute(f"SELECT {sql_ident(prov_c)} AS prov_raw, {sql_ident(city_c)} AS city_raw, {sql_ident(cls_c or prov_c)} AS cls_raw, TRY_CAST({sql_ident(val_c)} AS DOUBLE) AS zval FROM read_parquet('{sp}')").df()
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


def fetch_wb_pip_cohd_and_sakay(out_dir: Path) -> list[dict]:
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


def fetch_wb_jmp_wash_nutrition(out_dir: Path) -> dict:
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


