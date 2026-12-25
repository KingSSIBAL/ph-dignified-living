#!/usr/bin/env python3
"""Scrape, cache, parse, and verify Meralco Rates Archive PDFs (2022-2026).

Source: https://www.meralco.com.ph/governance/regulatory/rates-archive
Raw PDFs cached in: data/external_cache/meralco_rates_2022_2026/ (git-ignored)
Parsed CSVs saved in: data/fetched/meralco_rates_2022_2026/

Usage:
    python scrape_meralco_rates.py
    python scrape_meralco_rates.py --parse-only
    python scrape_meralco_rates.py --start-year 2022 --end-year 2026 --workers 6
    python scrape_meralco_rates.py --force-download
"""
from __future__ import annotations

import argparse
import hashlib
import logging
import os
import re
import sys
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any
from urllib.parse import urljoin

import pandas as pd
import pdfplumber
import requests
from lxml import html as lhtml
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

warnings.filterwarnings("ignore")
logging.getLogger("pdfminer").setLevel(logging.ERROR)

BASE_URL = "https://www.meralco.com.ph"
ARCHIVE_URL = f"{BASE_URL}/governance/regulatory/rates-archive"
USER_AGENT = (
    "PH-Dignified-Living-Audit/2.0 "
    "(public-archive-research; +https://github.com/KingSSIBAL/ph-dignified-living)"
)

REPO_ROOT = Path(__file__).resolve().parent
CACHE_DIR = REPO_ROOT / "data" / "external_cache" / "meralco_rates_2022_2026"
OUT_DIR = REPO_ROOT / "data" / "fetched" / "meralco_rates_2022_2026"

MONTH_MAP = {
    "january": 1,
    "february": 2,
    "march": 3,
    "april": 4,
    "may": 5,
    "june": 6,
    "july": 7,
    "august": 8,
    "september": 9,
    "october": 10,
    "november": 11,
    "december": 12,
}

EXPECTED_CATEGORIES = (
    "generation",
    "summary-of-schedule-of-rates",
    "typical-consumption-level",
)


def make_session() -> requests.Session:
    session = requests.Session()
    session.headers.update({"User-Agent": USER_AGENT})
    retry = Retry(
        total=4,
        backoff_factor=1.0,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("GET", "HEAD"),
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=16, pool_maxsize=16)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


def atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def atomic_write_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8")
    os.replace(tmp, path)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_num(raw: Any, dash_as_zero: bool = True) -> float | None:
    """Clean Meralco PDF numeric text with kerning spaces, parens, commas, dashes."""
    if raw is None:
        return None
    s = re.sub(r"\s+", "", str(raw)).strip()
    if not s or s.upper() in ("N/A", "NA", "NONE"):
        return 0.0 if dash_as_zero else None
    if s in ("-", "–", "—", "−", "."):
        return 0.0 if dash_as_zero else None
    # Strip stray currency markers or leading footnotes
    s = s.replace("₱", "").replace("PhP", "").replace("Php", "").replace("PHP", "")
    neg = False
    if s.startswith("(") and s.endswith(")"):
        neg = True
        s = s[1:-1]
    elif s.startswith("−"):
        neg = True
        s = s[1:]
    elif s.startswith("-"):
        neg = True
        s = s[1:]
    s = s.rstrip("%").replace(",", "")
    if not s or s in ("-", "–", "—"):
        return 0.0 if dash_as_zero else None
    try:
        val = float(s)
    except ValueError:
        return None
    return -val if neg else val


def slugify_header(text: str) -> str:
    s = text.lower()
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s or "unknown_col"


# ---------------------------------------------------------------------------
# 1. Archive Discovery & Download
# ---------------------------------------------------------------------------
def fetch_archive_index(start_year: int, end_year: int) -> list[dict[str, Any]]:
    session = make_session()
    resp = session.get(ARCHIVE_URL, timeout=30)
    resp.raise_for_status()
    doc = lhtml.fromstring(resp.text)

    records: list[dict[str, Any]] = []
    for li in doc.xpath("//li[@data-rates-archive-document]"):
        yr_str = (li.get("data-year") or "").strip()
        if not yr_str.isdigit():
            continue
        year = int(yr_str)
        if not (start_year <= year <= end_year):
            continue
        cat = (li.get("data-category") or "").strip()
        cat_label = " ".join(li.xpath(".//p[@class='rates-document__category']//text()")).strip()
        title = " ".join(li.xpath(".//h3//text()")).strip()
        hrefs = li.xpath(".//h3/a/@href")
        if not hrefs:
            continue
        pdf_url = urljoin(BASE_URL, hrefs[0].strip())

        m = re.match(r"^([A-Za-z]+)\s+(\d{4})$", title)
        if not m:
            raise ValueError(f"Unexpected document title format: {title!r} ({pdf_url})")
        month_name = m.group(1).lower()
        if month_name not in MONTH_MAP:
            raise ValueError(f"Unrecognized month name in title: {title!r}")
        month = MONTH_MAP[month_name]
        year_month = f"{year:04d}-{month:02d}"
        local_path = CACHE_DIR / f"{year:04d}" / f"{year_month}_{cat}.pdf"
        records.append(
            {
                "year": year,
                "month": month,
                "year_month": year_month,
                "category": cat,
                "category_label": cat_label,
                "title": title,
                "pdf_url": pdf_url,
                "local_path": str(local_path),
            }
        )

    records.sort(key=lambda r: (r["year"], r["month"], r["category"]))
    return records


def _download_one(rec: dict[str, Any], force: bool) -> dict[str, Any]:
    path = Path(rec["local_path"])
    out = dict(rec)
    if not force and path.exists() and path.stat().st_size > 0:
        with open(path, "rb") as f:
            head = f.read(5)
        if head.startswith(b"%PDF"):
            out["download_status"] = "CACHED"
            out["size_bytes"] = path.stat().st_size
            out["sha256"] = sha256_file(path)
            return out

    session = make_session()
    last_err = ""
    for attempt in range(1, 4):
        try:
            resp = session.get(rec["pdf_url"], timeout=45)
            resp.raise_for_status()
            data = resp.content
            if not data.startswith(b"%PDF"):
                raise ValueError(f"Response is not a PDF (head={data[:32]!r})")
            atomic_write_bytes(path, data)
            out["download_status"] = "OK"
            out["size_bytes"] = len(data)
            out["sha256"] = hashlib.sha256(data).hexdigest()
            return out
        except Exception as exc:
            last_err = f"attempt {attempt}: {exc}"
    out["download_status"] = "FAILED"
    out["size_bytes"] = 0
    out["sha256"] = ""
    out["download_error"] = last_err
    return out


def download_pdfs(records: list[dict[str, Any]], workers: int, force: bool) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_download_one, r, force): r for r in records}
        for fut in as_completed(futs):
            results.append(fut.result())
    results.sort(key=lambda r: (r["year"], r["month"], r["category"]))
    return results


def load_cached_records(start_year: int, end_year: int) -> list[dict[str, Any]]:
    manifest_path = OUT_DIR / "meralco_archive_manifest_2022_2026.csv"
    if manifest_path.exists():
        df = pd.read_csv(manifest_path)
        df = df[(df["year"] >= start_year) & (df["year"] <= end_year)].copy()
        recs = df.to_dict(orient="records")
        # Ensure local files exist
        if recs and all(Path(r["local_path"]).exists() for r in recs):
            return recs

    recs = []
    for yr in range(start_year, end_year + 1):
        for mo in range(1, 13):
            ym = f"{yr:04d}-{mo:02d}"
            month_title = pd.Timestamp(year=yr, month=mo, day=1).strftime("%B %Y")
            for cat in EXPECTED_CATEGORIES:
                p = CACHE_DIR / f"{yr:04d}" / f"{ym}_{cat}.pdf"
                if not p.exists():
                    continue
                recs.append(
                    {
                        "year": yr,
                        "month": mo,
                        "year_month": ym,
                        "category": cat,
                        "category_label": cat,
                        "title": month_title,
                        "pdf_url": "",
                        "local_path": str(p),
                        "download_status": "CACHED",
                        "size_bytes": p.stat().st_size,
                        "sha256": sha256_file(p),
                    }
                )
    return recs


# ---------------------------------------------------------------------------
# 2. Parser A: Typical Consumption Level PDFs
# ---------------------------------------------------------------------------
def _canonical_typical_col(raw_header: str) -> str:
    h = " ".join(raw_header.lower().split())
    h = h.replace("\n", " ")
    h = re.sub(r"\s+", " ", h).strip()
    if not h:
        return ""
    if "kwh" in h and "consumption" in h:
        return "kwh"
    if "generation" in h:
        return "generation_charge"
    if "power act" in h:
        return "power_act_reduction"
    if "transmission" in h:
        return "transmission_charge"
    if "ancillary" in h:
        return "ancillary_service_charge"
    if "system" in h and "loss" in h:
        return "system_loss_charge"
    if "distribution" in h and ("true" in h or "refund" in h):
        return "distribution_rate_true_up"
    if "distribution" in h:
        return "distribution_charge"
    if "supply" in h and "cust" in h:
        return "supply_cust_charge"
    if "supply" in h:
        return "supply_charge"
    if "metering" in h and "cust" in h:
        return "metering_cust_charge"
    if "metering" in h:
        return "metering_charge"
    if "awat" in h:
        m = re.search(r"(\d+)", h)
        return f"awat_{m.group(1)}" if m else "awat_1"
    if "rab" in h and "refund" in h:
        return "rab_refund"
    if "one" in h and "reset" in h:
        return "one_time_reset_fee_adj"
    if "reset" in h and "fee" in h:
        return "reg_reset_fees_adj"
    if "snr" in h or "senior" in h:
        return "senior_citizen_subsidy"
    if "rpt" in h and "adj" in h:
        return "rpt_adj"
    if "rpt" in h:
        return "rpt_charge"
    if "lft" in h and "adj" in h:
        return "lft_adj"
    if "lft" in h or "franchise" in h:
        return "lft_charge"
    if "vat" in h:
        return "vat"
    if "energy" in h and "tax" in h:
        return "energy_tax"
    if "universal" in h:
        return "universal_charge"
    if "fit" in h and "all" in h:
        return "fit_all"
    if "gea" in h and "all" in h:
        return "gea_all"
    if "lifeline" in h and "discount" in h:
        return "lifeline_discount"
    if "lifeline" in h and "adj" in h:
        return "lifeline_rate_adjustment"
    if "lifeline" in h and ("subsidy" in h or "rate" in h):
        return "lifeline_rate_subsidy"
    if "total" in h and "bill" in h:
        return "total_bill"
    # Fallback dynamic column
    return slugify_header(h)


def _merge_words_into_lines(words: list[dict[str, Any]], y_tol: float = 2.8) -> list[list[dict[str, Any]]]:
    if not words:
        return []
    sw = sorted(words, key=lambda w: ((w["top"] + w["bottom"]) / 2.0, w["x0"]))
    lines: list[list[dict[str, Any]]] = []
    cur: list[dict[str, Any]] = [sw[0]]
    cur_y = (sw[0]["top"] + sw[0]["bottom"]) / 2.0
    for w in sw[1:]:
        wy = (w["top"] + w["bottom"]) / 2.0
        if abs(wy - cur_y) <= y_tol:
            cur.append(w)
            cur_y = (cur_y * (len(cur) - 1) + wy) / len(cur)
        else:
            lines.append(sorted(cur, key=lambda x: x["x0"]))
            cur = [w]
            cur_y = wy
    lines.append(sorted(cur, key=lambda x: x["x0"]))
    return lines


def _extract_typical_headers_by_x(
    page: pdfplumber.page.Page,
    col_bounds: list[tuple[float, float]],
    header_top: float,
    header_bottom: float,
) -> list[str]:
    words = page.extract_words(keep_blank_chars=False, use_text_flow=False, x_tolerance=1.5, y_tolerance=2.0)
    hwords = [
        w
        for w in words
        if header_top <= (w["top"] + w["bottom"]) / 2.0 <= header_bottom
    ]
    # Assign each word to the column whose [x0, x1] contains its horizontal center (or nearest)
    col_words: list[list[dict[str, Any]]] = [[] for _ in col_bounds]
    for w in hwords:
        xc = (w["x0"] + w["x1"]) / 2.0
        matched = None
        for idx, (x0, x1) in enumerate(col_bounds):
            if x0 - 2.5 <= xc <= x1 + 2.5:
                matched = idx
                break
        if matched is None:
            # Nearest column center within reasonable distance
            dists = [(abs(xc - (x0 + x1) / 2.0), idx) for idx, (x0, x1) in enumerate(col_bounds)]
            best_d, best_i = min(dists)
            if best_d <= 12.0:
                matched = best_i
        if matched is not None:
            col_words[matched].append(w)

    headers: list[str] = []
    for cw in col_words:
        lines = _merge_words_into_lines(cw, y_tol=2.5)
        txt = " ".join(" ".join(w["text"] for w in ln) for ln in lines).strip()
        headers.append(txt)
    return headers


def _extract_typical_rows_from_lines(
    page: pdfplumber.page.Page,
) -> tuple[list[dict[str, Any]], list[str], str]:
    """Coordinate-based parser for Typical Consumption PDFs handling 1- or 2-table layouts."""
    tables = sorted(page.find_tables(), key=lambda t: t.bbox[1])
    if not tables:
        return [], [], ""

    valid_kwh = {50, 70, 100, 200, 300, 400, 500, 600, 700, 800, 900, 1000, 1500, 3000, 5000}

    def _find_data_rows(raw_rows: list[list[Any]]) -> list[int]:
        idxs: list[int] = []
        for ri, r in enumerate(raw_rows):
            if not r or r[0] is None:
                continue
            k = parse_num(r[0], dash_as_zero=False)
            if k is not None and float(k).is_integer() and int(k) in valid_kwh:
                non_empty = sum(1 for c in r[1:] if c and str(c).strip())
                if non_empty >= 10:
                    idxs.append(ri)
        return idxs

    # Gather all tables containing valid kWh data rows (handles split php / php_per_kwh tables)
    data_tables: list[tuple[Any, list[list[Any]], list[int]]] = []
    for t in tables:
        raw_rows = t.extract() or []
        d_idxs = _find_data_rows(raw_rows)
        if d_idxs:
            data_tables.append((t, raw_rows, d_idxs))

    if not data_tables:
        return [], [], ""

    # Use the first (top = PhP) table to establish canonical column boundaries and headers
    top_table, top_raw_rows, top_data_idxs = data_tables[0]
    rep_idx = top_data_idxs[0]
    for ri in top_data_idxs:
        if parse_num(top_raw_rows[ri][0], dash_as_zero=False) == 200:
            rep_idx = ri
            break

    rep_cells = top_table.rows[rep_idx].cells
    col_indices: list[int] = []
    col_bounds: list[tuple[float, float]] = []
    for ci, bbox in enumerate(rep_cells):
        if bbox is None:
            continue
        x0, top, x1, bot = bbox
        val_samples = [
            top_raw_rows[ri][ci]
            for ri in top_data_idxs
            if ci < len(top_raw_rows[ri]) and top_raw_rows[ri][ci] is not None and str(top_raw_rows[ri][ci]).strip()
        ]
        if ci > 0 and len(val_samples) == 0:
            continue
        col_indices.append(ci)
        col_bounds.append((x0, x1))

    # Determine header vertical band above first data row (and above "For Lifeline Customers" if present)
    first_data_top = top_table.rows[top_data_idxs[0]].bbox[1]
    all_words = page.extract_words(keep_blank_chars=False, use_text_flow=False, x_tolerance=1.5, y_tolerance=2.0)
    lines = _merge_words_into_lines(all_words, y_tol=2.8)

    header_top = 0.0
    header_bottom = first_data_top - 1.0
    for ln in lines:
        ltxt = " ".join(w["text"] for w in ln).lower()
        ly_mid = sum((w["top"] + w["bottom"]) / 2.0 for w in ln) / len(ln)
        if ly_mid >= first_data_top:
            break
        if "breakdown of charges" in ltxt:
            header_top = max(w["bottom"] for w in ln) - 1.0
        if "for lifeline" in ltxt:
            header_bottom = min(header_bottom, min(w["top"] for w in ln) - 0.5)
        if ltxt.strip() in ("(php)", "(php/kwh)", "php"):
            header_top = max(header_top, max(w["bottom"] for w in ln) - 1.0)

    if header_top == 0.0:
        header_top = max(0.0, header_bottom - 45.0)

    raw_headers = _extract_typical_headers_by_x(page, col_bounds, header_top, header_bottom)
    canon_headers = [_canonical_typical_col(h) for h in raw_headers]
    if canon_headers:
        canon_headers[0] = "kwh"

    # Disambiguate duplicate/empty headers if any
    seen_hdr: dict[str, int] = {}
    final_headers: list[str] = []
    for i, ch in enumerate(canon_headers):
        if not ch:
            ch = f"col_{i}"
        if ch in seen_hdr:
            seen_hdr[ch] += 1
            ch = f"{ch}_{seen_hdr[ch]}"
        else:
            seen_hdr[ch] = 1
        final_headers.append(ch)

    # Check if 'total_bill' column was clipped out of find_tables() (e.g. 2023-04)
    missing_total_bill = "total_bill" not in final_headers
    last_col_x1 = col_bounds[-1][1] if col_bounds else 0.0

    # Footnotes below last table
    footnotes: list[str] = []
    last_tbl, _, last_d_idxs = data_tables[-1]
    last_data_bot = last_tbl.rows[last_d_idxs[-1]].bbox[3]
    for ln in lines:
        ltxt = " ".join(w["text"] for w in ln).strip()
        ly_mid = sum((w["top"] + w["bottom"]) / 2.0 for w in ln) / len(ln)
        if ly_mid > last_data_bot - 5 and ltxt.startswith("*"):
            footnotes.append(ltxt)
    footnote_str = " | ".join(footnotes)

    # Walk all data tables sequentially, tracking unit ("php" vs "php_per_kwh") and customer section
    parsed_rows: list[dict[str, Any]] = []
    full_text_low = (page.extract_text() or "").lower()
    has_lifeline_split = "for lifeline" in full_text_low

    def _row_total_from_words(row_top: float, row_bot: float) -> float | None:
        rw = [
            w for w in all_words
            if row_top - 1.5 <= (w["top"] + w["bottom"]) / 2.0 <= row_bot + 1.5
            and w["x0"] >= last_col_x1 - 2.0
        ]
        if not rw:
            return None
        rw.sort(key=lambda w: w["x0"])
        tok = "".join(w["text"] for w in rw)
        return parse_num(tok, dash_as_zero=True)

    current_unit = "php"
    current_section = "Combined (Pre-Reform)"
    prev_kwh: int | None = None
    seen_high_kwh = False

    for ti, (tbl, raw_rows, d_idxs) in enumerate(data_tables):
        if ti > 0:
            # A second distinct table is always the php_per_kwh rate table
            current_unit = "php_per_kwh"
            current_section = "Combined (Pre-Reform)"
            prev_kwh = None
            seen_high_kwh = False

        # Build column index mapping for this table (if different column count, align by x0/x1 bounds)
        if ti == 0:
            tbl_col_indices = col_indices
        else:
            tbl_rep_idx = d_idxs[0]
            for ri in d_idxs:
                if parse_num(raw_rows[ri][0], dash_as_zero=False) == 200:
                    tbl_rep_idx = ri
                    break
            t_cells = tbl.rows[tbl_rep_idx].cells
            tbl_col_indices = []
            for bx0, bx1 in col_bounds:
                bmid = (bx0 + bx1) / 2.0
                best_ci = None
                best_dist = 1e9
                for ci, cb in enumerate(t_cells):
                    if cb is None:
                        continue
                    cmid = (cb[0] + cb[2]) / 2.0
                    d = abs(cmid - bmid)
                    if d < best_dist:
                        best_dist = d
                        best_ci = ci
                tbl_col_indices.append(best_ci if best_ci is not None and best_dist < 25.0 else -1)

        d_set = set(d_idxs)
        for ri, r in enumerate(raw_rows):
            row_text = " ".join(str(c) for c in r if c).strip()
            row_low = row_text.lower()

            if "for lifeline" in row_low and ri not in d_set:
                if seen_high_kwh and current_unit == "php":
                    current_unit = "php_per_kwh"
                    seen_high_kwh = False
                current_section = "For Lifeline Customers"
                prev_kwh = None
                continue
            if "for non-lifeline" in row_low and ri not in d_set:
                current_section = "For Non-Lifeline Customers"
                prev_kwh = None
                continue
            if ("php/kwh" in row_low or "rate per kwh" in row_low or "breakdown of charges" in row_low) and ri not in d_set:
                if seen_high_kwh and current_unit == "php":
                    current_unit = "php_per_kwh"
                    seen_high_kwh = False
                    if not has_lifeline_split:
                        current_section = "Combined (Pre-Reform)"
                    prev_kwh = None
                continue

            if ri not in d_set:
                continue

            kwh_val = int(parse_num(r[0], dash_as_zero=False))
            if prev_kwh is not None and seen_high_kwh and kwh_val < prev_kwh and current_unit == "php":
                current_unit = "php_per_kwh"
                seen_high_kwh = False
                if not has_lifeline_split:
                    current_section = "Combined (Pre-Reform)"

            if kwh_val >= 1000:
                seen_high_kwh = True
            prev_kwh = kwh_val

            rec: dict[str, Any] = {
                "unit": current_unit,
                "section_label": current_section,
                "kwh": kwh_val,
            }
            for ci, col_name in zip(tbl_col_indices, final_headers):
                if col_name == "kwh":
                    continue
                raw_cell = r[ci] if 0 <= ci < len(r) else None
                val = parse_num(raw_cell, dash_as_zero=True)
                rec[col_name] = 0.0 if val is None else val

            if missing_total_bill or (float(rec.get("total_bill", 0.0)) == 0.0 and kwh_val >= 200):
                rb = tbl.rows[ri].bbox
                tv = _row_total_from_words(rb[1], rb[3])
                if tv is not None:
                    rec["total_bill"] = tv

            if current_section == "For Lifeline Customers":
                rec["is_lifeline"] = True
            elif current_section == "For Non-Lifeline Customers":
                rec["is_lifeline"] = False
            else:
                rec["is_lifeline"] = float(rec.get("lifeline_discount", 0.0)) < 0.0

            parsed_rows.append(rec)

    if missing_total_bill and parsed_rows:
        final_headers.append("total_bill")

    # Confirm unit split using 200 kWh total_bill magnitude
    if parsed_rows:
        units_seen = {r["unit"] for r in parsed_rows}
        if units_seen != {"php", "php_per_kwh"}:
            for i in range(1, len(parsed_rows)):
                prev_tot = float(parsed_rows[i - 1].get("total_bill", 0) or 0)
                cur_tot = float(parsed_rows[i].get("total_bill", 0) or 0)
                if prev_tot > 1000 and cur_tot < 50:
                    for j in range(i):
                        parsed_rows[j]["unit"] = "php"
                    for j in range(i, len(parsed_rows)):
                        parsed_rows[j]["unit"] = "php_per_kwh"
                    break

    return parsed_rows, final_headers, footnote_str


def parse_typical_consumption_pdf(pdf_path: Path, meta: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    warnings_out: list[str] = []
    with pdfplumber.open(pdf_path) as pdf:
        page = pdf.pages[0]
        rows, headers, footnote = _extract_typical_rows_from_lines(page)

    if not rows:
        warnings_out.append("No data rows extracted")
        return [], warnings_out

    # Check if any unexpected headers appeared
    known = {
        "kwh", "generation_charge", "power_act_reduction", "transmission_charge",
        "ancillary_service_charge", "system_loss_charge", "distribution_charge",
        "supply_charge", "supply_cust_charge", "metering_charge", "metering_cust_charge",
        "distribution_rate_true_up", "awat_1", "awat_2", "awat_3", "rab_refund",
        "one_time_reset_fee_adj", "reg_reset_fees_adj", "lifeline_rate_adjustment",
        "senior_citizen_subsidy", "rpt_charge", "rpt_adj", "lft_charge", "lft_adj",
        "vat", "energy_tax", "universal_charge", "fit_all", "gea_all",
        "lifeline_discount", "lifeline_rate_subsidy", "total_bill",
    }
    extra = [h for h in headers if h not in known]
    if extra:
        warnings_out.append(f"Non-canonical headers kept: {extra}")

    # Enrich with metadata & QA columns
    meta_skip = {"year", "month", "year_month", "unit", "section_label", "is_lifeline", "kwh", "total_bill", "footnote"}
    out_rows: list[dict[str, Any]] = []
    for r in rows:
        rec: dict[str, Any] = {
            "year": meta["year"],
            "month": meta["month"],
            "year_month": meta["year_month"],
            "unit": r["unit"],
            "section_label": r["section_label"],
            "is_lifeline": bool(r["is_lifeline"]),
            "kwh": int(r["kwh"]),
        }
        comp_sum = 0.0
        for k, v in r.items():
            if k in meta_skip:
                continue
            rec[k] = round(float(v), 4)
            comp_sum += float(v)
        total_bill = float(r.get("total_bill", 0.0))
        rec["total_bill"] = round(total_bill, 4)
        rec["computed_component_sum"] = round(comp_sum, 4)
        rec["diff_vs_total"] = round(comp_sum - total_bill, 4)
        rec["eff_php_per_kwh"] = round(total_bill / rec["kwh"], 4) if r["unit"] == "php" else round(total_bill, 4)
        rec["footnote"] = footnote
        out_rows.append(rec)

    return out_rows, warnings_out


# ---------------------------------------------------------------------------
# 3. Parser B: Summary of Schedule of Rates PDFs
# ---------------------------------------------------------------------------
def _canonical_schedule_col(raw_header: str) -> str:
    h = " ".join(raw_header.split()).strip()
    # Remove trailing footnote superscript digits glued onto words (e.g., Charge1, Refund9, UC-EC14, Discounts20)
    h = re.sub(r"([A-Za-z\)])\d{1,2}\b", r"\1", h)
    h = re.sub(r"\s+", " ", h).lower().strip()
    if not h:
        return ""

    if "generation" in h:
        return "generation_per_kwh"
    if "power act" in h:
        return "power_act_reduction_per_kwh"
    if "transmission" in h:
        return "transmission_per_kw" if ("per kw" in h and "per kwh" not in h) else "transmission_per_kwh"
    if "ancillary" in h:
        return "ancillary_service_per_kw" if ("per kw" in h and "per kwh" not in h) else "ancillary_service_per_kwh"
    if "system" in h and "loss" in h:
        return "system_loss_per_kwh"
    if ("distribution" in h or "dist rate" in h) and ("true" in h or "refund" in h):
        m = re.search(r"true[- ]?up\s*([1-4])\d?\b", h)
        if m:
            return f"dist_rate_true_up_{m.group(1)}_per_kwh"
        return "distribution_rate_true_up_per_kwh"
    if "distribution" in h:
        return "distribution_per_kw" if ("per kw" in h and "per kwh" not in h) else "distribution_per_kwh"
    if "supply" in h:
        return "supply_per_cust_mo" if "cust" in h else "supply_per_kwh"
    if "metering" in h:
        return "metering_per_cust_mo" if "cust" in h else "metering_per_kwh"
    if "awat" in h:
        m = re.search(r"awat\s*(?:\([^)]*\)|refund|collect|\s|/|-)*(\d+)", h)
        if not m:
            m = re.search(r"collect\s*(\d+)", h)
        return f"awat_{m.group(1)}_per_kwh" if m else "awat_1_per_kwh"
    if "rab" in h and "refund" in h:
        return "rab_refund_per_kwh"
    if "one" in h and "reset" in h:
        return "one_time_reset_fee_adj_per_kwh"
    if "reset" in h and "fee" in h:
        return "reg_reset_fees_adj_per_kwh"
    if "senior" in h or "snr" in h:
        return "senior_citizen_subsidy_per_kwh"
    if "rpt" in h and "adj" in h:
        return "rpt_adj_per_kwh"
    if "rpt" in h:
        return "rpt_charge_per_kwh"
    if "spug" in h:
        return "uc_me_spug_per_kwh"
    if "red-ci" in h or "redci" in h or "red ci" in h:
        return "uc_me_red_ci_per_kwh"
    if "uc-ec" in h or "uc ec" in h:
        return "uc_ec_per_kwh"
    if "uc-sd" in h or "uc sd" in h:
        return "uc_sd_per_kwh"
    if "fit-all" in h or "fit all" in h:
        return "fit_all_per_kwh"
    if "gea-all" in h or "gea all" in h:
        return "gea_all_per_kwh"
    if "power factor" in h:
        if "penalt" in h:
            return "power_factor_penalty"
        if "disc" in h:
            return "power_factor_disc"
        return "power_factor_adj"
    if "lifeline" in h and "subsidy" in h:
        return "lifeline_subsidy_per_kwh"
    if "lifeline" in h and "adjustment" in h:
        return "lifeline_rate_adjustment_per_kwh"
    if "lifeline" in h and "discount" in h:
        return "lifeline_discount_pct"
    if "special" in h and "discount" in h:
        return "special_discount_pct"
    return slugify_header(h)


def parse_schedule_of_rates_pdf(pdf_path: Path, meta: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    warnings_out: list[str] = []
    with pdfplumber.open(pdf_path) as pdf:
        page = pdf.pages[0]
        tables = page.extract_tables()

    if not tables:
        return [], ["No tables found"]

    # Pick main schedule table (largest by row count)
    tbl = max(tables, key=lambda t: len(t))
    if len(tbl) < 5:
        return [], [f"Schedule table too short ({len(tbl)} rows)"]

    n_cols = max(len(r) for r in tbl)
    # Pad rows to uniform width
    norm_tbl = [(list(r) + [None] * (n_cols - len(r))) for r in tbl]

    # Locate the units header row (contains "per kWh" / "per kW" / "per cust/mo")
    unit_row_idx = None
    for ri in range(min(6, len(norm_tbl))):
        row_low = " ".join(str(c or "") for c in norm_tbl[ri]).lower()
        if "per kwh" in row_low and ("per kw" in row_low or "per cust" in row_low):
            unit_row_idx = ri
            break
    if unit_row_idx is None:
        return [], ["Could not locate unit header row ('per kWh' / 'per kW')"]

    # Forward-fill ONLY the top merged parent header row (ri == 0) where a deeper row is non-empty.
    # Never forward-fill row 1 (sub-headers like UC-SD are not merged across neighboring columns).
    header_rows = [list(norm_tbl[ri]) for ri in range(unit_row_idx + 1)]
    if unit_row_idx >= 1:
        last_val = ""
        for ci in range(1, n_cols):
            val = header_rows[0][ci]
            if val is not None and str(val).strip():
                last_val = str(val).strip()
            else:
                below_non_empty = any(
                    header_rows[rj][ci] is not None and str(header_rows[rj][ci]).strip()
                    for rj in range(1, unit_row_idx + 1)
                )
                if below_non_empty and last_val:
                    header_rows[0][ci] = last_val

    col_names: list[str] = ["rate_tier"]
    seen_cols: dict[str, int] = {}
    for ci in range(1, n_cols):
        parts = []
        for ri in range(unit_row_idx + 1):
            v = header_rows[ri][ci]
            if v is not None and str(v).strip():
                parts.append(str(v).strip().replace("\n", " "))
        combined = " ".join(parts)
        cname = _canonical_schedule_col(combined)
        if not cname:
            cname = f"col_{ci}"
        if cname in seen_cols:
            seen_cols[cname] += 1
            cname = f"{cname}_{seen_cols[cname]}"
        else:
            seen_cols[cname] = 1
        col_names.append(cname)

    known_sched = {
        "rate_tier", "generation_per_kwh", "power_act_reduction_per_kwh",
        "transmission_per_kwh", "transmission_per_kw", "ancillary_service_per_kwh",
        "ancillary_service_per_kw", "system_loss_per_kwh", "distribution_per_kwh",
        "distribution_per_kw", "supply_per_kwh", "supply_per_cust_mo",
        "metering_per_kwh", "metering_per_cust_mo", "distribution_rate_true_up_per_kwh",
        "dist_rate_true_up_1_per_kwh", "dist_rate_true_up_2_per_kwh",
        "dist_rate_true_up_3_per_kwh", "dist_rate_true_up_4_per_kwh",
        "awat_1_per_kwh", "awat_2_per_kwh", "awat_3_per_kwh", "rab_refund_per_kwh",
        "one_time_reset_fee_adj_per_kwh", "reg_reset_fees_adj_per_kwh",
        "senior_citizen_subsidy_per_kwh", "rpt_charge_per_kwh", "rpt_adj_per_kwh",
        "uc_me_spug_per_kwh", "uc_me_red_ci_per_kwh", "uc_ec_per_kwh", "uc_sd_per_kwh",
        "fit_all_per_kwh", "gea_all_per_kwh", "power_factor_penalty", "power_factor_disc",
        "lifeline_subsidy_per_kwh", "lifeline_rate_adjustment_per_kwh",
        "lifeline_discount_pct", "special_discount_pct",
    }
    extra = [c for c in col_names if c not in known_sched]
    if extra:
        warnings_out.append(f"Non-canonical schedule headers kept: {extra}")

    # Parse data rows
    out_rows: list[dict[str, Any]] = []
    current_class = ""
    for ri in range(unit_row_idx + 1, len(norm_tbl)):
        r = norm_tbl[ri]
        c0 = " ".join(str(r[0] or "").split()).strip()
        c0_low = c0.lower()
        if c0_low.startswith("vat rates") or c0_low.startswith("vat rate"):
            break
        if c0_low.startswith("tou gca"):
            break
        if not c0:
            continue
        if c0_low == "per lamp":
            continue

        non_empty_rates = [c for c in r[1:] if c is not None and str(c).strip() != ""]
        if not non_empty_rates:
            current_class = c0
            continue

        # Standalone single-row classes (e.g. General Service B, GHMSCI)
        if c0_low in ("general service b", "ghmsci") or c0_low.startswith("general service b"):
            row_class = c0
        else:
            row_class = current_class or c0

        rec: dict[str, Any] = {
            "year": meta["year"],
            "month": meta["month"],
            "year_month": meta["year_month"],
            "customer_class": row_class,
            "rate_tier": c0,
        }
        for ci in range(1, n_cols):
            cname = col_names[ci]
            val = parse_num(r[ci], dash_as_zero=False)
            rec[cname] = val
        out_rows.append(rec)

    if not out_rows:
        warnings_out.append("No schedule rows extracted")
    return out_rows, warnings_out


# ---------------------------------------------------------------------------
# 4. Parser C: Generation Charge Breakdown PDFs
# ---------------------------------------------------------------------------
def _detect_gen_col_bins(
    page: pdfplumber.page.Page, lines: list[list[dict[str, Any]]]
) -> tuple[list[tuple[float, float]] | None, float | None]:
    """Determine exact x-bins for the 6 numeric columns using the TOTAL row."""
    total_line = None
    for ln in lines:
        txt = " ".join(w["text"] for w in ln).strip()
        if re.match(r"^TOTAL\b", txt, re.I):
            total_line = ln
            break

    if total_line is None:
        return None, None

    # Find numeric tokens on the TOTAL line (merge kerning splits like '2 ,534,197,784' or '1 00.0%')
    tokens: list[dict[str, Any]] = []
    for w in total_line:
        if w["text"].upper() == "TOTAL":
            continue
        # Merge with previous token if gap is tiny (< 4.5pt) and previous isn't a complete decimal/pct
        if tokens:
            prev = tokens[-1]
            gap = w["x0"] - prev["x1"]
            pt = prev["text"]
            wt = w["text"]
            should_merge = False
            if gap < 5.0 and not pt.endswith("%"):
                if wt.startswith(",") or pt.endswith(",") or wt == ")" or pt == "(":
                    should_merge = True
                elif re.fullmatch(r"\d+", pt) and re.match(r"^[,\d]+(\.\d+)?%?$", wt):
                    should_merge = True
                elif pt in ("(", "-") and re.match(r"^[,\d.]+", wt):
                    should_merge = True
            if should_merge:
                prev["text"] = pt + wt
                prev["x1"] = w["x1"]
                continue
        tokens.append({"text": w["text"], "x0": w["x0"], "x1": w["x1"]})

    # Keep only numeric-looking tokens
    num_tokens = [t for t in tokens if parse_num(t["text"], dash_as_zero=False) is not None]
    if len(num_tokens) < 6:
        return None, total_line[0]["top"]

    # Last 6 numeric tokens correspond to:
    # pct_total_kwh, kwh_purchased, basic_gen_cost_php, other_cost_adj_php, total_gen_cost_php, avg_gen_cost_php_kwh
    num_tokens = num_tokens[-6:]
    # Build midpoints between right-aligned numeric columns (use right edge x1 as anchor)
    # Better: split midway between token[i].x1 and token[i+1].x0
    bounds: list[tuple[float, float]] = []
    first_left = max(0.0, num_tokens[0]["x0"] - 18.0)
    edges = [first_left]
    for i in range(5):
        edges.append((num_tokens[i]["x1"] + num_tokens[i + 1]["x0"]) / 2.0)
    edges.append(page.width)
    for i in range(6):
        bounds.append((edges[i], edges[i + 1]))

    # Prefer table vertical lines if they give clean column edges
    tables = page.find_tables()
    if tables:
        tbl = max(tables, key=lambda t: len(t.rows))
        for r in tbl.rows:
            cells = r.cells
            non_none = [c for c in cells if c is not None]
            if len(non_none) >= 7:
                # Check if last 6 cells line up with TOTAL row right edges
                last6 = sorted(non_none, key=lambda b: b[0])[-6:]
                ok = True
                for tok, box in zip(num_tokens, last6):
                    xc = (tok["x0"] + tok["x1"]) / 2.0
                    if not (box[0] - 4 <= xc <= box[2] + 4):
                        ok = False
                        break
                if ok:
                    bounds = [(b[0], b[2]) for b in last6]
                    break

    return bounds, total_line[0]["top"]


def _merge_cell_tokens(words: list[dict[str, Any]]) -> str:
    return "".join(w["text"] for w in sorted(words, key=lambda x: x["x0"])).strip()


def _classify_gen_row(label: str, after_total: bool, cur_group: str) -> tuple[str, str]:
    low = label.lower()
    if after_total:
        if "generation charge" in low and "other" not in low:
            return "monthly_generation_charge", "SUMMARY"
        return "oga", "OGA"
    if re.match(r"^total\b", low):
        return "total", "SUMMARY"
    if "subtotal" in low:
        if "ipp" in low or "independent power" in low:
            return "subtotal", "IPP"
        if "psa" in low or "power supply agreement" in low:
            return "subtotal", "PSA"
        return "subtotal", cur_group
    if "wholesale electricity spot market" in low or low == "wesm" or low.startswith("wesm "):
        return "wesm", "WESM"
    if "net metering" in low or "export energy" in low:
        return "net_metering", "NET_METERING"
    if low.startswith("others"):
        return "others", "OTHERS"
    if "recovery" in low or "adjustment" in low or "refund" in low or "true-up" in low:
        return "adjustment", "ADJUSTMENT"
    return "supplier", cur_group


def parse_generation_pdf(pdf_path: Path, meta: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    warnings_out: list[str] = []
    with pdfplumber.open(pdf_path) as pdf:
        page = pdf.pages[0]
        words = page.extract_words(keep_blank_chars=False, use_text_flow=False, x_tolerance=1.5, y_tolerance=2.0)

    if not words:
        return [], ["No words extracted from PDF"]

    lines = _merge_words_into_lines(words, y_tol=2.8)
    col_bounds, total_y = _detect_gen_col_bins(page, lines)
    if not col_bounds or total_y is None:
        return [], ["Could not detect TOTAL row / column boundaries"]

    num_col_names = [
        "pct_total_kwh",
        "kwh_purchased",
        "basic_gen_cost_php",
        "other_cost_adj_php",
        "total_gen_cost_php",
        "avg_gen_cost_php_kwh",
    ]

    # Locate header bottom (line containing "(PhP/kWh)" or "Purchased" right before BILATERAL CONTRACTS)
    header_bottom = 0.0
    for ln in lines:
        txt = " ".join(w["text"] for w in ln).lower()
        if "bilateral contracts" in txt:
            header_bottom = min(w["top"] for w in ln) - 1.0
            break
    if header_bottom <= 0.0:
        for ln in lines:
            txt = " ".join(w["text"] for w in ln).lower()
            ly = sum(w["bottom"] for w in ln) / len(ln)
            if ly < total_y and ("php/kwh" in txt or "average generation" in txt or "adjustments)" in txt):
                header_bottom = max(header_bottom, max(w["bottom"] for w in ln))

    out_rows: list[dict[str, Any]] = []
    after_total = False
    cur_group = "IPP"
    pending_text: list[str] = []

    for ln in lines:
        ly_mid = sum((w["top"] + w["bottom"]) / 2.0 for w in ln) / len(ln)
        if ly_mid <= header_bottom:
            continue

        full_line = " ".join(w["text"] for w in ln).strip()
        if not full_line:
            continue
        # Stop at footnotes
        if full_line.startswith("*"):
            break
        low = full_line.lower()
        if "bilateral contracts" in low:
            continue
        if "other generation adjustments" in low or low == "(oga)":
            continue
        if after_total and ("includes " in low or "note:" in low or "erc case" in low and not re.match(r"^\d+\.", full_line)):
            # Stop at footnote prose even if asterisk detached
            if not re.search(r"generation charge", low):
                continue

        # Assign words to source vs 6 numeric columns
        src_words: list[dict[str, Any]] = []
        col_buckets: list[list[dict[str, Any]]] = [[] for _ in range(6)]
        first_num_x = col_bounds[0][0]
        for w in ln:
            xc = (w["x0"] + w["x1"]) / 2.0
            if xc < first_num_x - 2.0:
                src_words.append(w)
            else:
                placed = False
                for bi, (bx0, bx1) in enumerate(col_bounds):
                    if bx0 - 2.0 <= xc <= bx1 + 2.0:
                        col_buckets[bi].append(w)
                        placed = True
                        break
                if not placed:
                    # Fallback nearest bin
                    dists = [(abs(xc - (bx0 + bx1) / 2.0), bi) for bi, (bx0, bx1) in enumerate(col_bounds)]
                    bi = min(dists)[1]
                    col_buckets[bi].append(w)

        src_text = " ".join(w["text"] for w in sorted(src_words, key=lambda x: x["x0"])).strip()
        # Clean extra space after numbered list dot if split, e.g., "1. First" -> "1. First"
        src_text = re.sub(r"\s+", " ", src_text).strip()

        vals: list[float | None] = []
        has_any_num = False
        for bi in range(6):
            raw_cell = _merge_cell_tokens(col_buckets[bi])
            if raw_cell:
                has_any_num = True
                vals.append(parse_num(raw_cell, dash_as_zero=True))
            else:
                vals.append(None)

        if not has_any_num:
            # Possible wrapped continuation line of a supplier name
            if src_text and not after_total:
                if out_rows and out_rows[-1]["row_type"] in ("supplier", "adjustment") and not re.match(r"^\d+\.", src_text):
                    # Check if previous line looks incomplete or this starts lowercase/continuation
                    if not src_text.lower().startswith("subtotal"):
                        out_rows[-1]["source_name"] = (out_rows[-1]["source_name"] + " " + src_text).strip()
                else:
                    pending_text.append(src_text)
            continue

        if pending_text:
            src_text = (" ".join(pending_text) + " " + src_text).strip()
            pending_text = []

        # On OGA / final generation charge lines, the single value sits in the rightmost column
        if after_total:
            # Find rightmost non-null value
            single_val = None
            for v in reversed(vals):
                if v is not None:
                    single_val = v
                    break
            # Also check if the numeric value ended up at the end of src_text
            if single_val is None:
                continue
            vals = [None, None, None, None, None, single_val]

        row_type, group = _classify_gen_row(src_text, after_total=after_total, cur_group=cur_group)
        if row_type == "subtotal" and group == "IPP":
            cur_group = "PSA"
        elif row_type == "total":
            after_total = True

        rec: dict[str, Any] = {
            "year": meta["year"],
            "month": meta["month"],
            "year_month": meta["year_month"],
            "row_type": row_type,
            "supplier_group": group,
            "source_name": src_text,
        }
        for cname, v in zip(num_col_names, vals):
            rec[cname] = v
        out_rows.append(rec)

        if row_type == "monthly_generation_charge":
            break

    # Sanity check
    if not any(r["row_type"] == "total" for r in out_rows):
        warnings_out.append("Missing TOTAL row")
    if not any(r["row_type"] == "monthly_generation_charge" for r in out_rows):
        warnings_out.append("Missing monthly GENERATION CHARGE row")

    return out_rows, warnings_out


# ---------------------------------------------------------------------------
# 5. Summary Builder
# ---------------------------------------------------------------------------
def build_monthly_residential_summary(
    df_typ: pd.DataFrame, df_sched: pd.DataFrame, df_gen: pd.DataFrame
) -> pd.DataFrame:
    months = sorted(set(df_gen["year_month"]).union(df_sched["year_month"]).union(df_typ["year_month"]))
    rows: list[dict[str, Any]] = []

    for ym in months:
        yr, mo = int(ym[:4]), int(ym[5:7])
        rec: dict[str, Any] = {"year": yr, "month": mo, "year_month": ym}

        # Generation PDF
        g = df_gen[df_gen["year_month"] == ym]
        g_charge = g[g["row_type"] == "monthly_generation_charge"]
        g_total = g[g["row_type"] == "total"]
        g_ipp = g[(g["row_type"] == "subtotal") & (g["supplier_group"] == "IPP")]
        g_psa = g[(g["row_type"] == "subtotal") & (g["supplier_group"] == "PSA")]
        g_wesm = g[g["row_type"] == "wesm"]
        rec["generation_charge_php_kwh"] = float(g_charge["avg_gen_cost_php_kwh"].iloc[0]) if len(g_charge) else None
        rec["total_kwh_purchased"] = float(g_total["kwh_purchased"].iloc[0]) if len(g_total) else None
        rec["ipp_share_pct"] = float(g_ipp["pct_total_kwh"].iloc[0]) if len(g_ipp) else None
        rec["psa_share_pct"] = float(g_psa["pct_total_kwh"].iloc[0]) if len(g_psa) else None
        rec["wesm_share_pct"] = float(g_wesm["pct_total_kwh"].iloc[0]) if len(g_wesm) else None

        # Schedule of Rates (Residential)
        s = df_sched[(df_sched["year_month"] == ym) & (df_sched["customer_class"].str.lower() == "residential")]

        def _tier_val(tier_substr: str, col: str) -> float | None:
            if col not in s.columns or s.empty:
                return None
            sub = s[s["rate_tier"].str.upper().str.contains(tier_substr, na=False)]
            if sub.empty:
                return None
            v = sub[col].iloc[0]
            return None if pd.isna(v) else float(v)

        rec["sched_generation_php_kwh"] = _tier_val("101 TO 200", "generation_per_kwh")
        rec["transmission_php_kwh"] = _tier_val("101 TO 200", "transmission_per_kwh")
        rec["ancillary_service_php_kwh"] = _tier_val("101 TO 200", "ancillary_service_per_kwh")
        rec["system_loss_php_kwh"] = _tier_val("101 TO 200", "system_loss_per_kwh")
        rec["dist_0_200_php_kwh"] = _tier_val("101 TO 200", "distribution_per_kwh")
        rec["dist_201_300_php_kwh"] = _tier_val("201 TO 300", "distribution_per_kwh")
        rec["dist_301_400_php_kwh"] = _tier_val("301 TO 400", "distribution_per_kwh")
        rec["dist_over_400_php_kwh"] = _tier_val("OVER 400", "distribution_per_kwh")

        uc_cols = [c for c in ("uc_me_spug_per_kwh", "uc_me_red_ci_per_kwh", "uc_ec_per_kwh", "uc_sd_per_kwh") if c in s.columns]
        sub_200 = s[s["rate_tier"].str.upper().str.contains("101 TO 200", na=False)]
        if not sub_200.empty and uc_cols:
            rec["universal_charge_total_php_kwh"] = round(sum(float(sub_200[c].iloc[0] or 0.0) for c in uc_cols), 4)
        else:
            rec["universal_charge_total_php_kwh"] = None

        rec["fit_all_php_kwh"] = _tier_val("101 TO 200", "fit_all_per_kwh")
        rec["gea_all_php_kwh"] = _tier_val("101 TO 200", "gea_all_per_kwh")
        rec["lifeline_subsidy_php_kwh"] = _tier_val("101 TO 200", "lifeline_subsidy_per_kwh")

        # Typical Consumption Bills (unit == 'php')
        t = df_typ[(df_typ["year_month"] == ym) & (df_typ["unit"] == "php")]

        def _bill(kwh: int, is_life: bool | None) -> float | None:
            if t.empty:
                return None
            sub = t[t["kwh"] == kwh]
            if is_life is not None:
                sub = sub[sub["is_lifeline"] == is_life]
            if sub.empty:
                return None
            return float(sub["total_bill"].iloc[0])

        rec["bill_lifeline_50kwh_php"] = _bill(50, True)
        rec["bill_lifeline_70kwh_php"] = _bill(70, True)
        rec["bill_lifeline_100kwh_php"] = _bill(100, True)
        rec["eff_rate_lifeline_100kwh_php_kwh"] = (
            round(rec["bill_lifeline_100kwh_php"] / 100.0, 4) if rec["bill_lifeline_100kwh_php"] is not None else None
        )
        rec["bill_nonlifeline_50kwh_php"] = _bill(50, False)
        rec["bill_nonlifeline_100kwh_php"] = _bill(100, False)
        rec["bill_200kwh_php"] = _bill(200, False)
        rec["bill_300kwh_php"] = _bill(300, False)
        rec["bill_400kwh_php"] = _bill(400, False)
        rec["bill_500kwh_php"] = _bill(500, False)
        rec["eff_rate_200kwh_php_kwh"] = (
            round(rec["bill_200kwh_php"] / 200.0, 4) if rec["bill_200kwh_php"] is not None else None
        )
        rec["eff_rate_300kwh_php_kwh"] = (
            round(rec["bill_300kwh_php"] / 300.0, 4) if rec["bill_300kwh_php"] is not None else None
        )
        rec["eff_rate_500kwh_php_kwh"] = (
            round(rec["bill_500kwh_php"] / 500.0, 4) if rec["bill_500kwh_php"] is not None else None
        )

        rows.append(rec)

    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 6. Verification Suite
# ---------------------------------------------------------------------------
def verify_outputs(
    df_manifest: pd.DataFrame,
    df_typ: pd.DataFrame,
    df_sched: pd.DataFrame,
    df_gen: pd.DataFrame,
    df_sum: pd.DataFrame,
    expected_months: int,
) -> bool:
    print("\n" + "=" * 78)
    print("MERALCO RATES ARCHIVE QA VERIFICATION")
    print("=" * 78)
    all_ok = True

    # 1. Manifest completeness
    exp_docs = expected_months * 3
    dl_ok = int(df_manifest["download_status"].isin(["OK", "CACHED"]).sum())
    parse_ok = int((df_manifest["parse_status"] == "OK").sum())
    ok1 = len(df_manifest) == exp_docs and dl_ok == exp_docs and parse_ok == exp_docs
    print(f"[{'PASS' if ok1 else 'FAIL'}] 1. Manifest: {len(df_manifest)}/{exp_docs} rows, {dl_ok}/{exp_docs} downloaded, {parse_ok}/{exp_docs} parsed OK")
    if not ok1:
        all_ok = False
        bad = df_manifest[(df_manifest["parse_status"] != "OK") | (~df_manifest["download_status"].isin(["OK", "CACHED"]))]
        for _, r in bad.head(15).iterrows():
            print(f"       BAD: {r['year_month']} {r['category']} dl={r['download_status']} parse={r['parse_status']} note={r.get('parse_note','')}")

    # 2. Month coverage across all 4 CSVs
    cov_ok = True
    for name, d in [
        ("typical_consumption", df_typ),
        ("schedule_of_rates", df_sched),
        ("generation_charge", df_gen),
        ("monthly_summary", df_sum),
    ]:
        n_m = d["year_month"].nunique() if not d.empty else 0
        if n_m != expected_months:
            cov_ok = False
        print(f"       - {name}: {len(d)} rows across {n_m}/{expected_months} months")
    print(f"[{'PASS' if cov_ok else 'FAIL'}] 2. Month coverage across all 4 data CSVs")
    if not cov_ok:
        all_ok = False

    # 3. Triple cross-check: generation charge across all 3 PDF families
    triple_fails: list[str] = []
    for _, r in df_sum.iterrows():
        ym = r["year_month"]
        g_pdf = r["generation_charge_php_kwh"]
        s_pdf = r["sched_generation_php_kwh"]
        t_sub = df_typ[(df_typ["year_month"] == ym) & (df_typ["unit"] == "php") & (df_typ["kwh"] == 200)]
        t_pdf = float(t_sub["generation_charge"].iloc[0]) / 200.0 if (not t_sub.empty and "generation_charge" in t_sub.columns) else None
        if pd.isna(g_pdf) or pd.isna(s_pdf) or t_pdf is None:
            triple_fails.append(f"{ym}: missing (gen={g_pdf}, sched={s_pdf}, typ={t_pdf})")
        else:
            d_gs = abs(float(g_pdf) - float(s_pdf))
            d_gt = abs(float(g_pdf) - float(t_pdf))
            if d_gs > 0.001 or d_gt > 0.005:
                triple_fails.append(f"{ym}: gen={g_pdf:.4f}, sched={s_pdf:.4f} (d={d_gs:.4f}), typ200={t_pdf:.4f} (d={d_gt:.4f})")
    ok3 = len(triple_fails) == 0
    print(f"[{'PASS' if ok3 else 'FAIL'}] 3. Triple cross-check (Gen vs Sched vs Typical-200kWh): {expected_months - len(triple_fails)}/{expected_months} matched")
    if not ok3:
        all_ok = False
        for msg in triple_fails[:15]:
            print(f"       MISMATCH: {msg}")

    # 4. Typical Bills row-sum & php vs php_per_kwh consistency
    typ_php = df_typ[df_typ["unit"] == "php"]
    typ_rate = df_typ[df_typ["unit"] == "php_per_kwh"]
    bad_sums = typ_php[typ_php["diff_vs_total"].abs() > 0.15]
    rate_mismatches: list[str] = []
    if not typ_php.empty and not typ_rate.empty:
        merged = typ_php[["year_month", "kwh", "is_lifeline", "total_bill"]].merge(
            typ_rate[["year_month", "kwh", "is_lifeline", "total_bill"]],
            on=["year_month", "kwh", "is_lifeline"],
            suffixes=("_php", "_rate"),
            how="outer",
        )
        for _, m in merged.iterrows():
            if pd.isna(m["total_bill_php"]) or pd.isna(m["total_bill_rate"]):
                rate_mismatches.append(f"{m['year_month']} {m['kwh']}kWh ll={m['is_lifeline']}: missing pair")
            else:
                diff = abs(float(m["total_bill_php"]) / float(m["kwh"]) - float(m["total_bill_rate"]))
                if diff > 0.005:
                    rate_mismatches.append(
                        f"{m['year_month']} {m['kwh']}kWh ll={m['is_lifeline']}: php/kwh={m['total_bill_php']/m['kwh']:.4f} vs rate={m['total_bill_rate']:.4f}"
                    )
    ok4 = len(bad_sums) == 0 and len(rate_mismatches) == 0 and len(typ_php) > 0
    print(
        f"[{'PASS' if ok4 else 'FAIL'}] 4. Typical Bills math: row_sum_fails={len(bad_sums)}/{len(typ_php)}, "
        f"php_vs_rate_fails={len(rate_mismatches)}"
    )
    if not ok4:
        all_ok = False
        for _, r in bad_sums.head(10).iterrows():
            print(f"       SUM FAIL: {r['year_month']} {r['kwh']}kWh ll={r['is_lifeline']} sum={r['computed_component_sum']:.2f} vs total={r['total_bill']:.2f} (diff={r['diff_vs_total']:.2f})")
        for msg in rate_mismatches[:10]:
            print(f"       RATE FAIL: {msg}")

    # 5. Generation PDF math check
    gen_fails: list[str] = []
    for ym in sorted(df_gen["year_month"].unique()):
        g = df_gen[df_gen["year_month"] == ym]
        tot = g[g["row_type"] == "total"]
        oga = g[g["row_type"] == "oga"]
        chg = g[g["row_type"] == "monthly_generation_charge"]
        if tot.empty or chg.empty:
            gen_fails.append(f"{ym}: missing total or monthly_generation_charge row")
            continue
        basic = float(tot["basic_gen_cost_php"].iloc[0] or 0.0)
        adj = float(tot["other_cost_adj_php"].iloc[0] or 0.0)
        tot_cost = float(tot["total_gen_cost_php"].iloc[0] or 0.0)
        if abs((basic + adj) - tot_cost) > 5.0:
            gen_fails.append(f"{ym}: basic({basic:.2f}) + adj({adj:.2f}) != total({tot_cost:.2f})")
        tot_avg = float(tot["avg_gen_cost_php_kwh"].iloc[0] or 0.0)
        oga_sum = float(oga["avg_gen_cost_php_kwh"].fillna(0.0).sum())
        m_chg = float(chg["avg_gen_cost_php_kwh"].iloc[0] or 0.0)
        if abs((tot_avg + oga_sum) - m_chg) > 0.001:
            gen_fails.append(f"{ym}: total_avg({tot_avg:.4f}) + oga({oga_sum:.4f}) != gen_charge({m_chg:.4f})")
    ok5 = len(gen_fails) == 0 and len(df_gen) > 0
    print(f"[{'PASS' if ok5 else 'FAIL'}] 5. Generation PDF reconciliation: {expected_months - len(gen_fails)}/{expected_months} passed")
    if not ok5:
        all_ok = False
        for msg in gen_fails[:15]:
            print(f"       GEN FAIL: {msg}")

    # Annual summary table
    print("\n--- Annual Average Residential Rates (200 kWh Effective PhP/kWh) ---")
    ann = (
        df_sum.groupby("year")
        .agg(
            months=("year_month", "count"),
            gen_charge_mean=("generation_charge_php_kwh", "mean"),
            eff_200_mean=("eff_rate_200kwh_php_kwh", "mean"),
            eff_200_min=("eff_rate_200kwh_php_kwh", "min"),
            eff_200_max=("eff_rate_200kwh_php_kwh", "max"),
            bill_200_mean=("bill_200kwh_php", "mean"),
        )
        .reset_index()
    )
    print(ann.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print("=" * 78)
    return all_ok


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description="Scrape and parse Meralco Rates Archive (2022-2026)")
    ap.add_argument("--start-year", type=int, default=2022)
    ap.add_argument("--end-year", type=int, default=2026)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--force-download", action="store_true")
    ap.add_argument("--parse-only", action="store_true")
    args = ap.parse_args()

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    expected_months = (args.end_year - args.start_year + 1) * 12

    if args.parse_only:
        print(f"[1/3] Loading cached PDFs for {args.start_year}-{args.end_year}...")
        manifest_recs = load_cached_records(args.start_year, args.end_year)
        print(f"      Found {len(manifest_recs)} cached PDF records.")
    else:
        print(f"[1/3] Discovering documents from {ARCHIVE_URL} ({args.start_year}-{args.end_year})...")
        index_recs = fetch_archive_index(args.start_year, args.end_year)
        print(f"      Discovered {len(index_recs)} documents.")
        if args.start_year == 2022 and args.end_year == 2026 and len(index_recs) != 180:
            print(f"      WARN: Expected 180 documents for 2022-2026, found {len(index_recs)}")

        print(f"[2/3] Downloading PDFs to {CACHE_DIR} (workers={args.workers})...")
        manifest_recs = download_pdfs(index_recs, workers=args.workers, force=args.force_download)
        ok_dl = sum(1 for r in manifest_recs if r["download_status"] in ("OK", "CACHED"))
        cached_dl = sum(1 for r in manifest_recs if r["download_status"] == "CACHED")
        print(f"      Downloaded/cached: {ok_dl}/{len(manifest_recs)} ({cached_dl} reused from cache).")

    print(f"[3/3] Parsing {len(manifest_recs)} PDFs...")
    typ_rows: list[dict[str, Any]] = []
    sched_rows: list[dict[str, Any]] = []
    gen_rows: list[dict[str, Any]] = []

    for rec in manifest_recs:
        p = Path(rec["local_path"])
        if rec.get("download_status") == "FAILED" or not p.exists():
            rec["parse_status"] = "SKIPPED"
            rec["parse_note"] = "PDF missing or download failed"
            rec["parsed_rows"] = 0
            continue
        try:
            cat = rec["category"]
            if cat == "typical-consumption-level":
                rows, warns = parse_typical_consumption_pdf(p, rec)
                typ_rows.extend(rows)
            elif cat == "summary-of-schedule-of-rates":
                rows, warns = parse_schedule_of_rates_pdf(p, rec)
                sched_rows.extend(rows)
            elif cat == "generation":
                rows, warns = parse_generation_pdf(p, rec)
                gen_rows.extend(rows)
            else:
                rows, warns = [], [f"Unknown category: {cat}"]

            rec["parsed_rows"] = len(rows)
            if rows and not any("Missing" in w or "No " in w for w in warns):
                rec["parse_status"] = "OK"
            else:
                rec["parse_status"] = "WARN" if rows else "FAILED"
            rec["parse_note"] = "; ".join(warns)
            if warns:
                print(f"      [{rec['parse_status']}] {rec['year_month']} {cat}: {rec['parse_note']}")
        except Exception as exc:
            rec["parse_status"] = "FAILED"
            rec["parsed_rows"] = 0
            rec["parse_note"] = f"{type(exc).__name__}: {exc}"
            print(f"      [FAILED] {rec['year_month']} {rec['category']}: {rec['parse_note']}")

    df_manifest = pd.DataFrame(manifest_recs)
    if not df_manifest.empty and "local_path" in df_manifest.columns:
        def _rel_posix(lp: Any) -> str:
            if not isinstance(lp, str) or not lp:
                return ""
            try:
                return Path(lp).resolve().relative_to(REPO_ROOT).as_posix()
            except ValueError:
                return Path(lp).name
        df_manifest["local_path"] = df_manifest["local_path"].map(_rel_posix)
    df_typ = pd.DataFrame(typ_rows)
    df_sched = pd.DataFrame(sched_rows)
    df_gen = pd.DataFrame(gen_rows)
    df_sum = build_monthly_residential_summary(df_typ, df_sched, df_gen)

    # Order columns cleanly
    typ_lead = [
        "year", "month", "year_month", "unit", "section_label", "is_lifeline", "kwh",
        "generation_charge", "power_act_reduction", "transmission_charge", "ancillary_service_charge",
        "system_loss_charge", "distribution_charge", "supply_charge", "supply_cust_charge",
        "metering_charge", "metering_cust_charge", "distribution_rate_true_up",
        "awat_1", "awat_2", "awat_3", "rab_refund",
        "one_time_reset_fee_adj", "reg_reset_fees_adj", "lifeline_rate_adjustment",
        "senior_citizen_subsidy", "rpt_charge", "rpt_adj", "lft_charge", "lft_adj", "vat", "energy_tax",
        "universal_charge", "fit_all", "gea_all", "lifeline_discount", "lifeline_rate_subsidy",
        "total_bill", "computed_component_sum", "diff_vs_total", "eff_php_per_kwh", "footnote",
    ]
    if not df_typ.empty:
        cols = [c for c in typ_lead if c in df_typ.columns] + [c for c in df_typ.columns if c not in typ_lead]
        df_typ = df_typ[cols].sort_values(["year", "month", "unit", "is_lifeline", "kwh"], ascending=[True, True, True, False, True])

    sched_lead = [
        "year", "month", "year_month", "customer_class", "rate_tier",
        "generation_per_kwh", "power_act_reduction_per_kwh",
        "transmission_per_kwh", "transmission_per_kw",
        "ancillary_service_per_kwh", "ancillary_service_per_kw",
        "system_loss_per_kwh", "distribution_per_kwh", "distribution_per_kw",
        "supply_per_kwh", "supply_per_cust_mo", "metering_per_kwh", "metering_per_cust_mo",
        "distribution_rate_true_up_per_kwh", "dist_rate_true_up_1_per_kwh",
        "dist_rate_true_up_2_per_kwh", "dist_rate_true_up_3_per_kwh", "dist_rate_true_up_4_per_kwh",
        "awat_1_per_kwh", "awat_2_per_kwh", "awat_3_per_kwh",
        "rab_refund_per_kwh", "one_time_reset_fee_adj_per_kwh", "reg_reset_fees_adj_per_kwh",
        "senior_citizen_subsidy_per_kwh", "rpt_charge_per_kwh", "rpt_adj_per_kwh",
        "uc_me_spug_per_kwh", "uc_me_red_ci_per_kwh", "uc_ec_per_kwh", "uc_sd_per_kwh",
        "fit_all_per_kwh", "gea_all_per_kwh", "power_factor_penalty", "power_factor_disc",
        "lifeline_subsidy_per_kwh", "lifeline_rate_adjustment_per_kwh",
        "lifeline_discount_pct", "special_discount_pct",
    ]
    if not df_sched.empty:
        cols = [c for c in sched_lead if c in df_sched.columns] + [c for c in df_sched.columns if c not in sched_lead]
        df_sched = df_sched[cols]

    atomic_write_csv(df_manifest, OUT_DIR / "meralco_archive_manifest_2022_2026.csv")
    atomic_write_csv(df_typ, OUT_DIR / "meralco_typical_consumption_bills_2022_2026.csv")
    atomic_write_csv(df_sched, OUT_DIR / "meralco_schedule_of_rates_2022_2026.csv")
    atomic_write_csv(df_gen, OUT_DIR / "meralco_generation_charge_breakdown_2022_2026.csv")
    atomic_write_csv(df_sum, OUT_DIR / "meralco_monthly_residential_summary_2022_2026.csv")
    print(f"\nSaved 5 CSVs to {OUT_DIR}")

    ok = verify_outputs(df_manifest, df_typ, df_sched, df_gen, df_sum, expected_months=expected_months)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
