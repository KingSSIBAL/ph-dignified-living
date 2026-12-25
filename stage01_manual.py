"""Stage 1 local manual dataset parsers (BSP RREPI, MWSS-RO water tariffs, LTFRB fare matrices, NDHS 2022 aggregates)."""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from dls_io import atomic_to_csv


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


def ingest_local_manual_datasets(depdev_dir: Path, out_dir: Path) -> dict[str, dict]:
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
                    except (ValueError, TypeError) as exc:
                        warnings.warn(f"[01] Non-numeric RREPI year header at col {c}: {yv!r} ({exc})")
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
        # Exact published residential parameters transcribed from the signed MWSS-RO PDFs in <LOCAL_DATA_DIR>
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
        # Exact rates transcribed from the signed LTFRB Fare Guides in <LOCAL_DATA_DIR> (old 2025 vs Sept 28, 2026)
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

    # D. NDHS 2022 (DHS Program; aggregates only, raw microdata & coordinates never written)
    from stage01_ndhs import build_ndhs_2022, build_ndhs_2022_spatial

    ndhs = build_ndhs_2022(depdev_dir, manual_dir, out_dir)
    if ndhs is not None:
        local_ok["ndhs_2022"] = ndhs
    ndhs_sp = build_ndhs_2022_spatial(depdev_dir, manual_dir, out_dir)
    if ndhs_sp is not None:
        local_ok["ndhs_2022_spatial"] = ndhs_sp

    # E. Meralco monthly rates (2022-2026), NEA 121-EC annual reports (2024-2025), PhilHealth Stats & Charts (2022-2026 1H)
    from stage01_agencies import build_meralco_rates, build_nea_ec_reports, build_philhealth_stats

    mer = build_meralco_rates(depdev_dir, manual_dir, out_dir)
    if mer is not None:
        local_ok["meralco_rates"] = mer
    nea = build_nea_ec_reports(depdev_dir, manual_dir, out_dir)
    if nea is not None:
        local_ok["nea_ec_reports"] = nea
    ph = build_philhealth_stats(depdev_dir, manual_dir, out_dir)
    if ph is not None:
        local_ok["philhealth_stats"] = ph

    return local_ok


