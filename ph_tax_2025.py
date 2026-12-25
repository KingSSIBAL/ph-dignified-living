"""2025 Philippine Statutory Gross-to-Net and Exact Piecewise Net-to-Gross Engine.

Sources:
  - RA 11199 (SSS Jan 2025): 15% total (5% EE, 10% ER), MSC PHP 5,000-35,000 in PHP 500 steps
  - RA 11223 (PhilHealth 2025): 5% total (2.5% EE, 2.5% ER), floor PHP 10,000, cap PHP 100,000
  - HDMF Circular No. 460 (Pag-IBIG): 1% EE (<= PHP 1,500) / 2% EE (> PHP 1,500), cap PHP 10,000 MFS
  - RA 10963 (TRAIN Law 2023-2025+): annual progressive income tax schedule; 13th month exempt <= PHP 90,000
"""
from __future__ import annotations

import math

# Piecewise-monotone centavo intervals where net_mo(g) is strictly increasing:
# Pag-IBIG jumps at PHP 1,500.00 -> 1,500.01; SSS MSC jumps at PHP 5,250, 5,750, ..., 34,750.
_MONOTONE_SEGMENTS_C: tuple[tuple[int, int], ...] = (
    (0, 150000),
    (150001, 524999),
    *tuple((b * 100, (b + 500) * 100 - 1) for b in range(5250, 34750, 500)),
)


def _clean_nonneg(val: float) -> float:
    x = float(val)
    return x if (math.isfinite(x) and x > 0.0) else 0.0


def sss_2025(gross_mo: float) -> dict[str, float]:
    """Jan 2025 SSS schedule (RA 11199): 15% total (5% EE, 10% ER), MSC PHP 5,000-35,000."""
    g = _clean_nonneg(gross_mo)
    msc = min(35000.0, max(5000.0, math.floor((g + 250.0) / 500.0) * 500.0))
    return {
        "msc": msc,
        "ee": round(0.05 * msc, 2),
        "er": round(0.10 * msc, 2),
        "ec": 10.0 if msc < 15000.0 else 30.0,
    }


def philhealth_2025(gross_mo: float) -> dict[str, float]:
    """2025 PhilHealth schedule (RA 11223): 5% total (2.5% EE, 2.5% ER), floor PHP 10k, cap PHP 100k."""
    base = min(100000.0, max(10000.0, _clean_nonneg(gross_mo)))
    return {
        "base": base,
        "ee": round(0.025 * base, 2),
        "er": round(0.025 * base, 2),
    }


def pagibig_2025(gross_mo: float) -> dict[str, float]:
    """Pag-IBIG schedule (HDMF Circ. No. 460): 2% EE (>PHP 1,500) capped at PHP 10,000 MFS (max PHP 200)."""
    g = _clean_nonneg(gross_mo)
    mfs = min(g, 10000.0)
    ee_rate = 0.01 if g <= 1500.0 else 0.02
    return {
        "mfs": mfs,
        "ee": round(ee_rate * mfs, 2),
        "er": round(0.02 * mfs, 2),
    }


def train_2025_annual_tax(taxable_annual: float) -> float:
    """RA 10963 (TRAIN Law) personal income tax schedule effective 2023-2025+."""
    x = _clean_nonneg(taxable_annual)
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
    g = _clean_nonneg(gross_mo)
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
    """Return the exact minimum gross salary (in centavos) whose net_mo >= target_net_mo.

    Searches piecewise across all SSS MSC and Pag-IBIG discontinuity intervals in ascending
    order so downward net-pay jumps at bracket boundaries never cause overshoot.
    """
    target = _clean_nonneg(target_net_mo)
    if target <= 0.0:
        return {
            "gross_mo": 0.0,
            "sss_ee": 0.0,
            "sss_er": 0.0,
            "sss_ec": 0.0,
            "philhealth_ee": 0.0,
            "philhealth_er": 0.0,
            "pagibig_ee": 0.0,
            "pagibig_er": 0.0,
            "ee_contrib_mo": 0.0,
            "er_contrib_mo": 0.0,
            "tax_mo": 0.0,
            "net_mo": 0.0,
            "net_basic_mo": 0.0,
            "total_wedge_mo": 0.0,
            "employer_cost_mo": 0.0,
        }

    def _net_c(cents: int) -> float:
        return gross_to_net_2025(cents / 100.0, include_13th_month=include_13th_month)["net_mo"]

    lo_c, hi_c = -1, -1
    for seg_lo, seg_hi in _MONOTONE_SEGMENTS_C:
        if _net_c(seg_hi) >= target - 1e-9:
            lo_c, hi_c = seg_lo, seg_hi
            break

    if lo_c < 0:
        lo_c = 3475000
        hi_c = max(int(round((target * 1.8 + 5000.0) * 100)), 4000000)
        while _net_c(hi_c) < target - 1e-9:
            hi_c = int(hi_c * 1.5)

    while lo_c < hi_c:
        mid_c = (lo_c + hi_c) // 2
        if _net_c(mid_c) < target - 1e-9:
            lo_c = mid_c + 1
        else:
            hi_c = mid_c

    return gross_to_net_2025(lo_c / 100.0, include_13th_month=include_13th_month)


if __name__ == "__main__":
    for tgt in (0.0, 985.0, 4644.02, 12000.0, 20000.0, 30000.0, 45000.0, 80000.0, 150000.0):
        for inc13 in (False, True):
            r = solve_gross_from_net_2025(tgt, include_13th_month=inc13)
            assert r["net_mo"] >= tgt - 1e-9, f"Under-target at {tgt} (13th={inc13}): {r['net_mo']}"
            prev = gross_to_net_2025(max(0.0, r["gross_mo"] - 0.01), include_13th_month=inc13)
            if r["gross_mo"] > 0.0:
                assert prev["net_mo"] < tgt - 1e-9, f"Non-minimal gross at {tgt} (13th={inc13}): {r['gross_mo']}"
    print("[ph_tax_2025] Exact piecewise statutory tax self-test PASSED.")
