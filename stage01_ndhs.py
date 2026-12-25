"""Stage 1 NDHS 2022 (Philippines DHS-8) local parser: weighted regional aggregates and 112-domain spatial aggregates only (no microdata or coordinates written)."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pandas as pd

from dls_io import (
    REGN_18_ORDER,
    REGN_SHORT_MAP,
    atomic_to_csv,
    external_cache_dir,
    haversine_km,
    taylor_se_ratio,
)

OUT_COLS = ["indicator", "label", "domain", "module", "regn", "region_short", "area",
            "value_pct", "se_pp", "n_unweighted", "low_n_flag", "note"]

SPATIAL_OUT_COLS = [
    "atomic_domain", "ndhs_n_clusters", "ndhs_pct_pip", "ndhs_n_hh", "low_n_flag",
    "ndhs_ntl_mean", "ndhs_travel_min_mean", "ndhs_hfp_mean", "ndhs_evi_2020",
    "ndhs_aridity_2020", "ndhs_lst_day_2020", "ndhs_precip_2020", "ndhs_un_dens_2020",
    "ndhs_wealth_mean", "ndhs_wealth_sd", "ndhs_water_basic_pct", "ndhs_san_basic_pct",
    "ndhs_clean_cook_pct", "ndhs_fin_all3_pct", "note",
]

# HDX COD-AB pcode prefix -> 2022 NDHS DHSREGCO (1..17)
_PCODE_TO_DHSREG = {f"PHL.{i:03d}": i for i in range(1, 15)}
_PCODE_TO_DHSREG.update({"PHL.015": 16, "PHL.016": 17, "PHL.017": 15})
_DOM_ALIAS = {"DAVAO DE ORO (COMPOSTELA VALLEY)": "DAVAO DE ORO"}

# NDHS hv024/v024 (1..17) -> project regn. Only code 15 (BARMM) differs (project code 19).
_NDHS_TO_REGN = {i: i for i in range(1, 18)}
_NDHS_TO_REGN[15] = 19

WATER_IMPROVED = {11, 12, 13, 14, 21, 31, 41, 51, 61, 62, 71, 72}
TOILET_IMPROVED = {11, 12, 13, 15, 21, 22, 41}
CLEAN_FUEL = {1, 2, 3, 4, 5, 6}

LABELS = {
    "water_improved": ("Improved drinking water source", "WASH", "HR"),
    "water_basic": ("Basic water (improved, on premises or <=30 min)", "WASH", "HR"),
    "water_on_premises": ("Improved water on premises", "WASH", "HR"),
    "sanitation_improved": ("Improved toilet facility", "WASH", "HR"),
    "sanitation_basic": ("Basic sanitation (improved, not shared)", "WASH", "HR"),
    "open_defecation": ("No toilet facility (open defecation)", "WASH", "HR"),
    "hygiene_basic": ("Basic hygiene (observed handwashing place, water and soap)", "WASH", "HR"),
    "sanitation_hygiene": ("Basic sanitation and basic hygiene", "WASH", "HR"),
    "electricity": ("Household has electricity", "Energy", "HR"),
    "elec_fridge": ("Electricity and refrigerator", "Energy", "HR"),
    "clean_cooking": ("Clean primary cooking fuel", "Energy", "HR"),
    "finished_floor": ("Finished floor material", "Housing", "HR"),
    "finished_wall": ("Finished wall material", "Housing", "HR"),
    "finished_roof": ("Finished roof material", "Housing", "HR"),
    "finished_all3": ("Finished floor, wall and roof", "Housing", "HR"),
    "sleeping_density_ok": ("<=3 persons per sleeping room", "Housing", "HR"),
    "philhealth_covered": ("Covered by PhilHealth (member or dependent)", "Health", "PR"),
    "women_distance_barrier": ("Women 15-49: distance to facility a big problem", "Health", "IR"),
    "anc4plus": ("Last birth (5y): 4+ antenatal visits", "Health", "IR"),
    "facility_delivery": ("Last birth (5y): delivered in a health facility", "Health", "IR"),
}


def _find_dta(code: str, bases: list[Path]) -> Path | None:
    for b in bases:
        for sub in (b / f"{code}DT", b):
            for ext in ("DTA", "dta"):
                for nm in (f"{code}FL.{ext}", f"{code}fl.{ext}"):
                    p = sub / nm
                    if p.exists() and p.stat().st_size > 0:
                        return p
    return None


def _tab(rows: list[dict], key: str, v: np.ndarray, w: np.ndarray, st: np.ndarray, cl: np.ndarray,
         regn: np.ndarray, urb: np.ndarray, note: str) -> None:
    lab, dom, mod = LABELS[key]
    ok = np.isfinite(v) & np.isfinite(w) & (w > 0)

    def _row(mask: np.ndarray, rg: int, area: str, nt: str) -> None:
        m = mask & ok
        n = int(m.sum())
        val = se = np.nan
        if n >= 25:
            den = float(w[m].sum())
            val = round(float((v[m] * w[m]).sum() / den) * 100.0, 2)
            se = round(taylor_se_ratio(v[m] * w[m], w[m], st[m], cl[m]) * 100.0, 2)
        rows.append({
            "indicator": key, "label": lab, "domain": dom, "module": mod, "regn": rg,
            "region_short": "Philippines" if rg == 0 else REGN_SHORT_MAP[rg], "area": area,
            "value_pct": val, "se_pp": se, "n_unweighted": n, "low_n_flag": int(n < 50),
            "note": ("suppressed n<25" if n < 25 else nt),
        })

    allm = np.ones(len(v), dtype=bool)
    _row(allm, 0, "Total", note)
    _row(urb == 1, 0, "Urban", note)
    _row(urb == 2, 0, "Rural", note)
    for rg in REGN_18_ORDER:
        if rg == 18:
            _row(np.isin(regn, [6, 7]), 18, "Total", "Proxy: pooled W. & C. Visayas (pre-RA 12000 NDHS)")
        else:
            _row(regn == rg, rg, "Total", note)


def build_ndhs_2022(depdev_dir: Path, manual_dir: Path, out_dir: Path) -> dict | None:
    """Parse local NDHS 2022 HR/PR/IR Stata files into weighted regional aggregates (e1_ndhs_2022_regional_indicators.csv)."""
    bases = [manual_dir / "ndhs_2022", manual_dir, depdev_dir]
    hr_p = _find_dta("PHHR82", bases)
    if hr_p is None:
        return None
    try:
        rows: list[dict] = []
        # ---- HR: household recode (weights = hv005/1e6 x de jure members) ----
        cols = ["hv005", "hv009", "hv012", "hv021", "hv022", "hv024", "hv025", "hv201", "hv204", "hv205", "hv206",
                "hv209", "hv213", "hv214", "hv215", "hv216", "hv225", "hv226", "hv230a", "hv230b", "hv232"]
        hr = pd.read_stata(hr_p, columns=cols, convert_categoricals=False)
        n_hh = len(hr)
        w = (hr["hv005"] / 1e6 * hr["hv012"]).to_numpy(dtype=float)
        st, cl = hr["hv022"].to_numpy(), hr["hv021"].to_numpy()
        regn = hr["hv024"].map(_NDHS_TO_REGN).to_numpy()
        urb = hr["hv025"].to_numpy()

        imp_w = hr["hv201"].isin(WATER_IMPROVED)
        t_ok = hr["hv204"].notna() & ((hr["hv204"] == 996) | (hr["hv204"] <= 30))
        t_valid = (hr["hv204"] == 996) | (hr["hv204"] <= 30) | (hr["hv204"] < 997)
        water_basic = np.where(imp_w, np.where(t_valid, t_ok.astype(float), np.nan), 0.0)
        imp_t = hr["hv205"].isin(TOILET_IMPROVED)
        san_basic = np.where(~imp_t, 0.0, np.where(hr["hv225"] == 0, 1.0, np.where(hr["hv225"] == 1, 0.0, np.nan)))
        obs = hr["hv230a"].isin([1, 2])
        hyg = np.where(obs, ((hr["hv230b"] == 1) & (hr["hv232"] == 1)).astype(float), np.nan)
        hyg = np.where(obs & (hr["hv230b"].isna() | hr["hv232"].isna()), np.nan, hyg)
        san_hyg = np.where(np.isnan(san_basic) | np.isnan(hyg), np.nan, san_basic * hyg)
        fin = lambda c: hr[c].between(30, 39)  # noqa: E731
        f_all = (fin("hv213") & fin("hv214") & fin("hv215")).astype(float).to_numpy()
        dens = np.where(hr["hv216"] >= 1, (hr["hv009"] / hr["hv216"].clip(lower=1) <= 3.0).astype(float), np.nan)

        hr_ind = {
            "water_improved": imp_w.astype(float).to_numpy(),
            "water_basic": water_basic,
            "water_on_premises": (imp_w & (hr["hv204"] == 996)).astype(float).to_numpy(),
            "sanitation_improved": imp_t.astype(float).to_numpy(),
            "sanitation_basic": san_basic,
            "open_defecation": (hr["hv205"] == 31).astype(float).to_numpy(),
            "hygiene_basic": hyg,
            "sanitation_hygiene": san_hyg,
            "electricity": (hr["hv206"] == 1).astype(float).to_numpy(),
            "elec_fridge": ((hr["hv206"] == 1) & (hr["hv209"] == 1)).astype(float).to_numpy(),
            "clean_cooking": np.where(hr["hv226"] == 95, np.nan, hr["hv226"].isin(CLEAN_FUEL).astype(float)),
            "finished_floor": fin("hv213").astype(float).to_numpy(),
            "finished_wall": fin("hv214").astype(float).to_numpy(),
            "finished_roof": fin("hv215").astype(float).to_numpy(),
            "finished_all3": f_all,
            "sleeping_density_ok": dens,
        }
        for k, v in hr_ind.items():
            _tab(rows, k, np.asarray(v, dtype=float), w, st, cl, regn, urb, "NDHS 2022 HR; person-weighted (hv005 x de jure members)")

        # ---- PR: PhilHealth coverage, de jure persons ----
        n_persons = 0
        pr_p = _find_dta("PHPR82", bases)
        if pr_p is not None:
            pr = pd.read_stata(pr_p, columns=["hv005", "hv021", "hv022", "hv024", "hv025", "hv102", "sh20a"], convert_categoricals=False)
            pr = pr[pr["hv102"] == 1]
            n_persons = len(pr)
            v = np.where(pr["sh20a"].isin([1, 2, 3, 4, 5]), pr["sh20a"].isin([1, 2, 3, 4]).astype(float), np.nan)
            _tab(rows, "philhealth_covered", v, (pr["hv005"] / 1e6).to_numpy(dtype=float), pr["hv022"].to_numpy(), pr["hv021"].to_numpy(),
                 pr["hv024"].map(_NDHS_TO_REGN).to_numpy(), pr["hv025"].to_numpy(), "NDHS 2022 PR; de jure persons (sh20a 1-4 = member or dependent)")

        # ---- IR: women 15-49 ----
        n_women = 0
        ir_p = _find_dta("PHIR82", bases)
        if ir_p is not None:
            ir = pd.read_stata(ir_p, columns=["v005", "v021", "v022", "v024", "v025", "v467d", "m14_1", "m15_1"], convert_categoricals=False)
            n_women = len(ir)
            wi = (ir["v005"] / 1e6).to_numpy(dtype=float)
            sti, cli = ir["v022"].to_numpy(), ir["v021"].to_numpy()
            ri = ir["v024"].map(_NDHS_TO_REGN).to_numpy()
            ui = ir["v025"].to_numpy()
            dist = np.where(ir["v467d"].isin([0, 1, 2]), (ir["v467d"] == 1).astype(float), np.nan)
            anc = np.where(ir["m14_1"].notna() & (ir["m14_1"] != 98), (ir["m14_1"] >= 4).astype(float), np.nan)
            fac = np.where(ir["m15_1"].notna(), ir["m15_1"].between(20, 39).astype(float), np.nan)
            for k, v, nt in [
                ("women_distance_barrier", dist, "NDHS 2022 IR; women 15-49"),
                ("anc4plus", anc, "NDHS 2022 IR; women with a birth in last 5 years (m14_1)"),
                ("facility_delivery", fac, "NDHS 2022 IR; women with a birth in last 5 years (m15_1)"),
            ]:
                _tab(rows, k, np.asarray(v, dtype=float), wi, sti, cli, ri, ui, nt)

        out = pd.DataFrame(rows)[OUT_COLS]
        atomic_to_csv(out, out_dir / "e1_ndhs_2022_regional_indicators.csv", index=False)

        def _nat(k: str) -> float:
            s = out[(out["indicator"] == k) & (out["regn"] == 0) & (out["area"] == "Total")]["value_pct"]
            return float(s.iloc[0]) if len(s) else float("nan")

        return {
            "dataset_id": "ndhs_2022",
            "status": "OK_LOCAL",
            "rows": len(out),
            "url": "https://www.dhsprogram.com/data/dataset/Philippines_Standard-DHS_2022.cfm",
            "local_file": "e1_ndhs_2022_regional_indicators.csv",
            "note": (f"NDHS 2022 HR/PR/IR (N_hh={n_hh:,}, N_persons={n_persons:,}, N_women={n_women:,}): PH basic water {_nat('water_basic'):.1f}%, "
                     f"basic sanitation {_nat('sanitation_basic'):.1f}%, clean cooking {_nat('clean_cooking'):.1f}%, PhilHealth {_nat('philhealth_covered'):.1f}%, "
                     f"facility delivery {_nat('facility_delivery'):.1f}%; aggregates only; no anthropometry/anemia in 2022 round"),
        }
    except Exception as exc:  # noqa: BLE001
        print(f"  [01] WARN: NDHS parse failed: {exc}")
        return None


def _find_file(rel_candidates: list[str], bases: list[Path]) -> Path | None:
    for b in bases:
        for rel in rel_candidates:
            p = b / rel
            if p.exists() and p.stat().st_size > 0:
                return p
    return None


def _read_dbf(path: Path) -> pd.DataFrame:
    """Pure-Python dBASE III reader for DHS GPS shapefile attributes (.dbf)."""
    with path.open("rb") as f:
        hdr = f.read(32)
        nrec, hlen, rlen = struct.unpack("<IHH", hdr[4:12])
        fields: list[tuple[str, str, int]] = []
        while True:
            b = f.read(1)
            if not b or b == b"\r":
                break
            desc = b + f.read(31)
            name = desc[:11].split(b"\x00")[0].decode("ascii", "replace")
            fields.append((name, chr(desc[11]), desc[16]))
        f.seek(hlen)
        rows = []
        for _ in range(nrec):
            rec = f.read(rlen)
            if not rec or rec[0:1] == b"*":
                continue
            pos = 1
            row: dict = {}
            for name, ftype, flen in fields:
                raw = rec[pos : pos + flen].decode("latin1").strip()
                pos += flen
                if ftype in ("N", "F"):
                    row[name] = float(raw) if raw and raw != "." else np.nan
                else:
                    row[name] = raw
            rows.append(row)
    return pd.DataFrame(rows)


def _pip_ring(px: float, py: float, ring: list) -> bool:
    inside = False
    n = len(ring)
    j = n - 1
    for i in range(n):
        xi, yi = ring[i][0], ring[i][1]
        xj, yj = ring[j][0], ring[j][1]
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / ((yj - yi) if (yj != yi) else 1e-15) + xi):
            inside = not inside
        j = i
    return inside


def _pip_geom(px: float, py: float, geom: dict) -> bool:
    polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
    for poly in polys:
        if _pip_ring(px, py, poly[0]):
            if not any(_pip_ring(px, py, hole) for hole in poly[1:]):
                return True
    return False


def _feat_reg_ok(feat_dom: str, feat_drg: int, drg: int) -> bool:
    return (feat_drg == drg) or (feat_dom == "COTABATO CITY" and drg in (12, 15))


def _wmean_sd(vals: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    ok = np.isfinite(vals) & np.isfinite(w) & (w > 0)
    if not ok.any():
        return np.nan, np.nan
    vv, ww = vals[ok], w[ok]
    mu = float((vv * ww).sum() / ww.sum())
    var = float((ww * (vv - mu) ** 2).sum() / ww.sum())
    return mu, float(np.sqrt(max(var, 0.0)))


def build_ndhs_2022_spatial(depdev_dir: Path, manual_dir: Path, out_dir: Path) -> dict | None:
    """Map NDHS 2022 GPS clusters + GIS covariates + HR wealth/deprivations to atomic domains (aggregates only)."""
    bases = [manual_dir / "ndhs_2022", manual_dir, depdev_dir]
    ge_p = _find_file(
        ["PHGE81FL/PHGE81FL.dbf", "PHGE81FL/phge81fl.dbf", "PHGE81FL.dbf", "phge81fl.dbf"],
        bases,
    )
    gc_p = _find_file(
        ["PHGC81FL/PHGC81FL.csv", "PHGC81FL/phgc81fl.csv", "PHGC81FL.csv", "phgc81fl.csv"],
        bases,
    )
    if ge_p is None or gc_p is None:
        return None
    try:
        ge = _read_dbf(ge_p)
        ge = ge[
            ge["LATNUM"].notna()
            & ge["LONGNUM"].notna()
            & (ge["LATNUM"] != 0.0)
            & (ge["LONGNUM"] != 0.0)
        ].copy()
        ge["DHSCLUST"] = ge["DHSCLUST"].astype(int)
        ge["DHSREGCO"] = ge["DHSREGCO"].astype(int)

        gj_path = external_cache_dir() / "phl_adm2_simplified.geojson"
        feats: list[dict] = []
        if gj_path.exists():
            gj = json.loads(gj_path.read_text(encoding="utf-8"))
            for f in gj.get("features", []):
                props = f.get("properties", {})
                pc = str(props.get("pcode", ""))
                # Skip Lanao del Norte municipality of Bacolod (collides with Bacolod City HUC name)
                if pc == "PHL.010.003.001":
                    continue
                dhs_rg = _PCODE_TO_DHSREG.get(pc[:7])
                if dhs_rg is None:
                    continue
                dom = _DOM_ALIAS.get(str(props.get("atomic_domain", "")), str(props.get("atomic_domain", "")))
                feats.append({
                    "atomic_domain": dom,
                    "adm_level": int(props.get("adm_level", 2)),
                    "dhs_reg": dhs_rg,
                    "centroid_lat": float(props["centroid_lat"]),
                    "centroid_lon": float(props["centroid_lon"]),
                    "bbox": props["bbox"],
                    "geometry": f["geometry"],
                })
            # Check HUCs/NCR cities (adm_level 3) before encompassing provinces (adm_level 2)
            feats.sort(key=lambda x: -x["adm_level"])
        else:
            cen_p = out_dir / "e1_phl_adm2_centroids_W.csv"
            if not cen_p.exists():
                return None
            cen = pd.read_csv(cen_p)
            for _, cr in cen.iterrows():
                pc = str(cr.get("pcode", ""))
                if pc == "PHL.010.003.001":
                    continue
                dhs_rg = _PCODE_TO_DHSREG.get(pc[:7])
                if dhs_rg is None:
                    continue
                dom = _DOM_ALIAS.get(str(cr["atomic_domain"]), str(cr["atomic_domain"]))
                feats.append({
                    "atomic_domain": dom,
                    "adm_level": int(cr.get("adm_level", 2)),
                    "dhs_reg": dhs_rg,
                    "centroid_lat": float(cr["centroid_lat"]),
                    "centroid_lon": float(cr["centroid_lon"]),
                    "bbox": None,
                    "geometry": None,
                })

        c_lats = np.array([f["centroid_lat"] for f in feats], dtype=float)
        c_lons = np.array([f["centroid_lon"] for f in feats], dtype=float)
        c_doms = [f["atomic_domain"] for f in feats]
        c_drgs = [f["dhs_reg"] for f in feats]

        mdom: list[str] = []
        mmeth: list[str] = []
        for _, r in ge.iterrows():
            px, py = float(r["LONGNUM"]), float(r["LATNUM"])
            drg = int(r["DHSREGCO"])
            found = None
            for f in feats:
                if f["geometry"] is None or not _feat_reg_ok(f["atomic_domain"], f["dhs_reg"], drg):
                    continue
                bb = f["bbox"]
                if bb[0] <= px <= bb[2] and bb[1] <= py <= bb[3] and _pip_geom(px, py, f["geometry"]):
                    found = f["atomic_domain"]
                    break
            if found is not None:
                mdom.append(found)
                mmeth.append("pip")
            else:
                dists = haversine_km(py, px, c_lats, c_lons)
                mask = np.array([_feat_reg_ok(c_doms[i], c_drgs[i], drg) for i in range(len(feats))], dtype=bool)
                idx = int(np.argmin(np.where(mask, dists, np.inf))) if mask.any() else int(np.argmin(dists))
                mdom.append(c_doms[idx])
                mmeth.append("nn_same_reg")

        ge["atomic_domain"] = mdom
        ge["match_method"] = mmeth
        n_pip = int((ge["match_method"] == "pip").sum())

        gc = pd.read_csv(gc_p)
        gc["DHSCLUST"] = gc["DHSCLUST"].astype(int)
        m = ge[["DHSCLUST", "atomic_domain", "match_method"]].merge(gc, on="DHSCLUST", how="left").copy()
        m["is_pip"] = (m["match_method"] == "pip").astype(float)

        gc_dom = m.groupby("atomic_domain", as_index=False).agg(
            ndhs_n_clusters=("DHSCLUST", "size"),
            ndhs_pct_pip=("is_pip", lambda s: round(float(s.mean()) * 100.0, 1)),
            ndhs_ntl_mean=("Nightlights_Composite", "mean"),
            ndhs_travel_min_mean=("Travel_Times", "mean"),
            ndhs_hfp_mean=("Global_Human_Footprint", "mean"),
            ndhs_evi_2020=("Enhanced_Vegetation_Index_2020", "mean"),
            ndhs_aridity_2020=("Aridity_2020", "mean"),
            ndhs_lst_day_2020=("Day_Land_Surface_Temp_2020", "mean"),
            ndhs_precip_2020=("Precipitation_2020", "mean"),
            ndhs_un_dens_2020=("UN_Population_Density_2020", "mean"),
        )
        for col in (
            "ndhs_ntl_mean", "ndhs_travel_min_mean", "ndhs_hfp_mean", "ndhs_evi_2020",
            "ndhs_aridity_2020", "ndhs_lst_day_2020", "ndhs_precip_2020", "ndhs_un_dens_2020",
        ):
            gc_dom[col] = gc_dom[col].round(4)

        hr_p = _find_dta("PHHR82", bases)
        if hr_p is not None:
            hr_cols = ["hv001", "hv005", "hv012", "hv271", "hv201", "hv204", "hv205", "hv225", "hv226", "hv213", "hv214", "hv215"]
            hr = pd.read_stata(hr_p, columns=hr_cols, convert_categoricals=False)
            hr["hv001"] = hr["hv001"].astype(int)
            hr["w"] = (hr["hv005"] / 1e6 * hr["hv012"]).astype(float)
            hr["wealth_z"] = hr["hv271"] / 1e5
            imp_w = hr["hv201"].isin(WATER_IMPROVED)
            t_ok = hr["hv204"].notna() & ((hr["hv204"] == 996) | (hr["hv204"] <= 30))
            t_valid = (hr["hv204"] == 996) | (hr["hv204"] <= 30) | (hr["hv204"] < 997)
            hr["water_basic"] = np.where(imp_w, np.where(t_valid, t_ok.astype(float), np.nan), 0.0)
            imp_t = hr["hv205"].isin(TOILET_IMPROVED)
            hr["san_basic"] = np.where(~imp_t, 0.0, np.where(hr["hv225"] == 0, 1.0, np.where(hr["hv225"] == 1, 0.0, np.nan)))
            hr["clean_cook"] = np.where(hr["hv226"] == 95, np.nan, hr["hv226"].isin(CLEAN_FUEL).astype(float))
            hr["fin_all3"] = (hr["hv213"].between(30, 39) & hr["hv214"].between(30, 39) & hr["hv215"].between(30, 39)).astype(float)
            hr = hr.merge(ge[["DHSCLUST", "atomic_domain"]], left_on="hv001", right_on="DHSCLUST", how="inner")

            hr_rows = []
            for dom, g in hr.groupby("atomic_domain"):
                n_hh = len(g)
                w = g["w"].to_numpy(dtype=float)
                if n_hh < 25:
                    hr_rows.append({
                        "atomic_domain": dom,
                        "ndhs_n_hh": n_hh,
                        "low_n_flag": 1,
                        "ndhs_wealth_mean": np.nan,
                        "ndhs_wealth_sd": np.nan,
                        "ndhs_water_basic_pct": np.nan,
                        "ndhs_san_basic_pct": np.nan,
                        "ndhs_clean_cook_pct": np.nan,
                        "ndhs_fin_all3_pct": np.nan,
                        "note": "suppressed HR n<25; DHS GPS displaced 2-10km",
                    })
                else:
                    w_mu, w_sd = _wmean_sd(g["wealth_z"].to_numpy(dtype=float), w)
                    wb_mu, _ = _wmean_sd(g["water_basic"].to_numpy(dtype=float), w)
                    sb_mu, _ = _wmean_sd(g["san_basic"].to_numpy(dtype=float), w)
                    cc_mu, _ = _wmean_sd(g["clean_cook"].to_numpy(dtype=float), w)
                    fa_mu, _ = _wmean_sd(g["fin_all3"].to_numpy(dtype=float), w)
                    hr_rows.append({
                        "atomic_domain": dom,
                        "ndhs_n_hh": n_hh,
                        "low_n_flag": int(n_hh < 50),
                        "ndhs_wealth_mean": round(w_mu, 4) if np.isfinite(w_mu) else np.nan,
                        "ndhs_wealth_sd": round(w_sd, 4) if np.isfinite(w_sd) else np.nan,
                        "ndhs_water_basic_pct": round(wb_mu * 100.0, 2) if np.isfinite(wb_mu) else np.nan,
                        "ndhs_san_basic_pct": round(sb_mu * 100.0, 2) if np.isfinite(sb_mu) else np.nan,
                        "ndhs_clean_cook_pct": round(cc_mu * 100.0, 2) if np.isfinite(cc_mu) else np.nan,
                        "ndhs_fin_all3_pct": round(fa_mu * 100.0, 2) if np.isfinite(fa_mu) else np.nan,
                        "note": "DHS GPS displaced 2-10km; GIS covariates zero-error; HR metrics for validation only",
                    })
            out = gc_dom.merge(pd.DataFrame(hr_rows), on="atomic_domain", how="left")
        else:
            out = gc_dom.copy()
            out["ndhs_n_hh"] = 0
            out["low_n_flag"] = 1
            for col in ("ndhs_wealth_mean", "ndhs_wealth_sd", "ndhs_water_basic_pct", "ndhs_san_basic_pct", "ndhs_clean_cook_pct", "ndhs_fin_all3_pct"):
                out[col] = np.nan
            out["note"] = "DHS GPS displaced 2-10km; GIS covariates zero-error; HR file missing"

        out["ndhs_n_hh"] = out["ndhs_n_hh"].fillna(0).astype(int)
        out["low_n_flag"] = out["low_n_flag"].fillna(1).astype(int)
        out["note"] = out["note"].fillna("DHS GPS displaced 2-10km; GIS covariates zero-error; HR metrics for validation only")
        out = out[SPATIAL_OUT_COLS].sort_values("atomic_domain").reset_index(drop=True)
        atomic_to_csv(out, out_dir / "e1_ndhs_2022_spatial_112dom.csv", index=False)

        return {
            "dataset_id": "ndhs_2022_spatial",
            "status": "OK_LOCAL",
            "rows": len(out),
            "url": "https://www.dhsprogram.com/data/dataset/Philippines_Standard-DHS_2022.cfm",
            "local_file": "e1_ndhs_2022_spatial_112dom.csv",
            "note": f"NDHS 2022 GPS+GIS ({len(ge):,} clusters -> {len(out)} atomic domains, {n_pip}/{len(ge)} exact PIP; 2-10km DHS displacement caveat; aggregates only)",
        }
    except Exception as exc:  # noqa: BLE001
        print(f"  [01] WARN: NDHS spatial parse failed: {exc}")
        return None
