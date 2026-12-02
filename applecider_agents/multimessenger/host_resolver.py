"""Wide-Field Host-Association Resolver (d_DLR + physical offset + Local Group angular guard).

Host distance and the peak absolute magnitude it implies are the strongest inputs for rare-transient
triage. The resolver recovers large-offset hosts (Ca-rich transients at 5-40 kpc) as well as local-volume gap
transients (novae, ILRTs, LRNe, LBVs within 50 Mpc) while avoiding Local Group / MW-satellite
mis-associations.
"""
from __future__ import annotations

import math
import os
from typing import Any

from .gcn import sep_deg
from .skymap_3d import redshift_to_lumdist_mpc

_CAT_50MGC_CACHE: dict[str, list[dict[str, Any]]] = {}


def _absmag(app_mag: float | None, dist_mpc: float | None) -> float | None:
    if app_mag is None or dist_mpc is None or dist_mpc <= 0 or not math.isfinite(dist_mpc):
        return None
    return round(float(app_mag) - 5.0 * math.log10(dist_mpc) - 25.0, 3)


def _offset_kpc(sep_arcsec: float, dist_mpc: float) -> float:
    # 1 arcsec at D Mpc = D * 1e3 * pi / (180 * 3600) kpc = D * 0.0048481368 kpc
    return round(sep_arcsec * dist_mpc * 0.0048481368, 3)


def load_50mgc(fits_path: str | None = None) -> list[dict[str, Any]]:
    """Load 50 Mpc Galaxy Catalog (50MGC_catalog.fits) from explicit path or APPLECIDER_50MGC_PATH."""
    path = fits_path or os.environ.get("APPLECIDER_50MGC_PATH", "")
    if not path or not os.path.exists(path):
        return []
    if path in _CAT_50MGC_CACHE:
        return _CAT_50MGC_CACHE[path]
    from astropy.io import fits
    import numpy as np

    rows: list[dict[str, Any]] = []
    with fits.open(path) as hdul:
        d = hdul[1].data
        for i in range(len(d)):
            ra, dec, dist = float(d["ra"][i]), float(d["dec"][i]), float(d["bestdist"][i])
            if not (math.isfinite(ra) and math.isfinite(dec) and math.isfinite(dist) and dist >= 0.5):
                continue
            d25_arcmin = float(d["d25"][i]) if math.isfinite(float(d["d25"][i])) and float(d["d25"][i]) > 0 else None
            r25_arcsec = (d25_arcmin * 30.0) if d25_arcmin is not None else None
            logm = float(d["logmass"][i]) if "logmass" in d.names and math.isfinite(float(d["logmass"][i])) else None
            btype = str(d["best_type"][i]).strip() if "best_type" in d.names else ""
            gid = int(d["group_id"][i]) if "group_id" in d.names and np.isfinite(d["group_id"][i]) else None
            rows.append({
                "name": str(d["objname"][i]).strip(),
                "ra": ra,
                "dec": dec,
                "dist_mpc": dist,
                "r25_arcsec": r25_arcsec,
                "logmass": logm,
                "morph_type": btype,
                "group_id": gid,
                "source": "50MGC",
            })
    _CAT_50MGC_CACHE[path] = rows
    return rows


def _candidates_from_boom_ned(boom_record: dict[str, Any]) -> list[dict[str, Any]]:
    xm = (boom_record.get("cross_matches") or {}).get("NED") or []
    out: list[dict[str, Any]] = []
    for row in xm:
        dist = row.get("DistMpc")
        if dist is None and row.get("z") is not None:
            dist = redshift_to_lumdist_mpc(float(row["z"]))
        try:
            dist_f = float(dist) if dist is not None else None
        except (TypeError, ValueError):
            dist_f = None
        if dist_f is None or not math.isfinite(dist_f) or dist_f < 0.5:
            continue
        sep_as = row.get("distance_arcsec")
        if sep_as is None:
            continue
        # BOOM's NED cross-match gives the major-axis diameter `Diam` in arcsec and `Mstar` in solar masses
        diam_arcsec = row.get("Diam")
        r25_as = float(diam_arcsec) / 2.0 if isinstance(diam_arcsec, (int, float)) and math.isfinite(diam_arcsec) and diam_arcsec > 0 else None
        mstar = row.get("Mstar")
        logmass = round(math.log10(mstar), 3) if isinstance(mstar, (int, float)) and math.isfinite(mstar) and mstar > 0 else None
        out.append({
            "name": str(row.get("_id") or row.get("ObjectName") or row.get("name") or "NED_galaxy"),
            "sep_arcsec": float(sep_as),
            "dist_mpc": dist_f,
            "r25_arcsec": r25_as,
            "logmass": logmass,
            "morph_type": str(row.get("Type") or ""),
            "group_id": None,
            "source": "BOOM_NED",
        })
    return out


def resolve_wide_host(
    ra_deg: float,
    dec_deg: float,
    *,
    peak_mag: float | None = None,
    boom_record: dict[str, Any] | None = None,
    catalog_50mgc_path: str | None = None,
    max_ang_arcmin: float = 5.0,
    max_proj_kpc: float = 50.0,
    min_dist_mpc: float = 0.5,
    ca_rich_min_ddlr: float = 0.8,
) -> dict[str, Any]:
    """Resolve the best physical host across wide angular offsets using d_DLR and projected kpc offset.

    Enforces:
    - min_dist_mpc >= 0.5 Mpc (excludes Milky Way satellites),
    - angular cap max_ang_arcmin (prevents Local Group galaxies spanning degrees from swallowing background SNe;
      allows up to 1.5 * R25 ONLY for true extended local galaxies like M31/M33 when inside 1.5 * R25),
    - ranks candidates by directional light radius d_DLR = sep / R25 (or projected kpc / 5 kpc when R25 missing).
    """
    galaxies: list[dict[str, Any]] = []
    if boom_record:
        galaxies.extend(_candidates_from_boom_ned(boom_record))

    # Local 50MGC lookup if available
    cos_dec = max(0.05, math.cos(math.radians(dec_deg)))
    for g in load_50mgc(catalog_50mgc_path):
        # Fast box prefilter (generous 2 deg box to capture M31 R25 ~ 95 arcmin)
        if abs(g["dec"] - dec_deg) > 2.5 or abs(g["ra"] - ra_deg) * cos_dec > 2.5:
            continue
        sep_as = sep_deg(ra_deg, dec_deg, g["ra"], g["dec"]) * 3600.0
        galaxies.append({**g, "sep_arcsec": round(sep_as, 2)})

    eligible: list[dict[str, Any]] = []
    for g in galaxies:
        d = g["dist_mpc"]
        if d < min_dist_mpc:
            continue
        sep_as = float(g["sep_arcsec"])
        r25 = g.get("r25_arcsec")
        b_kpc = _offset_kpc(sep_as, d)
        d_dlr = round(sep_as / r25, 3) if (r25 and r25 > 0) else None

        # Acceptance: inside 1.5 * R25 (even for M31/M33), OR within angular cap AND physical offset <= max_proj_kpc
        in_disk = d_dlr is not None and d_dlr <= 1.5
        in_wide = (sep_as <= max_ang_arcmin * 60.0) and (b_kpc <= max_proj_kpc)
        if not (in_disk or in_wide):
            continue

        # Dimensionless ranking score (smaller = stronger association).
        # Resolved galaxies with measured R25 inside 1.5*R25 (or known stellar mass) are prioritized
        # over tiny unresolved dwarf/cluster stubs lacking R25 and logmass (e.g. Virgo dwarfs near M87).
        if d_dlr is not None:
            rank_metric = d_dlr
        else:
            has_mass = g.get("logmass") is not None and float(g["logmass"]) >= 8.5
            rank_metric = (b_kpc / 5.0) + (0.0 if has_mass else 1.5)
        m_peak = _absmag(peak_mag, d)
        eligible.append({
            "name": g["name"],
            "source": g["source"],
            "dist_mpc": round(d, 3),
            "sep_arcsec": round(sep_as, 2),
            "offset_kpc": b_kpc,
            "r25_arcsec": round(r25, 2) if r25 is not None else None,
            "d_dlr": d_dlr,
            "rank_metric": round(rank_metric, 4),
            "m_peak": m_peak,
            "logmass": g.get("logmass"),
            "morph_type": g.get("morph_type", ""),
            "group_id": g.get("group_id"),
            "in_1p5_r25": in_disk,
        })

    eligible.sort(key=lambda x: (x["rank_metric"], x["offset_kpc"]))
    best = eligible[0] if eligible else None

    regimes: list[str] = []
    if best:
        mp = best["m_peak"]
        if best["dist_mpc"] <= 50.0 and mp is not None and mp > -15.5:
            regimes.append("local_volume_gap_candidate")
        # Outskirts means beyond most of the host light: without the d_DLR condition one in six ordinary
        # core-collapse supernovae in spirals satisfies the offset and luminosity window.
        outskirts = best["d_dlr"] is None or best["d_dlr"] >= ca_rich_min_ddlr
        if outskirts and 5.0 <= best["offset_kpc"] <= 40.0 and mp is not None and -17.5 <= mp <= -14.0:
            regimes.append("ca_rich_outskirts_regime")
        if mp is not None and mp < -21.0:
            regimes.append("superluminous_or_agn_regime")
        if best["sep_arcsec"] <= 0.6:
            regimes.append("nuclear_position")

    return {
        "ra_deg": ra_deg,
        "dec_deg": dec_deg,
        "peak_mag": peak_mag,
        "n_eligible_hosts": len(eligible),
        "best_host": best,
        "alternatives": eligible[1:4],
        "physical_regimes": regimes,
    }
