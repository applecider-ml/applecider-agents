"""3D GW Skymap Distance Consistency Checker (Singer et al. 2016 ansatz).

Evaluates whether a candidate's host distance (from spectroscopic/photometric redshift or
direct Mpc measurement) is consistent with the conditional 3D distance posterior P(D_L | ra, dec)
of an LVK multiorder (UNIQ) or flat (RING/NESTED) FITS skymap.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

# Precomputed flat LambdaCDM luminosity distance grid (H0=70 km/s/Mpc, Omega_m=0.3)
_ZG = np.linspace(0.0, 3.0, 3001)
_E = 1.0 / np.sqrt(0.3 * (1.0 + _ZG) ** 3 + 0.7)
_trapz = getattr(np, "trapezoid", None) or np.trapz  # numpy 1.x and 2.x
_DC = np.concatenate([[0.0], np.cumsum(0.5 * (_E[1:] + _E[:-1]) * np.diff(_ZG))]) * 299792.458 / 70.0


def redshift_to_lumdist_mpc(z: float) -> float | None:
    """Convert redshift z (0 < z < 3) to luminosity distance in Mpc (H0=70, Omega_m=0.3)."""
    if z is None or not math.isfinite(z) or z <= 0.0 or z >= 3.0:
        return None
    return float(np.interp(z, _ZG, _DC) * (1.0 + z))


def conditional_distance_cdf(d_mpc: float, distmu: float, distsigma: float) -> dict[str, float | None]:
    """Compute exact moments and CDF of the Singer+2016 conditional distance density p(r) ~ r^2 * N(r; mu, sigma^2), r > 0."""
    if not (math.isfinite(distmu) and math.isfinite(distsigma) and distsigma > 0 and distmu > -1e6):
        return {"mean_mpc": None, "std_mpc": None, "cdf": None, "two_sided_p": None, "z_score": None}
    r_max = max(distmu + 8.0 * distsigma, d_mpc * 1.2 + 50.0, 200.0)
    r = np.linspace(0.0, r_max, 4000)
    log_p = -0.5 * ((r - distmu) / distsigma) ** 2
    log_p -= log_p.max()
    pdf = (r ** 2) * np.exp(log_p)
    area = float(_trapz(pdf, r))
    if area <= 0 or not math.isfinite(area):
        return {"mean_mpc": None, "std_mpc": None, "cdf": None, "two_sided_p": None, "z_score": None}
    pdf /= area
    mean = float(_trapz(r * pdf, r))
    var = float(_trapz(((r - mean) ** 2) * pdf, r))
    std = math.sqrt(max(var, 1e-6))
    cdf = float(_trapz(pdf[r <= d_mpc], r[r <= d_mpc])) if d_mpc > 0 else 0.0
    cdf = max(0.0, min(1.0, cdf))
    two_sided_p = min(1.0, 2.0 * min(cdf, 1.0 - cdf))
    z_score = (d_mpc - mean) / std
    return {
        "mean_mpc": round(mean, 2),
        "std_mpc": round(std, 2),
        "cdf": round(cdf, 5),
        "two_sided_p": round(two_sided_p, 5),
        "z_score": round(z_score, 3),
    }


def _lookup_skymap_pixel(skymap_path: str, ra_deg: float, dec_deg: float) -> dict[str, Any]:
    """Read 2D credible level and 3D (DISTMU, DISTSIGMA, DISTNORM) at (ra, dec) from a FITS skymap."""
    try:
        from astropy.io import fits
        import astropy.units as u
        from astropy_healpix import HEALPix, uniq_to_level_ipix
    except ImportError as e:  # pragma: no cover
        return {"error": f"skymap lookup needs the 'multimessenger' extra (astropy, astropy-healpix): {e}"}

    with fits.open(skymap_path) as hdul:
        data = hdul[1].data
        hdr = hdul[1].header
        names = set(data.names)

        if "UNIQ" in names:
            lev, ipix = uniq_to_level_ipix(data["UNIQ"])
            nside = 2 ** lev
            area = 4.0 * np.pi / (12.0 * nside.astype(float) ** 2)
            dens = np.asarray(data["PROBDENSITY"], float)
            order = np.argsort(-dens)
            cum = np.empty(len(order), float)
            cum[order] = np.cumsum((dens * area)[order])

            max_lev = int(lev.max())
            fine_pix = int(HEALPix(2 ** max_lev, order="nested").lonlat_to_healpix(ra_deg * u.deg, dec_deg * u.deg))
            idx_map = {(int(l), int(i)): k for k, (l, i) in enumerate(zip(lev, ipix))}
            match_idx = None
            for l in range(max_lev, -1, -1):
                k = idx_map.get((l, fine_pix >> (2 * (max_lev - l))))
                if k is not None:
                    match_idx = k
                    break
            if match_idx is None:
                return {"error": "coordinate not matched in multiorder skymap"}
            cred_2d = float(cum[match_idx])
            distmu = float(data["DISTMU"][match_idx]) if "DISTMU" in names else float("nan")
            distsigma = float(data["DISTSIGMA"][match_idx]) if "DISTSIGMA" in names else float("nan")
        else:
            prob = np.asarray(data["PROB"], float).ravel()
            nside = int(round(math.sqrt(len(prob) / 12.0)))
            ordering = "nested" if str(hdr.get("ORDERING", "RING")).upper().startswith("NEST") else "ring"
            pix = int(HEALPix(nside, order=ordering).lonlat_to_healpix(ra_deg * u.deg, dec_deg * u.deg))
            order = np.argsort(-prob)
            cum = np.empty(len(order), float)
            cum[order] = np.cumsum(prob[order])
            cred_2d = float(cum[pix])
            distmu = float(data["DISTMU"][pix]) if "DISTMU" in names else float("nan")
            distsigma = float(data["DISTSIGMA"][pix]) if "DISTSIGMA" in names else float("nan")

        return {
            "credible_level_2d": round(cred_2d, 5),
            "distmu_mpc": distmu if math.isfinite(distmu) else None,
            "distsigma_mpc": distsigma if math.isfinite(distsigma) else None,
            "skymap_distmean_mpc": hdr.get("DISTMEAN"),
            "skymap_diststd_mpc": hdr.get("DISTSTD"),
        }


def evaluate_3d_skymap_consistency(
    skymap_path: str,
    ra_deg: float,
    dec_deg: float,
    *,
    host_z: float | None = None,
    host_dist_mpc: float | None = None,
    host_dist_err_mpc: float | None = None,
    max_2d_credible: float = 0.95,
    min_two_sided_p: float = 0.01,
    max_abs_z: float = 3.0,
) -> dict[str, Any]:
    """Check 2D sky localization and 3D conditional distance consistency for a candidate host.

    Returns hard veto flags (`outside_2d_region`, `distance_inconsistent_3d`) when the host lies
    outside the 2D credible region or outside the 3D conditional GW distance posterior (p < 0.01 or |z| > 3).
    """
    pix = _lookup_skymap_pixel(skymap_path, ra_deg, dec_deg)
    if "error" in pix:
        return {"available": False, "error": pix["error"]}

    d_host = host_dist_mpc if host_dist_mpc is not None else (redshift_to_lumdist_mpc(host_z) if host_z is not None else None)
    inside_2d = pix["credible_level_2d"] <= max_2d_credible

    dist_stats = None
    distance_consistent = None
    vetoes: list[str] = []
    if not inside_2d:
        vetoes.append(f"outside_{int(max_2d_credible * 100)}pct_2d_skymap")

    if d_host is not None and pix["distmu_mpc"] is not None and pix["distsigma_mpc"] is not None:
        # Fold host distance uncertainty in quadrature with conditional skymap sigma if provided
        eff_sigma = math.sqrt(pix["distsigma_mpc"] ** 2 + (host_dist_err_mpc or 0.0) ** 2)
        dist_stats = conditional_distance_cdf(d_host, pix["distmu_mpc"], eff_sigma)
        if dist_stats["two_sided_p"] is not None:
            distance_consistent = (dist_stats["two_sided_p"] >= min_two_sided_p) and (abs(dist_stats["z_score"]) <= max_abs_z)
            if not distance_consistent:
                vetoes.append("distance_inconsistent_3d_skymap")

    return {
        "available": True,
        "ra_deg": ra_deg,
        "dec_deg": dec_deg,
        "credible_level_2d": pix["credible_level_2d"],
        "inside_2d_region": inside_2d,
        "host_z": host_z,
        "host_dist_mpc": round(d_host, 2) if d_host is not None else None,
        "gw_conditional_distance": dist_stats,
        "distance_consistent_3d": distance_consistent,
        "vetoes": vetoes,
    }
