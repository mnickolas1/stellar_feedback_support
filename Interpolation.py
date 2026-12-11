import os
import numpy as np
from scipy.spatial import Delaunay, cKDTree

# log10 of the coolest TLUSTY model in the OSTAR2002/BSTAR2006 grids
LOGT_HOT_MIN = np.log10(15000.0)

# Width, in dex of log10(Teff), over which the TLUSTY fluxes hand over to ATLAS9 below LOGT_HOT_MIN. 
# 0.18 dex reaches down to ~9900 K, by which point the ionizing output of a star is becoming negligible.
BLEND_WIDTH = 0.18

NBANDS = 8

# Entries of the flux vector that carry energy rather than photon counts,
# i.e. IR, OP, UV, LW, HI, H2, HeI, HeII.
ENERGY_COLUMNS = list(range(0, 2 * NBANDS, 2))   # [0, 2, 4, 6, 8, 10, 12, 14]

# Metallicity key
metallicity_map = {
    "A": 10.0**0.5,    # ATLAS9 [M/H] = +0.5
    "B": 10.0**0.2,    # ATLAS9 [M/H] = +0.2
    "C": 2.0,
    "D": 10.0**-0.5,   # ATLAS9 [M/H] = -0.5
    "E": 10.0**-1.5,   # ATLAS9 [M/H] = -1.5
    "F": 10.0**-2.5,   # ATLAS9 [M/H] = -2.5
    "G": 1.0,          # ATLAS9 [M/H] =  0.0
    "L": 0.5,
    "S": 0.2,
    "T": 0.1,          # ATLAS9 [M/H] = -1.0
    "V": 1.0/30.0,
    "W": 1.0/50.0,
    "X": 1.0/100.0,    # ATLAS9 [M/H] = -2.0
    "Y": 1.0/1000.0,
    "Z": 1e-10
}

def parse_flux_filename(fname):
    """
    Parse a radiation .flux filename and extract physical parameters.

    Parameters
    ----------
    fname : str
        Radiation filename, <grid><Z_key><Teff>g<100*logg>v<vturb>.flux,
        where <grid> is O (OSTAR2002), B (BSTAR2006) or K (ATLAS9).

    Returns
    -------
    logZ : float
        log10 of metallicity fraction.
    logT : float
        log10 of effective temperature.
    logg : float
        Surface gravity log10(g) encoded in filename.
    """
    base = os.path.basename(fname).replace(".flux", "")

    Z_key = base[1]
    Z = metallicity_map[Z_key] * 0.0169
    logZ = np.log10(Z)

    i_g = base.index("g")
    Teff = float(base[2:i_g])
    logT = np.log10(Teff)

    i_v = base.index("v")
    logg = float(base[i_g+1:i_v]) / 100.0

    return logZ, logT, logg

def build_radiation_grid(folder, prefixes=None):
    """
    Construct a radiation interpolation grid from .flux files.

    Parameters
    ----------
    folder : str
        Root directory containing radiation files.
    prefixes : str or None, optional
        Grid letters to keep, "OB" for the TLUSTY grids and "K" for ATLAS9.
        All files are used when None.

    Returns
    -------
    points : ndarray of shape (N, 3)
        Grid coordinates in (logZ, logT, logg).
    fluxes : ndarray of shape (N, M)
        Radiation flux vectors corresponding to each grid point.
    """
    points = []
    fluxes = []

    for root, _, files in os.walk(folder):
        for f in files:
            if not f.endswith(".flux"):
                continue

            if prefixes is not None and not f.startswith(tuple(prefixes)):
                continue

            path = os.path.join(root, f)

            logZ, logT, logg = parse_flux_filename(f)

            with open(path) as file:
                lines = file.readlines()
            vals = np.array(lines[-1].split(), dtype=float)

            if vals.size != 2 * NBANDS:
                raise RuntimeError(f"{path}: {vals.size} columns, expected {2 * NBANDS} "
                                   f"- rerun Build_Tables.py")

            points.append([logZ, logT, logg])
            fluxes.append(vals)

    if not points:
        raise RuntimeError(f"{folder}: no .flux files matched prefixes {prefixes!r}")

    points = np.array(points)
    fluxes = np.array(fluxes)

    unique_points = {}
    for p, f in zip(points, fluxes):
        key = tuple(p)
        if key not in unique_points:
            unique_points[key] = []
        unique_points[key].append(f)

    new_points = []
    new_fluxes = []

    for key, flist in unique_points.items():
        new_points.append(key)
        new_fluxes.append(np.mean(flist, axis=0))

    points = np.array(new_points)
    fluxes = np.array(new_fluxes)

    print(f"Radiation grid size (unique, {prefixes or 'all'}):", len(points))

    return points, fluxes

class RadiationInterpolator:
    """
    Interpolate radiation fluxes on a 3D parameter grid.

    Uses barycentric interpolation inside the Delaunay triangulation
    and nearest-neighbor fallback outside the convex hull.
    """
    def __init__(self, points, fluxes):
        """
        Initialize the radiation interpolator.

        Parameters
        ----------
        points : ndarray of shape (N, 3)
            Grid coordinates in parameter space.
        fluxes : ndarray of shape (N, M)
            Radiation flux vectors.
        """
        self.tri = Delaunay(points)
        self.tree = cKDTree(points)
        self.fluxes = fluxes

    def interpolate_many(self, P):
        """
        Interpolate radiation fluxes at multiple parameter points.

        Parameters
        ----------
        P : ndarray of shape (N, 3)
            Query points in (logZ, logT, logg).

        Returns
        -------
        results : ndarray of shape (N, M)
            Interpolated radiation flux vectors.
        """
        simplex = self.tri.find_simplex(P)
        results = np.zeros((len(P), self.fluxes.shape[1]))

        inside = simplex >= 0
        if np.any(inside):
            T = self.tri.transform[simplex[inside]]
            delta = P[inside] - T[:, 3]

            bary = np.einsum('ijk,ik->ij', T[:, :3, :], delta)
            bary = np.hstack((bary, 1 - bary.sum(axis=1)[:, None]))

            vertices = self.tri.simplices[simplex[inside]]
            results[inside] = np.einsum(
                'ij,ijk->ik',
                bary,
                self.fluxes[vertices]
            )

        outside = simplex < 0
        if np.any(outside):
            _, idx = self.tree.query(P[outside])
            results[outside] = self.fluxes[idx]

        return results

class BlendedRadiationInterpolator:
    """
    TLUSTY-first radiation interpolation with a smooth handover to ATLAS9.

    The TLUSTY grids take priority wherever they are defined. 
    Below their coolest model the fluxes fade into the ATLAS9 grid 
    over BLEND_WIDTH dex in log10(Teff), so that a star crossing the 
    seam as it evolves sees a continuous and differentiable ionizing output 
    rather than a step from a finite value to zero. 
    The two grids stay in separate triangulations, so no
    ATLAS9 point ever enters a TLUSTY simplex or the other way round.
    """
    def __init__(self, hot_points, hot_fluxes, cool_points, cool_fluxes,
                 logT_min=LOGT_HOT_MIN, width=BLEND_WIDTH):
        """
        Initialize the blended interpolator.

        Parameters
        ----------
        hot_points, hot_fluxes : ndarray
            Grid coordinates and flux vectors of the TLUSTY models.
        cool_points, cool_fluxes : ndarray
            Grid coordinates and flux vectors of the ATLAS9 models.
        logT_min : float, optional
            log10(Teff) of the coolest TLUSTY model.
        width : float, optional
            Width of the handover in dex of log10(Teff).
        """
        self.hot = RadiationInterpolator(hot_points, hot_fluxes)
        self.cool = RadiationInterpolator(cool_points, cool_fluxes)
        self.logT_min = logT_min
        self.width = width

    def blend_weight(self, logT):
        """
        Weight carried by the TLUSTY grids.

        Parameters
        ----------
        logT : ndarray
            log10 of the effective temperature.

        Returns
        -------
        ndarray
            1 at and above logT_min, 0 at width dex below it, with a vanishing
            derivative at both ends.
        """
        u = np.clip((logT - (self.logT_min - self.width)) / self.width, 0.0, 1.0)
        return u * u * (3.0 - 2.0 * u)

    def interpolate_many(self, P):
        """
        Interpolate radiation fluxes at multiple parameter points.

        Parameters
        ----------
        P : ndarray of shape (N, 3)
            Query points in (logZ, logT, logg).

        Returns
        -------
        results : ndarray of shape (N, M)
            Interpolated radiation flux vectors.
        """
        w = self.blend_weight(P[:, 1])
        results = np.zeros((len(P), self.hot.fluxes.shape[1]))

        hot_needed = w > 0.0
        if np.any(hot_needed):
            Q = P[hot_needed].copy()
            Q[:, 1] = np.maximum(Q[:, 1], self.logT_min) 
            results[hot_needed] = self.hot.interpolate_many(Q)

        cool_needed = w < 1.0
        if np.any(cool_needed):
            cool = self.cool.interpolate_many(P[cool_needed])
            hot = results[cool_needed]

            # The TLUSTY spectrum is frozen at the seam, so renormalise it to
            # the local bolometric output before mixing. The blend then changes
            # the shape of the spectrum only, not the total energy budget.
            hot_total = hot[:, ENERGY_COLUMNS].sum(axis=1)
            cool_total = cool[:, ENERGY_COLUMNS].sum(axis=1)
            scale = np.divide(cool_total, hot_total, out=np.ones_like(cool_total), where=hot_total > 0.0)

            weight = w[cool_needed][:, None]
            results[cool_needed] = weight * hot * scale[:, None] + (1.0 - weight) * cool

        return results

G = 6.6743e-8  
Msun = 1.98847e33  

def compute_logg(M, R):
    """
    Compute surface gravity log10(g) in cgs units.

    Parameters
    ----------
    M : array_like
        Stellar mass in solar masses.
    R : array_like
        Stellar radius in cm.

    Returns
    -------
    logg : ndarray
        log10 of surface gravity in cgs units.
    """
    g = G * (M * Msun) / (R ** 2)
    return np.log10(g)

def process_parsec_file(filename, interpolator, overwrite=False):
    """
    Append interpolated radiation flux columns to a PARSEC .TAB file.

    Parameters
    ----------
    filename : str
        Path to the PARSEC file.
    interpolator : RadiationInterpolator
        Radiation interpolator instance.
    overwrite : bool, optional
        If True, overwrite original file.
         
    Returns
    -------
    None
    """
    import re

    base = os.path.basename(filename)

    match = re.search(r"Z([0-9eE\.\-]+)", base)
    if match is None:
        raise ValueError(f"Could not parse metallicity from filename {base}")

    Z = float(match.group(1))
    Z = max(Z, 1e-11)  
    logZ = np.log10(Z)

    with open(filename, "r") as f:
        lines = f.readlines()
    header = lines[:1]
    data = np.loadtxt(filename, comments="#")

    M = data[:, 0]
    R = data[:, 2]
    logT = data[:, 3]

    logg = compute_logg(M, R)

    P = np.column_stack((np.full(len(M), logZ), logT, logg))

    rad_flux = interpolator.interpolate_many(P)

    combined = np.hstack((data, rad_flux))

    header.append("# Added IR, IR_photons, OP, OP_photons, UV, UV_photons, "
                  "LW, LW_photons, HI, HI_photons, H2, H2_photons, "
                  "HeI, HeI_photons, HeII, HeII_photons \n")

    if overwrite:
        outpath = filename
    else:
        os.makedirs("Final", exist_ok=True)
        outpath = os.path.join(
            "Final",
            os.path.basename(filename).replace(".TAB", "_rad.TAB")
        )

    with open(outpath, "w") as f:
        for line in header:
            f.write(line)
        np.savetxt(f, combined, fmt="%.12e")

    print("Updated:", outpath)

def run_all_parsec(parsec_folder, interpolator, overwrite=True):
    """
    Recursively process all PARSEC .TAB files in a directory.

    Parameters
    ----------
    parsec_folder : str
        Root directory containing PARSEC files.
    interpolator : RadiationInterpolator
        Radiation interpolator instance.
    overwrite : bool, optional
        If True, overwrite original files.
    
    Returns
    -------
    None
    """
    for root, _, files in os.walk(parsec_folder):
        for f in files:
            if not f.endswith(".TAB"):
                continue

            path = os.path.join(root, f)
            print("Processing:", f)
            process_parsec_file(path, interpolator, overwrite=overwrite)

if __name__ == "__main__":
    radiation_folder = "Winds_Radiation"
    parsec_folder = "Winds_Radiation"

    hot_points, hot_fluxes = build_radiation_grid(radiation_folder, prefixes="OB")
    cool_points, cool_fluxes = build_radiation_grid(radiation_folder, prefixes="K")

    interpolator = BlendedRadiationInterpolator(hot_points, hot_fluxes,
                                                cool_points, cool_fluxes)

    run_all_parsec(parsec_folder, interpolator, overwrite=False)

    print("All files updated.")
    