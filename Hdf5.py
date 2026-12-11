import os
import glob
import numpy as np

import h5py
import re
import warnings

SOLARMASS = 1.989e33
KM = 1.e5

# Smallest value carried into a logarithm, so that zeros and the tiny
# negatives left by the flux integration do not produce -inf or NaN.
FLOOR = 1.e-90

ALLOWED_MASSES = sorted([
    2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,
    14, 16, 18, 20, 22, 24, 26, 28, 30,
    35, 40, 50, 60, 70, 80, 85, 90, 95,
    100, 110, 120
])

ALLOWED_METALLICITIES = np.sort(np.array([
    1e-6, 1e-11, 0.0001, 0.001, 0.002, 0.004, 0.006, 0.008,
    0.01, 0.014, 0.017, 0.02, 0.03
]))

NBANDS   = 8
RAD_COL0 = 9

BAND_NAMES = ["Infrared", "Optical", "Ultraviolet", "Lyman Werner",
              "Ionizing HI", "Ionizing H2", "Ionizing HeI", "Ionizing HeII"]

def extract_mass_from_filename(fname):
    """
    Extract the stellar mass from a filename.

    Parameters
    ----------
    fname : str
        Filename containing the mass in the format "_M<value>".

    Returns
    -------
    float
        Stellar mass extracted from the filename.

    """
    m = re.search(r"_M([0-9]+(?:\.[0-9]+)?)", fname)
    if m is None:
        raise ValueError(f"No mass found in filename {fname}")
    return float(m.group(1))

def extract_metallicity_from_filename(fname):
    """
    Extract the metallicity Z from a filename.

    Parameters
    ----------
    fname : str
        Filename containing the metallicity in the format "Z<value>".
        May use Fortran 'D' or 'E' exponent notation.

    Returns
    -------
    float
        Metallicity value extracted from the filename.

    """
    z = re.search(r"Z([0-9]+(?:\.[0-9]+)?(?:[eEdD][+-]?[0-9]+)?)", fname)
    if z is None:
        raise ValueError(f"No metallicity found in filename {fname}")
    return float(z.group(1).replace("D", "e").replace("E", "e"))

def metallicity_allowed(Z):
    """
    Check if a metallicity value is allowed.

    Parameters
    ----------
    Z : float
        Metallicity value to check.

    Returns
    -------
    bool
        True if Z is in ALLOWED_METALLICITIES within tolerance, False otherwise.
    """
    return np.any(np.isclose(Z, ALLOWED_METALLICITIES, atol=1e-12))

def safe_log10(x):
    """
    Take log10 after flooring non-positive values.

    Parameters
    ----------
    x : array_like
        Values to take the logarithm of.

    Returns
    -------
    ndarray
        log10 of x, with zeros and negatives replaced by FLOOR.
    """
    return np.log10(np.maximum(x, FLOOR))

def validate_stellar_table(filename, data, columns, strict=True, check_monotonic_age=True):
    """
    Generic stellar table validator.

    Parameters
    ----------
    filename : string
        Name of file
    
    data : ndarray (N, M)
        Numerical table.

    columns : dict
        Mapping of physical names to column indices.
        Example:
            {
                "Age": 1,
                "Radius": 2,
                "Temperature": 3,
                "MassLossRate": 4,
                "WindVelocity": 6
            }

        Only provided keys will be validated.

    check_monotonic_age : bool
        Enforce non-decreasing age if Age exists.

    strict : bool
        Apply astrophysical bounds only to relevant columns.

    Returns
    -------
    True if validation passes.
    """

    if data.ndim != 2:
        raise ValueError("Data must be 2D array.")

    errors = []

    def check_finite(name, arr):
        mask = ~np.isfinite(arr)
        if mask.any():
            bad = arr[mask]
            errors.append(
                f"{name} in {filename}: {bad.size} NaN/Inf values "
                f"({bad})"
            )

    def check_non_negative(name, arr):
        mask = (arr < 0) & (abs(arr) > 1.0e-28)
        if mask.any():
            bad = arr[mask]
            errors.append(
                f"{name} in {filename}: {bad.size} negative values "
                f"({bad})"
            )

    def check_bounds(name, arr, lower=None, upper=None):
        if lower is not None:
            mask = arr < lower
            if mask.any():
                bad = arr[mask]
                errors.append(
                    f"{name} in {filename}: {bad.size} below {lower} "
                    f"({bad})"
                )
        if upper is not None:
            mask = arr > upper
            if mask.any():
                bad = arr[mask]
                errors.append(
                    f"{name} in {filename}: {bad.size} above {upper} "
                    f"({bad})"
                )
    
    for name, col in columns.items():

        if col >= data.shape[1]:
            errors.append(f"{name} in {filename}: column index {col} out of bounds.")
            continue

        arr = data[:, col]

        check_finite(name, arr)
        check_non_negative(name, arr)

    if strict:
        if "Age" in columns:
            age = data[:, columns["Age"]]
            check_bounds("Age", age, 0, 1e10)
            
        if "Radius" in columns:
            R = data[:, columns["Radius"]]
            check_bounds("Radius", R, 1e10, 1e16)
            
        if "Temperature" in columns:
            T = data[:, columns["Temperature"]]
            check_bounds("Temperature", T, 2, 6)
            
        if "MassLossRate" in columns:
            Mdot = data[:, columns["MassLossRate"]]
            check_bounds("MassLossRate", Mdot, 0, 1)

        for name in ("X", "Y", "Z"):
            if name in columns:
                check_bounds(name, data[:, columns[name]], 0, 1)

        if "WindVelocity" in columns:
            V = data[:, columns["WindVelocity"]]
            check_bounds("WindVelocity", V, 10, 2000)
         
        if "SN_MassLoss" in columns:
            SN_Mdot = data[:, columns["SN_MassLoss"]]
            check_bounds("SN_MassLoss", SN_Mdot, 0, 500)

        for name in ("SN_X", "SN_Y", "SN_Z"):
            if name in columns:
                check_bounds(name, data[:, columns[name]], 0, 1)

        if all(k in columns for k in ("X", "Y", "Z")):
            total = (data[:, columns["X"]] + data[:, columns["Y"]] + data[:, columns["Z"]])
            bad = ~np.isclose(total, 1.0, atol=1e-5)
            if bad.any():
                errors.append(
                    f"X+Y+Z in {filename}: {bad.sum()} rows do not "
                    f"sum to 1 ({total[bad]})"
                )

        if all(k in columns for k in ("SN_X", "SN_Y", "SN_Z")):
            total = (data[:, columns["SN_X"]] + data[:, columns["SN_Y"]] + data[:, columns["SN_Z"]])
            bad = (total != 0.0) & ~np.isclose(total, 1.0, atol=1e-5)
            if bad.any():
                errors.append(
                    f"SN_X+SN_Y+SN_Z in {filename}: {bad.sum()} rows do not "
                    f"sum to 1 ({total[bad]})"
                )
            
    if check_monotonic_age and "Age" in columns:
        age = data[:, columns["Age"]]
        diff = np.diff(age)
        bad_idx = np.where(diff <= 0)[0] 
        if bad_idx.size > 0:
            examples = bad_idx
            for i in examples:
                errors.append(
                    f"Age in {filename}: is not strictly increasing "
                    f"i={i}: age[i]={age[i]:.12g}, age[i+1]={age[i+1]:.12g}"
                )

    if errors:
        warnings.warn(
        "Table validation failed:\n  - " +
        "\n  - ".join(errors),
        UserWarning
        )

    return True

input_dir = "Final"
ejecta_dir = "Feedback"
output_file = "star_feedback_tables.hdf5"

with h5py.File(output_file, "w") as h5:

    h5.attrs["Z_COUNT"] = len(ALLOWED_METALLICITIES)
    h5.attrs["M_COUNT"] = len(ALLOWED_MASSES)
    h5.create_dataset("LOGZ_VALUES", data=safe_log10(np.array(ALLOWED_METALLICITIES)))
    h5.create_dataset("LOGM_VALUES", data=safe_log10(np.array(ALLOWED_MASSES, dtype=float)))

    files = sorted(glob.glob(os.path.join(input_dir, "*.TAB")))
    print(f"Found {len(files)} Main Sequence files")

    for f in files:
        fname = os.path.basename(f)
        try:
            mass = extract_mass_from_filename(fname)
            Z = extract_metallicity_from_filename(fname)
        except ValueError:
            continue

        if mass not in ALLOWED_MASSES or not metallicity_allowed(Z):
            continue

        Zgrp = h5.require_group(f"Z={Z:g}")
        g = Zgrp.require_group(f"M={int(mass):03d}")

        data = np.loadtxt(f, skiprows=1)

        expected = RAD_COL0 + 2 * NBANDS
        if data.shape[1] != expected:
            raise RuntimeError(f"{f}: {data.shape[1]} columns, expected {expected} "
                               f"- regenerate with the 8-band pipeline")

        columns = {"Age": 1, "Radius": 2, "Temperature": 3, "MassLossRate": 4,
                   "X": 5, "Y": 6, "Z": 7, "WindVelocity": 8}

        for b, name in enumerate(BAND_NAMES):
            columns[name]              = RAD_COL0 + 2 * b
            columns[name + " Photons"] = RAD_COL0 + 2 * b + 1

        validate_stellar_table(f, data, columns)
      
        age = data[:, 1]

        g.create_dataset("Age", data=age) 
        g.create_dataset("FractionalAge", data=age / age[-1])
        g.create_dataset("logRadius", data=safe_log10(data[:, 2]))
        g.create_dataset("logTemperature", data=data[:, 3])
        g.create_dataset("logMassLossRate", data=safe_log10(data[:, 4]))
        g.create_dataset("X", data=data[:, 5])
        g.create_dataset("Y", data=data[:, 6])
        g.create_dataset("Z", data=data[:, 7])
        g.create_dataset("logWindVelocity", data=safe_log10(data[:, 8]))

        energy  = data[:, RAD_COL0     : expected : 2]
        photons = data[:, RAD_COL0 + 1 : expected : 2]
        
        g.create_dataset("logEnergy",  data=safe_log10(energy))   # shape [N, WAVEBANDS]
        g.create_dataset("logPhotons", data=safe_log10(photons))  # shape [N, WAVEBANDS]
              
        g.attrs["logM"] = safe_log10(mass)
        g.attrs["logZ"] = safe_log10(Z)
        
    ejecta_files = sorted(glob.glob(os.path.join(ejecta_dir, "*.dat")))
    print(f"Found {len(ejecta_files)} SN ejecta files")

    for f in ejecta_files:
        fname = os.path.basename(f)
        try:
            Z = extract_metallicity_from_filename(fname)
        except ValueError:
            continue

        if not metallicity_allowed(Z):
            continue

        Zgrp = h5.require_group(f"Z={Z:g}")
        data = np.loadtxt(f)
        
        masses = data[:, 0]
        massloss = data[:, 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            fractions = np.where(massloss[:, None] > 0.0, data[:, 2:5] / massloss[:, None], 0.0)
        sn_table = np.column_stack([masses, massloss, fractions])

        columns = {"SN_MassLoss": 1, "SN_X": 2, "SN_Y": 3, "SN_Z": 4}

        validate_stellar_table(f, sn_table, columns)

        sn_dict = {int(row[0]): tuple(row[1:]) for row in sn_table}

        for m in ALLOWED_MASSES:
            g = Zgrp.require_group(f"M={int(m):03d}")

            if m >= 8 and m in sn_dict:
                ml, Xsn, Ysn, Zsn = sn_dict[m]
            else:
                ml = Xsn = Ysn = Zsn = 0.0

            g.create_dataset("SN_MassLoss", data=ml)
            g.create_dataset("SN_X", data=Xsn)
            g.create_dataset("SN_Y", data=Ysn)
            g.create_dataset("SN_Z", data=Zsn)

print(f"HDF5 written to {output_file}")
