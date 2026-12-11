import os
import glob
import numpy as np

import re
from astropy.io import fits

# Radiation definitions
H_PLANCK = 6.626e-27
EV = 1.602e-12

trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

BANDS = [
    ("IR",     None,      1.0),
    ("OP",      1.0,      6.0),
    ("UV",      6.0,     11.2),
    ("LW",     11.2,     13.6),
    ("HI",     13.6,     15.4),   
    ("H2",     15.4,     24.6),  
    ("HeI",    24.6,     54.4),
    ("HeII",   54.4,     None),
]

RAD_HEADER = ("Integrated flux (" + ", ".join(f"{n}, {n}_photons" for n, _, _ in BANDS) + ") (erg or photons /s/cm^2)")
              
# Metallicity key
COMPOSITION_Z = {
    "A": 10**0.5,    # ATLAS9 [M/H] = +0.5
    "B": 10**0.2,    # ATLAS9 [M/H] = +0.2
    "C": 2,
    "D": 10**-0.5,   # ATLAS9 [M/H] = -0.5
    "E": 10**-1.5,   # ATLAS9 [M/H] = -1.5
    "F": 10**-2.5,   # ATLAS9 [M/H] = -2.5
    "G": 1,          # ATLAS9 [M/H] =  0.0
    "L": 0.5,
    "S": 0.2,
    "T": 0.1,        # ATLAS9 [M/H] = -1.0
    "V": 1/30,
    "W": 1/50,
    "X": 1/100,      # ATLAS9 [M/H] = -2.0
    "Y": 1/1000,
    "Z": 1e-10
}

# ATLAS9 [M/H] tag in the CDBS filename mapped onto the COMPOSITION_Z keys
ATLAS9_MH_KEY = {
    "p05": "A",
    "p02": "B",
    "p00": "G",
    "m05": "D",
    "m10": "T",
    "m15": "E",
    "m20": "X",
    "m25": "F",
}

# ATLAS9 models above this temperature are dropped
ATLAS9_TEFF_MAX = 15000

output_root = "Winds_Radiation"
os.makedirs(output_root, exist_ok=True)

def smooth_step(x, x0, width):
    """
    Smooth step function that transitions from 0 to 1 around x0.

    Parameters
    ----------
    x : float or array-like
        Input value(s) at which to evaluate the function.
    x0 : float
        Transition center.
    width : float
        Steepness of the transition.

    Returns
    -------
    float or array-like
        Value between 0 and 1 transitioning around x0.
    """
    return 1.0 / (1.0 + np.exp(-(x - x0) / width))

def integrate_flux(data):
    """
    Integrates spectral flux into standard radiation bands.

    Parameters
    ----------
    data : ndarray
        2D array with frequency in first column and flux density in second.

    Returns
    -------
    list
        Integrated fluxes and photon counts, one pair per band:
        [IR, IR_photons, OP, OP_photons, UV, UV_photons, LW, LW_photons,
         HI, HI_photons, H2, H2_photons, HeI, HeI_photons, HeII, HeII_photons]
    """
    frequency = data[:, 0]
    flux_nu = data[:, 1]
    
    idx = np.argsort(frequency)
    frequency = frequency[idx]
    flux_nu = flux_nu[idx]
    
    _, unique_idx = np.unique(frequency, return_index=True)
    unique_idx = np.sort(unique_idx)
    frequency = frequency[unique_idx]
    flux_nu = flux_nu[unique_idx]
    if np.any(np.diff(frequency) <= 0):
        raise RuntimeError("Frequency grid is not strictly increasing after deduplication.")

    out = []
    for _, e_lo, e_hi in BANDS:
        mask = np.ones(frequency.size, dtype=bool)
        if e_lo is not None:
            mask &= frequency >= e_lo * EV / H_PLANCK
        if e_hi is not None:
            mask &= frequency <= e_hi * EV / H_PLANCK
        nu, f = frequency[mask], flux_nu[mask]
        out.append(4 * np.pi * trapz(f, nu))
        out.append(4 * np.pi * trapz(f / H_PLANCK / nu, nu))
    return out

# ---- Winds ----
input_root = "Winds/all_tracks"
pattern = os.path.join(input_root, "**", "*.TAB")
files = glob.glob(pattern, recursive=True)
print("Winds: Found", len(files), "files")

for f in files:
    base = os.path.basename(f)
    fname = base.replace("Z1D-06", "Z1e-6").replace("Z1D-11", "Z1e-11")

    try:
        data = np.loadtxt(f, skiprows=3)
    except Exception as e:
        print(f"  Skipping {fname}: load error ({e})")
        continue
    
    m = data[:, 0]
    age = data[:, 1]
    rad = data[:, 5]
    logT = data[:, 4]
    mdot = data[:, 28]
    Xsup = data[:, 29]
    Ysup = data[:, 30]
    Lnuc = data[:, 56]
    XHcen = data[:, 15]

    Zsurf = 1.0 - Xsup - Ysup

    _, unique_indices = np.unique(age, return_index=True)
    order = np.sort(unique_indices)

    m = m[order]
    age = age[order]
    rad = rad[order]
    logT = logT[order]
    mdot = mdot[order]
    Xsup = Xsup[order]
    Ysup = Ysup[order]
    Zsurf = Zsurf[order]
    Lnuc = Lnuc[order]
    XHcen = XHcen[order]
    
    if np.unique(age).size != age.size:
        raise RuntimeError("Age still contains duplicates after filtering!")

    XHcen_max = np.max(XHcen)
    lnuc_active = np.where(Lnuc >= 1.0)[0]
    ms_start_idx = None
    for i in lnuc_active:
        if XHcen[i] < 0.99 * XHcen_max:
            ms_start_idx = i
            break
    if ms_start_idx is None:
        print(f"  Skipping {fname}: no main sequence detected")
        continue
    
    m = m[ms_start_idx:] 
    age = age[ms_start_idx:]  
    rad = rad[ms_start_idx:]
    logT = logT[ms_start_idx:]
    mdot = mdot[ms_start_idx:]
    Xsup = Xsup[ms_start_idx:]
    Ysup = Ysup[ms_start_idx:]
    Zsurf = Zsurf[ms_start_idx:]
    Lnuc = Lnuc[ms_start_idx:]
    XHcen = XHcen[ms_start_idx:]

    post_ms_candidates = np.where(XHcen < 1e-10)[0]
    ms_end_idx = post_ms_candidates[0] if len(post_ms_candidates) > 0 else len(age)

    vwind = np.zeros_like(age)

    M_init = data[0, 0] 

    if 2.0 <= M_init <= 10.0:
        transition = smooth_step(-np.log10(XHcen + 1e-20), 10, 0.5)
        vwind = 100.0 * (1 - transition) + 10.0 * transition

    elif M_init > 10.0:
        hot_weight = smooth_step(logT, 4.0, 0.05)
        vwind = 20.0 * (1 - hot_weight) + 1000.0 * hot_weight
        wr_weight = smooth_step(0.3 - Xsup, 0.0, 0.02)
        vwind = vwind * (1 + wr_weight)

    final = np.column_stack([m, age, rad, logT, mdot, Xsup, Ysup, Zsurf, vwind])
    out = os.path.join(output_root, fname)
    np.savetxt(out, final, header=" M (Msun) Age (yr) Radius (cm) Log[Temperature (K)] Mdot (Msun/yr) X Y Z vwind (km/s)", fmt="%.18e")

# ---- Radiation: OSTAR2002 ----
input_root = "Radiation/OSTAR2002"
pattern = os.path.join(input_root, "**", "*.flux")
pattern_13 = os.path.join(input_root, "**", "*.13")
files = glob.glob(pattern, recursive=True) + glob.glob(pattern_13, recursive=True)
print("Radiation (OSTAR2002): Found", len(files), "files")

for f in files:
    base = os.path.basename(f)
    fname = "O" + base.replace(".13", ".flux")

    try:
        with open(f) as fhandle:
            notation_line = lambda line: re.sub(r'(\d+(\.\d+)?)([-+]\d+)', r'\1e\3', line.replace('D', 'e').replace('d', 'e'))
            lines = [notation_line(line.strip()) for line in fhandle if line.strip()]
            data = np.loadtxt(lines)
            flux = integrate_flux(data)
    except Exception as e:
        print(f"  Skipping {fname}: load error ({e})")
        continue
            
    final = np.column_stack(flux)
    out = os.path.join(output_root, fname)
    np.savetxt(out, final, header=RAD_HEADER, fmt="%.18e")

# ---- Radiation: BSTAR2006 ----
input_root = "Radiation/BSTAR2006"
pattern = os.path.join(input_root, "**", "*.flux")
files = glob.glob(pattern, recursive=True)
print("Radiation (BSTAR2006): Found", len(files), "files")

for f in files:
    base = os.path.basename(f)
    fname = base
    try:
        with open(f) as fopen:
            notation_line = lambda line: re.sub(r'(\d+(\.\d+)?)([-+]\d+)', r'\1e\3', line.replace('D', 'e').replace('d', 'e'))
            lines = [notation_line(line.strip()) for line in fopen if line.strip()]
            data = np.loadtxt(lines)
            flux = integrate_flux(data)
    except Exception as e:
        print(f"  Skipping {fname}: load error ({e})")
        continue

    final = np.column_stack(flux)
    out = os.path.join(output_root, fname)
    np.savetxt(out, final, header=RAD_HEADER, fmt="%.18e")

# ---- Radiation: ATLAS9 ----
input_root = "Radiation/ATLAS9"
pattern = os.path.join(input_root, "**", "*.fits")
files = glob.glob(pattern, recursive=True)
print("Radiation (ATLAS9): Found", len(files), "files")

for f in files:
    base = os.path.basename(f)
    
    match = re.match(r"ck([pm]\d{2})_(\d{4,5})\.fits$", base)
    if match is None or match.group(1) not in ATLAS9_MH_KEY:
        print(f"  Skipping {base}: unrecognised ATLAS9 filename")
        continue

    Z_key, Teff = ATLAS9_MH_KEY[match.group(1)], int(match.group(2))

    if Teff > ATLAS9_TEFF_MAX:
        continue

    try:
        with fits.open(f) as fopen:
            table = fopen[1].data
            names = fopen[1].columns.names
            wavelength = np.array(table[names[0]], dtype=float)  
            models = [(name, np.array(table[name], dtype=float))
                      for name in names[1:] if name[0].lower() == "g"]
    except Exception as e:
        print(f"  Skipping {base}: load error ({e})")
        continue

    for name, flam in models:
        logg = float(name[1:]) / 10.0 
        fname = f"K{Z_key}{Teff}g{round(logg * 100):03d}v2.flux"

        if not np.any(flam > 0.0): 
            continue

        c_light = 2.99792458e18

        frequency = c_light / wavelength
        flux_nu = flam * wavelength ** 2 / c_light
        
        try:
            data = np.column_stack([frequency, flux_nu / (4.0 * np.pi)])
            flux = integrate_flux(data)
        except Exception as e:
            print(f"  Skipping {fname}: load error ({e})")
            continue

        final = np.column_stack(flux)
        out = os.path.join(output_root, fname)
        np.savetxt(out, final, header=RAD_HEADER, fmt="%.18e")

# ---- Supernovae ----
output_root = "Feedback"
os.makedirs(output_root, exist_ok=True)

input_root = "Supernovae/all_ejecta"
pattern = os.path.join(input_root, "**", "*_winds_ejecta.dat")
winds_files = glob.glob(pattern, recursive=True)
print("Supernovae: Found", len(winds_files), "files")

for fw in winds_files:
    ft = fw.replace("_winds_", "_total_")
    base = os.path.basename(fw)
    fname = "Ejecta_" + base.replace("_winds_ejecta", "")

    if not os.path.exists(ft):
        print(f"  Skipping {fname}: total file not found")
        continue

    try:
        winds_data = np.genfromtxt(fw, names=True, skip_header=3, dtype=None, encoding=None)
        total_data = np.genfromtxt(ft, names=True, skip_header=3, dtype=None, encoding=None)
    except Exception as e:
        print(f"  Skipping {fname}: load error ({e})")
        continue

    Minit = total_data['Min']
    skip_cols = ['Min', 'Mfin', 'M_HE', 'M_CO', 'Mrem', 'Mbar', 'SNT']
    element_cols = [name for name in total_data.dtype.names if name not in skip_cols]
    
    SN_elements = np.zeros((len(Minit), len(element_cols)))
    for i, name in enumerate(element_cols):
        SN_elements[:, i] = total_data[name] - winds_data[name]

    SN_total_mass_loss = SN_elements.sum(axis=1)
        
    h_cols = [i for i, name in enumerate(element_cols) if name == 'H']
    he_cols = [i for i, name in enumerate(element_cols) if name in ('HE3', 'HE4')]
    if not h_cols or not he_cols:
        raise RuntimeError(f"Missing H/He columns in {fname}")
        
    SN_H_mass_loss = SN_elements[:, h_cols].sum(axis=1)
    SN_He_mass_loss = SN_elements[:, he_cols].sum(axis=1)

    metal_cols = [i for i, name in enumerate(element_cols) if name not in ('H', 'HE3', 'HE4')]
    
    SN_metals_mass_loss = SN_elements[:, metal_cols].sum(axis=1)
    
    SN_types = total_data['SNT']
    exploding = np.array([s.strip() in ('CCSN', 'PPISN', 'PISN') for s in SN_types])
    failing = np.array([s.strip() in ('FSN', 'DBH') for s in SN_types])

    bad_exploding = exploding & (SN_total_mass_loss <= 0)
    bad_failing = failing & (SN_total_mass_loss > 0)

    if bad_exploding.any():
        bad_rows = np.where(bad_exploding)[0]
        for i in bad_rows:
            print(f"  WARNING [{fname}]: SNT={SN_types[i].strip()!r} but mass loss = {SN_total_mass_loss[i]:.3e} for Minit={Minit[i]} Msun")

    if bad_failing.any():
        bad_rows = np.where(bad_failing)[0]
        for i in bad_rows:
            print(f"  WARNING [{fname}]: SNT={SN_types[i].strip()!r} but mass loss = {SN_total_mass_loss[i]:.3e} for Minit={Minit[i]} Msun")

    unknown = ~exploding & ~failing
    if unknown.any():
        unknown_types = set(SN_types[unknown])
        print(f"  WARNING [{fname}]: unrecognised SNT values: {unknown_types}")

    if 14 not in Minit:
        raise RuntimeError(f"Minit=14 not present")
    idx14 = np.where(Minit == 14)[0][0]

    extra_Minit = np.array([8, 9, 10, 11, 12])
    
    mass_14 = SN_total_mass_loss[idx14]
    H_14 = SN_H_mass_loss[idx14]
    He_14 = SN_He_mass_loss[idx14]
    metals_14 = SN_metals_mass_loss[idx14]
    
    SN_total_extra = mass_14 * extra_Minit / 14.0
    SN_H_extra = H_14 * extra_Minit / 14.0
    SN_He_extra = He_14 * extra_Minit / 14.0
    SN_metals_extra = metals_14 * extra_Minit / 14.0

    Minit_new = np.concatenate([extra_Minit, Minit])
    SN_total_new = np.concatenate([SN_total_extra, SN_total_mass_loss])
    SN_H_new = np.concatenate([SN_H_extra, SN_H_mass_loss])
    SN_He_new = np.concatenate([SN_He_extra, SN_He_mass_loss])
    SN_metals_new = np.concatenate([SN_metals_extra, SN_metals_mass_loss])

    final = np.column_stack([Minit_new, SN_total_new, SN_H_new, SN_He_new, SN_metals_new])
    out = os.path.join(output_root, fname)
    np.savetxt(out, final, header="Minit (Msun) SN total mass (Msun) SN H mass (Msun) SN He mass (Msun) SN metals mass (Msun)", fmt="%.18e")

print("Done.")