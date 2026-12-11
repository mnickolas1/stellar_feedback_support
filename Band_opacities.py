import numpy as np
from pathlib import Path

T_SOURCE = 4.0e4          # K
EV_ERG = 1.602177e-12     # erg per eV
kB = 1.381e-16

trapz = np.trapezoid if hasattr(np, "trapezoid") else np.trapz  # renamed in numpy 2.0

# =================================================================================
# Dust opacities, D03 MW R_V=3.1 model
# =================================================================================

M_GAS_PER_H = 2.311e-24   # g
EV_UM = 1.23984           # lambda[um] = EV_UM / E[eV]

# D03 table: Draine (2003) MW R_V=3.1 carbonaceous-silicate model
# Read straight from Draine's published table, which runs long-to-short
# wavelength and carries six numeric columns,
#   lambda[um]  albedo  <cos>  C_ext/H[cm^2/H]  K_abs[cm^2/g]  <cos^2>
# plus an optional trailing comment.  
# Only the first four are used here; K_abs is C_ext/H*(1-albedo)/M_dust_per_H, i.e. cabs_t below in per-gram units.
D03_FILE = Path(__file__).with_name("Draine_dust.txt")

def load_d03(path=D03_FILE):
    """[lambda_um, albedo, <cos>, C_ext/H] from the published table"""
    rows, dropped = [], []
    with open(path) as fh:
        for line in fh:
            f = line.split()
            if len(f) < 6:
                continue
            try:
                row = [float(x) for x in f[:6]]   # all six columns must be numbers
            except ValueError:
                continue                          # prose, header, column rules
            if rows and row[0] >= rows[-1][0]:
                dropped.append(row[0])
                continue
            rows.append(row[:4])
    print("/* load_d03: kept %d rows, dropped %d at lambda = %s um */"
          % (len(rows), len(dropped), ", ".join("%.6g" % l for l in dropped)))
    return np.array(rows)[::-1]

D03_ALL = load_d03()
lam_t, alb_t, g_t, cext_t = D03_ALL.T

# Three distinct opacities
#  ctr_t  -> transport
#  catt_t -> beam attenuation
#  cabs_t -> medium absorption

ctr_t = cext_t * (1.0 - alb_t * g_t)
catt_t = cext_t * (1.0 - alb_t * np.maximum(g_t, 0.0))
cabs_t = cext_t * (1.0 - alb_t)

# =================================================================================
# Ionizing species cross sections, Verner et al. (1996) and Yan et al. (1998, 2001)
# =================================================================================

SPECIES = ["HI", "H2", "HeI", "HeII"] # ascending ionization threshold energy
E_TH = {"HI": 13.60, "H2": 15.40, "HeI": 24.59, "HeII": 54.42}

MB, BARN = 1.0e-18, 1.0e-24  # cm^2

# --- Verner, Ferland, Korista & Yakovlev (1996) ApJ 465, 487 -----------------
#   x = E/E0 - y0,   y = sqrt(x^2 + y1^2)
#   F(y) = ((x-1)^2 + yw^2) * y^(0.5P - 5.5) * (1 + sqrt(y/ya))^(-P)
#   sigma(E) = sigma0 * F(y),  sigma0 in Mb = 1e-18 cm^2,  zero below E_th.

VERNER = {
    #        E_th   E_max  E0        sigma0[Mb] ya       P      yw     y0        y1
    "HI":   (13.60, 5.0e4, 4.298e-1, 5.475e4,   3.288e1, 2.963, 0.000, 0.0000,   0.000),
    "HeI":  (24.59, 5.0e4, 1.361e1,  9.492e2,   1.469,   3.188, 2.039, 4.434e-1, 2.136),
    "HeII": (54.42, 5.0e4, 1.720,    1.369e4,   3.288e1, 2.963, 0.000, 0.0000,   0.000),
}

def sigma_verner(sp, E_eV):
    """Photoionization cross section [cm^2]; 0 below threshold."""
    Eth, Emax, E0, s0, ya, P, yw, y0, y1 = VERNER[sp]
    E = np.atleast_1d(np.asarray(E_eV, dtype=float))
    out = np.zeros_like(E)
    m = (E >= Eth) & (E <= Emax)
    if np.any(m):
        x = E[m] / E0 - y0
        y = np.sqrt(x * x + y1 * y1)
        F = ((x - 1.0) ** 2 + yw * yw) * y ** (0.5 * P - 5.5) \
            * (1.0 + np.sqrt(y / ya)) ** (-P)
        out[m] = s0 * F * MB
    return out if np.ndim(E_eV) else out[0]

# H2 photoionization: H2 + gamma -> H2+ + e-, threshold 15.4 eV 
#
# Yan, Sadeghpour & Dalgarno (1998) ApJ 496, 1044
# Yan, Sadeghpour & Dalgarno (2001) ApJ 559, 1194
#
# x = E[eV] / 15.4, the fit's reference energy
# E(keV) = E[eV]/1000, result in barns = 1e-24 cm^2
#
# 15.4-18 eV  1e7 (1 - 197.448 x^-0.5 + 438.823 x^-1 - 260.481 x^-1.5 + 17.915 x^-2)
#
# 18-30 eV    (-145.528 + 351.394 x^0.5 - 274.294 x + 74.320 x^1.5) / E(keV)^3.5
#
# 30-85 eV    (65.304 - 91.762 x^0.5 + 51.778 x - 9.364 x^1.5) / E(keV)^3.5
#
# >85 eV      45.57 (1 - 2.003 x^-0.5 - 4.806 x^-1 + 50.577 x^-1.5
#                      - 171.044 x^-2 + 231.608 x^-2.5 - 81.885 x^-3) / E(keV)^3.5
#
# Above 18.08 eV part of the ionization goes to H + H+ + e 
#(dissociative ionization) rather than to H2+ + e;
# These formulae are the TOTAL ionization cross section, 
# so using them for grackle's k29 (H2 + gamma -> H2+ + e)
# attributes every ionization to the H2+ channel and overestimates H2+ production

H2_X0 = 15.4                        # the fit's reference energy
H2_EDGES = (15.4, 18.0, 30.0, 85.0) # erratum branch boundaries [eV]

def _h2_lo(x):
    """Erratum branch 1, 15.4-18 eV [barns]. Catastrophically cancelling."""
    return 1.0e7 * (1.0 - 197.448 * x**-0.5 + 438.823 * x**-1.0
                    - 260.481 * x**-1.5 + 17.915 * x**-2.0)

def _h2_18_30(x):
    """Erratum branch 2 numerator, 18-30 eV; divide by E(keV)^3.5."""
    return -145.528 + 351.394 * x**0.5 - 274.294 * x + 74.320 * x**1.5

def _h2_30_85(x):
    """Erratum branch 3 numerator, 30-85 eV; divide by E(keV)^3.5."""
    return 65.304 - 91.762 * x**0.5 + 51.778 * x - 9.364 * x**1.5

def _h2_hi(x):
    """Erratum branch 4 numerator, >85 eV; divide by E(keV)^3.5."""
    return 45.57 * (1.0 - 2.003 * x**-0.5 - 4.806 * x**-1.0
                    + 50.577 * x**-1.5 - 171.044 * x**-2.0
                    + 231.608 * x**-2.5 - 81.885 * x**-3.0)

def sigma_h2_ion(E_eV):
    """H2 Photoionization cross section [cm^2]; 0 below threshold."""
    E = np.atleast_1d(np.asarray(E_eV, dtype=float))
    out = np.zeros_like(E)
    e0, e1, e2, e3 = H2_EDGES
    x = E / H2_X0
    ekev = np.where(E > 0.0, E, 1.0) / 1000.0
    m = (E >= e0) & (E < e1)
    out[m] = _h2_lo(x[m])
    m = (E >= e1) & (E < e2)
    out[m] = _h2_18_30(x[m]) / ekev[m]**3.5
    m = (E >= e2) & (E < e3)
    out[m] = _h2_30_85(x[m]) / ekev[m]**3.5
    m = E >= e3
    out[m] = _h2_hi(x[m]) / ekev[m]**3.5
    out = np.maximum(out, 0.0) * BARN
    return out if np.ndim(E_eV) else out[0]

# =================================================================================
# Absorbers: one registry, dust and gas alike.
# =================================================================================
def _dust(op):
    return lambda E: np.interp(EV_UM / E, lam_t, op)

def _sigma_species(sp):
    if sp == "H2":
        return sigma_h2_ion
    return lambda E: sigma_verner(sp, E)

ABSORBERS = {
    "dust_tr":  _dust(ctr_t),
    "dust_att": _dust(catt_t),
    "dust_abs": _dust(cabs_t),

    **{sp: _sigma_species(sp) for sp in SPECIES},
}
 
BANDS = [
    ("INFRARED",       0.1,    1.0),
    ("OPTICAL",        1.0,    6.0),
    ("ULTRAVIOLET",    6.0,   11.2),
    ("LYMAN_WERNER",  11.2,   13.6),
    ("IONIZING_HI",   13.6,   15.4),
    ("IONIZING_H2",   15.4,   24.6),
    ("IONIZING_HeI",  24.6,   54.4),
    ("IONIZING_HeII", 54.4, 1000.0),
]
BAND_NAMES = [b[0] for b in BANDS]
 
EPS_PE = {"ULTRAVIOLET": 0.05, "LYMAN_WERNER": 0.05}

# =============================================================================
# Weights, grid, averages
# =============================================================================
def planck_E(E, T):
    """B_E, energy per unit photon energy, unnormalized."""
    return E**3 / np.expm1(np.minimum(E * EV_ERG / (kB * T), 600.0))
 
def dplanck_dT(E, T):
    """dB_E/dT at fixed T, unnormalized: E^4 e^x/(e^x-1)^2 = E^4/(4 sinh^2(x/2)). -> Dropped T factors!
    The sinh form cannot overflow."""
    x = E * EV_ERG / (kB * T)
    return E**4 / (4.0 * np.sinh(np.minimum(0.5 * x, 350.0))**2)
 
def source_sed(E):
    """Source spectrum, energy per unit photon energy.  Replace with a per-age
    SED here and nothing else changes."""
    return planck_E(E, T_SOURCE)

def average(y, w, E):
    return trapz(w * y, E) / trapz(w, E)
 
KINKS = np.unique(np.concatenate([list(E_TH.values()), list(H2_EDGES)]))

def energy_grid(e0, e1, n=6000):
    """Log grid on (e0, e1). Ends sit 1e-12 inside the band and jumps inside the band are
    inserted and straddled at +-1e-12."""
    g = np.logspace(np.log10(e0), np.log10(e1), n)
    g[0], g[-1] = e0 * (1 + 1e-12), e1 * (1 - 1e-12)
    k = KINKS[(KINKS > e0) & (KINKS < e1)]
    return np.unique(np.concatenate([g, k * (1 - 1e-12), k, k * (1 + 1e-12)]))
 
def band_moments(e0, e1, sed=source_sed):
    """<kappa>_E / <sigma>_E and <kappa>_N / <sigma>_N of every absorber over [e0, e1]."""
    E = energy_grid(e0, e1)
    wE = sed(E)
    wN = wE / E
    m = {}
    for name, absorber in ABSORBERS.items():
        a = absorber(E)
        m[name] = {"E": average(a, wE, E), "N": average(a, wN, E)}
    return m
 
E_TABLE = (EV_UM / lam_t.max(), EV_UM / lam_t.min()) # D03 coverage [eV]

def kappa_rosseland(T_d):
    """Rosseland mean of the transport opacity [cm^2/g gas] at dust temperature
    T_d: the flux mean in the diffusion limit, i.e. the opacity for tau_IR in the
    (1 + tau_IR) trapping boost.  Weighted by T_d, not by the source."""
    E = energy_grid(*E_TABLE)
    return 1.0 / average(1.0 / ABSORBERS["dust_tr"](E), dplanck_dT(E, T_d), E) / M_GAS_PER_H


# =============================================================================
# Everything star_radiation.c needs, per band
# =============================================================================
def build_tables(M):
    t = {k: {} for k in ("Kappa_E", "Kappa_N", "Sigma_E", "Sigma_N",
                         "AbsorbedFraction", "MomentumFraction",
                         "ReradiatedFraction")}
    for b in BAND_NAMES:
        m = M[b]
        att, ab, tr = m["dust_att"], m["dust_abs"], m["dust_tr"]
        t["Kappa_E"][b] = att["E"] / M_GAS_PER_H
        t["Kappa_N"][b] = att["N"] / M_GAS_PER_H
        t["AbsorbedFraction"][b] = ab["E"] / att["E"]
        t["MomentumFraction"][b] = tr["E"] / att["E"]
        t["ReradiatedFraction"][b] = ab["E"] / att["E"] * (1.0 - EPS_PE.get(b, 0.0))
        t["Sigma_E"][b] = [m[s]["E"] for s in SPECIES]
        t["Sigma_N"][b] = [m[s]["N"] for s in SPECIES]

    return t


# =============================================================================
# C emitter
# =============================================================================
def emit(name, rows, fmt):
    dim = "[WAVEBANDS][N_ION_SPECIES]" if isinstance(rows[BAND_NAMES[0]], list) else "[WAVEBANDS]"
    print("double %s%s =\n{" % (name, dim))
    for b in BAND_NAMES:
        v = rows[b]
        val = "{ %s }" % ", ".join(fmt % x for x in v) if isinstance(v, list) else fmt % v
        print("  [%s] = %s," % (b, val))
    print("};")


def main():
    t = build_tables({b: band_moments(e0, e1) for b, e0, e1 in BANDS})
    print("/* band_kappas.py: D03 MW R_V=3.1 dust, Verner+96 / Yan+98 gas, %.0f kK Planck\n"
          "   weights.  Kappa [cm^2/g gas], Sigma [cm^2]*/" % (T_SOURCE / 1e3))
    
    for name, fmt in [("Kappa_E", "%.1f"), ("Kappa_N", "%.1f"),
                      ("AbsorbedFraction", "%.2f"), ("MomentumFraction", "%.4f"), ("ReradiatedFraction", "%.2f"),
                      ("Sigma_E", "%.4e"), ("Sigma_N", "%.4e")]:
        emit(name, t[name], fmt)

    print("/* IR trapping, tau_IR in the (1 + tau_IR) boost:" + 
           " Rosseland-mean dust opacity kappa_R [cm^2/g gas] at dust temperature T_d:\n  %s */"
          % ",  ".join("%g K: %.3f" % (T, kappa_rosseland(T)) for T in (20, 50, 100, 300)))
 
if __name__ == "__main__":
    main()
