stellar_feedback_support
========================

Builds the stellar feedback tables used by
[Arepo_SOLAS](https://github.com/mnickolas1/arepo_solas).

Published stellar evolutionary tracks, model atmospheres and supernova ejecta go in; a single HDF5
file comes out, holding the wind, radiative and SN budget of a star as a function of metallicity,
initial mass and age. 

A separate script generates the band-averaged dust and photoionisation
opacities that are compiled into the radiative transfer module.

Contents
--------

| Script | Does |
|---|---|
| `Build_Tables.py` | Reduces the raw tracks, atmospheres and ejecta to per-model text tables, and assigns a wind velocity along each track |
| `Interpolation.py` | Interpolates the atmosphere grids onto every point of every track, blending TLUSTY into ATLAS9 below 15 000 K |
| `Hdf5.py` | Validates the finished tables and packs them into `star_feedback_tables.hdf5` |
| `Band_opacities.py` | Emits the band-averaged opacity arrays for `arepo_solas/src/stars/star_radiation.c` |

Requirements
------------

Python 3 with `numpy`, `scipy`, `h5py` and `astropy`.

Input data
----------

The grain model `Draine_dust.txt` (Draine 2003) is committed here. The stellar data is not
included; fetch it and arrange it as below.

- Stellar evolutionary tracks and SN ejecta: PARSEC v2.0 (Nguyen et al. 2022; Costa et al. 2025)
- Hot model atmospheres: OSTAR2002 and BSTAR2006 (Lanz & Hubeny 2003, 2007)
- Cool model atmospheres: ATLAS9, CDBS `ck*.fits` distribution (Castelli & Kurucz 2003)

```
Winds/all_tracks/**/*.TAB
Supernovae/all_ejecta/**/*_{winds,total}_ejecta.dat
Radiation/OSTAR2002/**/*.flux, *.13
Radiation/BSTAR2006/**/*.flux
Radiation/ATLAS9/**/ck*.fits
```

Usage
-----

Paths are hardcoded, so run from the directory holding the input tree, in this order:

```bash
python Build_Tables.py && python Interpolation.py && python Hdf5.py
```

This writes `star_feedback_tables.hdf5`; point `StarTablesFile` at it in the Arepo_SOLAS parameter
file. The opacity arrays are generated independently and pasted into the source:

```bash
python Band_opacities.py > band_tables.c
```

Details of the table construction, the HDF5 layout and the opacity averaging are on the
[wiki](https://github.com/mnickolas1/stellar_feedback_support/wiki).

