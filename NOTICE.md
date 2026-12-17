# Provenance and notices

Duet 2.4.0rc8 extends the WCTE Duet II.2 solver and its II.3 optical review with analytic trajectory and light-sharing tests. The previous public reference is [CRACK at cf9dca1](https://github.com/jakobrim121/CRACK/tree/cf9dca18ed73bf3828dc013a4707fb1cebb08606). The packaged engine includes subsequent research changes.

The numerical implementation retains the upstream [libm origin notes](licenses/LIBM_ORIGIN.txt), [libm copying terms](licenses/COPYING.LIBM) and [Geant4 license](licenses/GEANT4_LICENSE.txt). Additional notices are retained in the relevant source files. This release does not introduce a new blanket license for the research code or calibration resources.

The package contains survey coordinates, response tables, numerical coefficients and a summary of validation results. The source checkout retains the two previously published tutorial events and the live-channel survey in [examples/data](examples/data). The installed wheel contains the reconstruction and its resources. The example detector projection follows the original WCTE display layout.

The measured hardware coordinates were extracted from the WCTE Geometry survey `wcte_bldg157.geo` (SHA-256 `b1399d1643da4d9482214110318af5807fac276ea395a370d8dca47907871b64`). The numerical tables cover the complete measured detector. The dome return field uses Duet’s finite-distance angular and timing response, integrated over the surveyed domes. The relative mPMT response table comes from [LicketyFit_official at 848ba7df](https://github.com/jakobrim121/LicketyFit_official/tree/848ba7df169c8b4bd4845f33717bbff250e26718/licketyfit/data/detectors). These resources accompany the package for WCTE analysis. Check the original terms for any redistribution.
