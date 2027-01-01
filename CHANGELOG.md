# Changelog

## 0.2.0

- Fixed: the time-series exponent missed chaos (logistic map at r = 4 came out negative).
- Fixed: entropy rate was not weighted by state frequency; map exponents counted the transient; flow tangent vectors used Euler steps; Kaplan-Yorke returned 1 for a contracting system.
- Fixed: saddle-node, transcritical and pitchfork were mixed up; Feigenbaum ratio had the wrong sign; superstable search always returned period 1; smooth escape lacked a division by ln 2; NaN points were "in the set".
- Changed (breaking): bifurcation searches and fractal grids return `Option`; new `BifurcationType::OnsetOfChaos`; unknown values are NaN; `Quasiperiodic` is no longer returned.
- Some old tests expected the wrong bifurcation types and a score of 0 for too little data; they were corrected.
