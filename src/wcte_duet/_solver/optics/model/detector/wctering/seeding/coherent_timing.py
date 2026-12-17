"""Low-rank Fermi-Eyges timing residual model for a fitted Cherenkov axis.

This is a detector-only hypothesis diagnostic, not a particle-track fitter.
The prior is integrated angular Brownian motion in each transverse direction.
Its amplitude and a robust electronic width are profiled on training modules.
Withheld-module residuals assess predictive adequacy of that coherent path.
"""

C = 299.792458
N_PHASE = 1.344
N_GROUP = 1.388
