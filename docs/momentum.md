# Momentum at water entry

Pass `fit_momentum=True` to `fit_hits` and read `result.momentum`. If you already have a result, call `estimate_momentum(result)` or `estimate_momentum("event.fit.npz")`. These calls use the fitted incoming ring before the stopping-pion interior review. Adding light on the basis of a predicted range and then using it to measure that range can bias the result. The original fractions remain available as `result.momentum_incoming` and survive a save and reload. A full ring reconstruction is unnecessary for a saved event. The species must be known. Muon momentum is outside the scope of this estimator.

```python
from wcte_duet import estimate_momentum

p = estimate_momentum("event.fit.npz")
if p is not None:
    print(p.momentum_mev_c, p.kinetic_mev, p.quality)
```

## What fixes the scale

Let q be the measured pulse charge and f the incoming fraction. The default estimator uses q times f. It normalizes the charge scale on that ring. The probability at each receiver is proportional to the predicted intensity there divided by the sum over all live receivers, including quiet PMTs. A free diffuse component accounts for some unrelated light. Pulse times also constrain which track segments could have produced that light. Repeated pulses on one PMT contribute their total assigned charge and the earliest contributing time.

The particle slows in water. For speed β in units of the speed of light and refractive index n, the opening angle obeys cos(θ) = 1/(nβ). The narrowing cone and the distribution of light along the path constrain the length L of visible track and the remaining range R above Cherenkov threshold. Inverting the stopping-power integral at L + R gives kinetic energy T. For rest mass m, the momentum in natural units is √(T(T + 2m)). Energy at a collision requires separate propagation through the material before that collision.

A relative response table from [LicketyFit](../NOTICE.md) accounts for the variation with slot and incidence angle on measured data. Use `slot_efficiency=False` for pulses already corrected with those curves. This changes the momentum likelihood only. The list of live receivers comes from the acquisition configuration. Supply the original active PMTs when replaying a pre-rc7 data fit. Use one detector and live mask per process. See the [measured data example](usage.md#measured-data).

Short tracks can have weak angular leverage. The cone angle also becomes insensitive to momentum as the particle approaches the speed of light. Treat results for exiting particles, short tracks and events with secondary rings as separate populations when measuring resolution. A converged fit can still select the wrong incoming light.

## Reading the output

| Field | Meaning |
| --- | --- |
| `momentum_mev_c`, `kinetic_mev` | Momentum in MeV/c and kinetic energy in MeV at water entry |
| `length_cm` | Fitted visible length, which may end because of a collision, a dim track, or loss of optical support |
| `residual_range_cm` | Estimated remaining path above the optical threshold if the particle kept slowing in water |
| `diffuse_fraction` | Fraction of the predicted pattern attributed to the uniform component |
| `effective_pmts` | Squared sum of the assigned light weights divided by the sum of their squares |
| `single_ring` | One mixed ring, one hadronic ring, and the hadronic ring identified as the beam |
| `converged` | The final numerical minimization reported success |
| `quality` | Convergence, at least 30 effective PMTs, at least 5 cm of fitted path and a diffuse fraction below 15% |
| `slot_efficiency`, `all_prompt`, `occupancy` | Which response and input options were used |

The momentum calculation returns `None` when there is no identified incoming track, too few contributing PMTs, or a total range outside the inversion table. Retain missing results in the denominator when measuring reconstruction efficiency. A single-ring event can contain an interaction without a second visible track.

## What changed for pions

For single-ring pions the fitter uses the segmented trajectory from the second momentum study. The original two-direction approximation tied the shortest permitted track to 45% of the initial length. The replacement lets a candidate contract to 0.75 cm and lets even the shortest starting guesses grow to at least 40 cm. Long candidates keep the existing upper search window. The remaining range can vary from 0.3 to 1,500 cm before the total-range check. These are numerical search bounds.

The new calculation uses Duet's existing SectionPath. Four to ten intervals describe the direction of one particle. The directions have a shared initial beam spread and correlated changes from multiple scattering in water. The first pass fits the relative pattern of light. The second rebuilds the scattering covariance, angular blur and integration points at the fitted length and remaining range. It carries over the fitted directions and adds hit timing. It makes no additional ring or hadronic-interaction decisions. It never overwrites the original vertex, ring assignments, or event flags.

The estimator uses no input beam momentum or absolute light calibration. At fixed ring assignment it normalizes the charges before using them. Duet's preceding pulse selection and partition can still depend on calibrated charge. The calibration and range assumptions matter, especially when the cone is near its maximum angle.

## Optional checks

```python
from wcte_duet import estimate_momentum
from wcte_duet.momentum import consistent

assigned = estimate_momentum("event.npz")
if assigned is not None and assigned.single_ring:
    prompt = estimate_momentum("event.npz", all_prompt=True)
    occupancy = estimate_momentum("event.npz", occupancy=True)
    agree = consistent(assigned, prompt)
```

The default uses fractional light assignments. The all-prompt option treats every prompt tube as belonging to the input pattern. Occupancy uses fired and empty tubes plus times, with a free brightness. Both options require a single reconstructed ring.

The optional agreement check requires default fit quality, convergence of the prompt fit, a prompt diffuse fraction below 50% and an absolute log momentum ratio at most 0.05. The `tolerance` keyword sets that last number. Such cuts change the interaction-distance distribution and need their own acceptance study for a cross section.
