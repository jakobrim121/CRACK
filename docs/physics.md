# From pulses to the first interaction

A photomultiplier tube (PMT) measures charge and a time. A single pulse may contain light from more than one track. The fitter models this sharing explicitly. It uses the apparatus survey, an incident particle species and response tables. It never reads the simulated particle history.

## 1. Find the prompt light

Duet maps tube IDs to the active survey, drops zero-charge and unusable records and finds the dominant prompt flash. The timing search caps the influence of individual bright pulses. It can shift the chosen window to an earlier flash. The full input still provides delayed light for the pion decay test.

`info` records the detector, species, ID convention, pulse counts and selected time window. A supplied window includes its lower endpoint and excludes its upper endpoint. `shifted_prompt` records a change to the automatic selection. A fixed window bypasses the interaction decision. Use automatic selection when measuring interaction efficiency.

For a muon run with a known beam trigger, set `prompt_window_ns` from the trigger timing and check the selected times. The automatic search uses the dominant flash for a muon. A brighter delayed flash can displace the prompt signal. In the separate 96-event muon control panel, this happened eight times in both the old and new Duet builds. A fixed interval includes the lower endpoint and excludes the upper one.

## 2. Predict what each tube sees

Light from a particle with speed $v=\beta c$ leaves the track at an angle

$$\cos\theta_C=\frac{1}{n\beta}.$$

Here $n$ is the phase refractive index of water. A slowing particle changes its cone angle. A deflection changes its cone axis. Light emitted before and after a small scatter may reach many of the same tubes.

Duet starts from candidate paths and samples each path at a series of emission points. A sample contributes more light to a tube near its cone, facing the ray and close to the emission point. The calculation includes angular spread, tube acceptance, the spectrum of detected light and the particle range. The expected arrival time at tube $i$ for an emission after path length $s$ is approximately

$$t_i(s)=t_0+\int_0^s\frac{du}{\beta(u)c}+\frac{n_g\,|\mathbf x_i-\mathbf r(s)|}{c}.$$

The first propagation term is the particle's flight. The second is the photon's travel through water, with group index $n_g$. The fitter compares predicted charge and timing with the pulses, including the likelihood that an illuminated tube would have stayed silent. Numerical optimization adjusts positions, directions, lengths, clocks and yields. Physical constraints keep candidate tracks compatible with the detector and with energy loss.

## 3. Decide whether a second track helps

The reconstruction tests continuous tracks, interrupted tracks, charged daughters, electron showers and pion decays. Different stages use different evidence. For example, a turn may make the path before the scatter better predict one sector while the path after it explains another. Light away from the overlap, arrival times and the expected end of the first track can all matter. A fit based on a single very bright module is suspect. Some checks repeat the comparison without the strongest module.

The optical track search normally uses 3 degrees for incoming hadrons and 7 degrees for muons. `track_merge_angle_deg` overrides this threshold where that search compares turns. A small change in angle alone neither proves nor excludes a collision. Later tests also examine missing light and competing particle hypotheses.

The default `min_pmts=15` requires distinct tube IDs. The search also checks whether the predicted light could plausibly produce the required number of hit tubes. In a returned partition a tube contributes to a column if its assigned fraction is above $10^{-10}$. Several pulses from one tube count once in that column. A tube can contribute to several rings. Some tests impose separate minimum requirements for shape, timing or energy. Changing the PMT cut can change the fit and requires new efficiency measurements.

## 4. Read one partition at a time

Each matrix row belongs to one selected pulse. For charge $q_i$, the assigned charge in column $j$ is $q_i F_{ij}$, with $\sum_j F_{ij}=1$. Zero is the unassigned column. The tag for the incoming track is `beam_column` in each view. Check it before looking up the corresponding column.

| View | Scientific question |
| --- | --- |
| `inclusive` | The same hadronic groups with optional central stopping-pion light for display. |
| `hadronic` | How much light belongs to the incoming path and to other hadronic components? Use `incoming` and `incoming_charge_pe` for the primary. |
| `mixed` | Which particle components, including energetic electrons, positrons and muons, could explain the light? A column is a hypothesis, without a definitive particle ID. |
| `resolved` | Which mixed components have independently distinguishable light patterns? `sources` maps each resolved column to its original mixed columns. |

In the optical review, a credible missing arc has to fit the retained cone and timing. Light restored from background is recorded in `arc.restored` as a fraction of each pulse. Later reviews can redistribute it. `original_mixed`, `before_support`, `optical_refinements` and `optical_action` let an analyst compare stages. `mixed_incoming` refers to the earlier optical result. It can contain light emitted after the first scatter.

`pairs` describes substantially overlapping mixed components. Two joint shower components are combined for display only if their normalized charge patterns overlap by at least 90%, their relative brightness across tubes carries less than one bit of contrast, and neither majority ownership, time separation nor independent hadronic support distinguishes them. Incident candidates are protected. Larger groups require every pair to pass. This event-level check is different from the simulation geometry benchmark in [validation](validation.md).

After estimating the first position, the final hadronic sharing adjustment uses the probability of an integer photoelectron count in an ambiguous pulse. It preserves total assigned charge per column, including background. `before_charge_balance` is available when the adjustment changed a fraction.

## 5. Separate a collision from a decay

`in_flight` is the standard interaction decision for an incoming hadron. Evidence includes a reconstructed change in trajectory, unexpected light outside the entrance cone and a deficit relative to an uninterrupted beam. A tag is possible without a second visible ring. In a sparse event it can even be positive with no ring. Distinguish a verified beam trigger with very little light from a missing or corrupt readout before using this result.

* `in_flight_strict` applies tighter checks against a continuous path and decay-like interpretations. It is a separate selection for comparison.
* `incoming_forward_fraction` measures the share of assigned incident light compatible with a direct cone from the port. Each pulse is capped at 2 PE for this diagnostic. `incoming_forward_consistent` requires a majority in that region. A missing estimate gives `None`.
* `decay_candidate` checks whether a pion could have produced a muon whose stopping point agrees with delayed light. `decay_basis` identifies a close match or agreement between two endpoint predictions. `decay_path_cm` and `decay_muon_fraction` describe the fitted decay path and muon light when available. `decay_split` reports a change to the incident assignment. A decay may follow an actual scatter.
* `in_flight_reviewed` additionally checks for a lone decay. When the alternative is supported, `decay_only_alternative` preserves that partition and `prior_scatter_scores` records the comparison. The standard decision stays available. `decay_without_scatter_candidate` uses the standard flag.
* `negative_pion_excess` is an optional simulation diagnostic for a known negative pion. It compares light against an approximate stopping and capture envelope. It is excluded from the standard tag.

A decision of `None` indicates that a test is unavailable. In particular, muon events and calls with a fixed prompt window return `None` for the in-flight flags. A negative decision still has a measured inefficiency. Apply the selection and any quality requirements consistently to simulation and data.

## 6. Locate the first interaction

`first_vertex` is the selected estimate for a positive standard interaction flag. `first_interaction_cm` gives its detector coordinates. The incoming beam travels approximately along positive z. The position is a single estimate of the first interaction. Per-ring creation vertices are unavailable.

The `vertex_frame` field names the Cartesian frame for all positions in the event, including `vertex_candidate`, every nested `position_cm` and `entry_cm`, and the saved JSON header. Simulation uses WCSim. Measured data use the WCTE survey. With distances in cm, the survey convention is `(x, y + 42.476249695, z)` relative to the internal frame. This translation maps all 1,843 surveyed channels to their measured positions. It preserves directions, distances, depths and times. Changing the tube numbering convention has no effect on the position frame.

1. `vertex_candidate` is the original turn or optical endpoint. It can exist without a positive flag. `vertex_mode="basic"` uses this estimator alone.
2. For an eligible tagged pion, `timed_endpoint` refits the incoming charge and clock along a finite, slowing path. Simulated pions also use the module entrance surface, a partial correction for the spectral response of each tube, and a constraint on total light yield. These simulation-specific corrections are disabled on the real survey. `vertex_mode="timing"` stops here.
3. In automatic mode on eligible simulated pions, the fitter looks for a bend earlier along the luminous path. It compares the bend with a gradually deflected path, penalizes the number of possible turn locations, and tests both sides for enough independent light. It subtracts the strongest module's contribution to the improvement. A supported `BendEstimate` takes precedence.
4. If a long path appears inconsistent with a very short entrance flash, the fitter checks the depth with ordinary and charge-capped profiles. An `EntranceEstimate` measures **only depth**. It fixes x and y to the nominal beam center. Use `axial_position_only` to keep these events out of transverse-resolution measurements.

`timing_only_position` flags pion timing results where the original candidate was missing. The corresponding indicator for the additional proton positions is `proton_endpoint is not None`. Check these separately when estimating resolution. The diagnostic `converged` on timed paths and bends distinguishes a converged solution from a finite estimate at the iteration limit. The fitted path length and the displacement in z can differ. For a cross-section analysis, model the migration in depth and the probability of obtaining a position, including tags on events with no true interaction.

## Proton endpoints

A proton can produce strong evidence for an in-flight collision without an accepted turn. The interaction decision also considers excess light and whether an uninterrupted proton path can explain the observed PMTs. The earlier position selection required an accepted turn or strong evidence that an otherwise visible path stopped early. Keeping those requirements for the original candidate protects the existing vertex sample.

In automatic mode the fitter retains two measurements from that same reconstruction. One uses the light assigned to the incoming beam. The other uses all the tubes, including quiet ones. Before the interaction decision the fitter also summarizes its grid of possible proton ranges and visible lengths. It starts no new trajectory optimization. This calculation uses no true position, incident energy, event ID or electron veto.

For each path on the grid, let `s` be its expected light per tube. Let `b` be the observed light averaged over neighboring tubes and `a` be the same average applied to `s`. The diffuse floor `f` is the larger of 0.002 PE and 2% of the detector mean in gain-corrected PE. For measured light `q`, define

```text
background = max(f, b)
expected   = s + max(f, b - a)
score      = sum over tubes of [min(q, 3) log(expected / background) - expected + background]
```

Subtracting `a` avoids counting the proposed proton twice. The cap limits the weight of very bright secondary light. A tube with zero PE still contributes to the last two terms. The mean and spread of visible length use weights proportional to `exp(score)` across the existing grid. They summarize competing paths. They have no calibrated confidence level.

Only a tagged proton with no accepted position can have a `ProtonEndpoint`. Let `w` be the larger of the spread and one 3 cm grid step. The all-PMT path agrees when its depth lies within `w` of the mean and its score exceeds the diffuse model by more than `ln(19)`. The fitter requires this agreement or a peak grid score above `ln(19)`. If neither holds, the position stays unavailable.

| Method | Position used |
| --- | --- |
| `beam` | If the mean exceeds 30 cm and the assigned beam fit has a positive depth at most two widths beyond that mean, use its fitted coordinates. |
| `all_pmts` | Otherwise use the fitted interrupted path across the whole detector when it agrees with the charge profile. |
| `depth` | Otherwise use the mean length along the nominal beam axis. The entry point supplies x and y. `axial_position_only` is true. |

These limits were chosen during development. The short-path rule reduces the chance of following a bright secondary from the entrance. A shorter assigned trajectory can be plausible even when other particles illuminate the rest of the detector.

Depths are measured in cm from beam entry. `profile_depth_cm`, `profile_spread_cm` and `profile_gain` give the grid mean, spread and peak score. Compare the first with `beam_depth_cm` and `all_pmts_depth_cm` to see when paths disagree. `residual_range_cm` is the model's remaining luminous range at the selected point. `near_threshold` is true at or below 10.8 cm, about the final 30 MeV above threshold in the water table. A false value cannot exclude an unseen collision after the light has faded.

The NPZ header stores these diagnostics in `proton_endpoint` and the selected coordinates in `first_interaction_cm`. The original `vertex_candidate` stays unchanged. A recovered point adds no outgoing direction, measured scattering angle, new ring or independent evidence of an interaction.

## Proton trajectory review

A short incoming proton can contribute very little light. Its continuation or a daughter proton can dominate the original beam assignment. A model that follows the brightest trajectory can then report the second collision. Automatic mode checks for this even if the event already has a vertex. All hypotheses share a single event reconstruction. Only a tagged proton with a finite position, an automatic prompt window and one prompt pulse per channel can be reconsidered.

**Entrance light.** Compare templates for direct light from a short incident segment against a longer incident path and the local diffuse background. For observed charge `y` in gain-corrected units and predicted charge `mu`, the Poisson score relative to a background-only model `b` is

```text
S = sum over tubes of [ y log(mu / b) − (mu − b) ]
```

The background is estimated using other modules, after removing the tested template from their average. Unlit tubes still penalize a track that predicts light there. Compare the ordinary score with a score capping the observed contribution of a bright PMT at three. The best capped template must have a positive length at most 12 cm. It must beat background on the capped score and a path at least 21 cm long on both scores, each by more than ln(19). Move the estimate only if the short path ends at least 7.7 cm earlier. This solution measures depth alone.

**Continuous deflection or sudden turn.** Use the charge and times of the incident assignment. Measure a slowing proton with angular diffusion in water and an uncertain entry position. The assumed transverse spot widths are 2.3 and 2.7 cm. The per-axis angular width defaults to 4 mrad for both surveys because the simulation uses the measured beam spread. It can be set using `proton_beam_sigma_mrad`. Neither the incident energy nor the individual simulated trajectory enters the calculation. A small longitudinal grid near entry keeps short candidate segments available. The photon yield, propagation delay, cone angle and clock are fitted together. A path with a free initial tilt tests whether a single off-axis track can explain the light.

At each internal boundary allow a common extra direction change downstream, with a width of 0.10 rad in each transverse direction. Write `G` for the best improvement in constrained score over smooth deflection, `F` for the improvement over a free initial tilt, `M` for the number of tested boundaries and `L = ln(19)`. Subtract the largest single module contribution from `G` to obtain `H`. The required evidence is

```text
G > 2L + ln(M)      H > 2L      and      (G − F > L or F > 2L)
```

This checks that one module cannot dominate the decision. It is a score test with empirical thresholds. The model does not literally repeat the fit with a module missing. The candidate must lie more than 7.7 cm earlier. For bends within 12 cm, the short-minus-long capped score must exceed −2H. The full score must exceed −5H unless the capped score is positive. Replacing a fallback endpoint with a turn always requires positive capped contrast. These thresholds are selection choices for position estimation. They have no role in defining truth or counting visible rings.

**Other outcomes.** The entrance estimate has priority, then a qualifying turn. For original distances above 10 cm a smooth trajectory can refine an ordinary endpoint or secondary-based position within 7.7 cm, or replace a non-fallback point more than 7.7 cm farther away. A geometric vertex that agrees within that margin is averaged with the fitted endpoint. The margin is comparable to a photocathode diameter. The measured first-interaction distance used in validation is the displacement from nominal beam entry, including fitted transverse offsets. Only the truth distance follows the particle's actual path.

**Readout.** `proton_review.decision` is `entrance`, `bend`, `profile` or `retained`. Its `position_cm` is present only for replacements. Read `first_interaction_cm` for the final choice. Candidate depths measure z from entry. The reported bend angle is the difference of fitted tangents. It describes a candidate even when the bend loses. The selected vertex exposes this angle through `angle_deg` only when the turn wins. `bend_gain` is H. `short_contrast` is the capped score difference against long tracks. Missing fields indicate unavailable tests. There is no fit to multiple pulses per tube. A missing position is never filled from a beam prior alone.

The quality label `supported` requires agreement of ordinary and smooth distances within 7.7 cm, a stable length (span under 1 cm in the last five optimizer steps), no strong competing short track and G at most L + ln(M). Fallback positions, competing solutions and replacements by entrance or turn are `ambiguous` when tested. Without a trajectory comparison the label is `unassessed` unless an entrance replacement won. This label describes agreement, with no probability calibration. The separate `profile_converged` and `bend_converged` fields record formal optimizer convergence. Finite solutions at the iteration limit are possible.

By default measured data use this same search with the measured survey, active channels and WCTE coordinates. The choice of survey does not change the proton beam spread. The position resolution and charge response still need validation with real proton data. Keep untagged events, missing positions, ambiguous outcomes and depth-only results in the acceptance and distance response. A proton below Cherenkov threshold can continue invisibly before interacting.

## Continuing pions

An elastic scatter can redirect a pion while leaving it enough energy to emit light until it falls below Cherenkov threshold or reaches the wall. The earlier path test accepted an interruption before that endpoint. A final review now also considers a pion that reaches it.

This review runs after the track assignments are fixed. It can add a standard tag only for an untagged pion with a usable automatic prompt window, a beam assignment, at least two supported hadronic tracks and a negative delayed-decay check. An untested decay is ineligible.

1. The elastic path must be the best of the tested paths. Both sides need sufficient light. Its fitted brightness scale must lie inside the allowed interval (0.8, 1.2).
2. Without a premature loss of light to support the turn, the elastic model must beat smooth motion and pion-to-muon decay by more than `2 ln(19)` in score. It must also beat the reference uninterrupted and shortened beam fits by more than `ln(19)`. These thresholds do not give the probability of an interaction.
3. A separate bend fit to the same event must pass the existing checks on both track segments, including light on held-out modules and consistency with quiet and bright PMTs. The elastic model must turn at the first retained junction.

`elastic_continuation` is true only when this review supplied the tag. It identifies a subset of `in_flight`, and leaves `in_flight_strict` and all PMT assignments unchanged. The regular timing fit then estimates the first vertex. If needed, the retained junction supplies a geometric fallback. To reproduce the earlier standard decision in the same numerical environment, exclude these additions while preserving unavailable decisions.


## Incoming momentum at water entry

See [entrance momentum](momentum.md) for the optical fit. Momentum is optional and uses the final incident light fractions. Changes in direction inside the momentum fit represent scattering within a single incident trajectory. They never add extra rings or classify interactions.


## Central light from a stopping pion

A pion continues to emit Cherenkov photons after crossing the conventional kinetic-energy cut 30 MeV above threshold. The opening angle gets smaller as it slows. In a forward view those photons can fill the centre of a ring. Some higher-energy photons reach this region too, particularly for a deflected trajectory. A separate decay hypothesis can reduce the incident fraction here even when no daughter has been resolved.

The interior review is limited to automatic pion fits with a single consistent beam tag, no in-flight tag and no resolved companion. A daughter support score greater than 0.5 vetoes recovery even if the daughter did not pass the split threshold. Repeated prompt PMTs, manually selected windows and shifted windows bypass it. The code compares the incident partition before and after the decay review with the mixed assignment. Their common earlier beam contribution must account for at least 75% of total charge, and the final beam must retain at least half. The existing range estimate must agree with a stopping pattern. When available, the delayed-flash model supplies the visible range.

The calculation uses the projected cone at the 30 MeV margin as the inner boundary. It integrates light to optical threshold along the nominal beam, allowing for multiple scattering and the aperture of each tube. It estimates the common clock and relative intensity scale from the outer ring. A PMT must have an arrival time within 3 ns of the prediction and sufficient direct light. The inner region must span at least three modules and meet the configured minimum PMT count. This is a compatibility test. It cannot uniquely distinguish a near-collinear muon from a pion.

* The analysis ring reclaims only background that the earlier incident and mixed fits both assigned predominantly to the beam. It uses the smaller fraction, vetoes pulses favoured by the muon model and requires at least three recoverable PMTs.
* The inclusive image can reclaim additional background. It weights each pulse by its relative direct intensity times a 1.65 ns Gaussian timing factor, divided by that product plus a diffuse floor of 0.05. This weight is an optical association score. Its value does not determine the truth energy or particle identity.

Neither transfer adds a ring or changes a scatter, decay or vertex decision. The default [momentum estimate](momentum.md) uses the incident ring before either transfer. For unambiguous comparisons keep the analysis and inclusive truth definitions separate.
