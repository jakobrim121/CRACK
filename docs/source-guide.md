# Reading and modifying the fitter

Start in [api.py](../src/wcte_duet/api.py) at `fit_hits`. Most analyses only need this function, [FitResult](../src/wcte_duet/result.py) and [Partition](../src/wcte_duet/readout.py).

```text
calibrated pulses
  |  map IDs, choose the survey and prompt interval
  v
initial optical tracks and showers
  |  compare beam paths, secondary light, timing and decays
  v
candidate groups and interaction evidence
  |  interpret the same selected pulses
  +---- hadronic groups ---- incident fractions ---- first position
  |                       +---- stopping pion display
  |                       +---- optional entry momentum
  +---- mixed groups ------- optical checks -------- resolved images
  +---- in-flight and decay flags
```

## Layout

The package is in [src/wcte_duet](../src/wcte_duet). The top level holds
the public interface, validated settings, result types and file formats.
The internal [solver](../src/wcte_duet/_solver) separates the order of
operations from the physics calculations.

| Directory | Responsibility |
| --- | --- |
| `optics/` | Seed cones, finite tracks, optical likelihoods and light transport. The numbered response tables in `optics/tables/` are required together. |
| `stages/`, `views/`, `selection/` | Apply the tests in order, build alternative pulse interpretations and choose between candidates. |
| `beam/`, `tracks/` | Fit the incident particle and test continuations or additional charged paths. |
| `light/`, `sharing/` | Predict direct and indirect emission and divide the measured charge between sources. |
| `decay/`, `vertices/` | Review delayed light, stopping tracks, endpoints and candidate interaction positions. |

The solver imports some modules only after detector selection. Keep those
imports inside the corresponding functions so a measured detector never
inherits simulation geometry from an earlier import.

## Where to change something

| Task | Starting point |
| --- | --- |
| Inspect the central charge | [pion_interior.py](../src/wcte_duet/_solver/decay/pion_interior.py) tests the timing and angular support. [interpret.py](../src/wcte_duet/interpret.py) keeps the decision separate from ring counting. |
| Change per-event options | [settings.py](../src/wcte_duet/settings.py) scopes the PMT and turn settings. [support.py](../src/wcte_duet/support.py) counts distinct tubes. |
| Select live channels | [channels.py](../src/wcte_duet/channels.py) reads masks and [detector_profile.py](../src/wcte_duet/_solver/detector_profile.py) selects geometry and optical receivers. |
| Estimate momentum | [momentum.py](../src/wcte_duet/momentum.py) handles live results, saved inputs and repeated pulses. [entrance_momentum.py](../src/wcte_duet/_solver/beam/entrance_momentum.py) evaluates the normalized spatial and timing likelihood. |
| Read an NPZ or add an output field | [storage.py](../src/wcte_duet/storage.py) and [the command line](../src/wcte_duet/cli.py) |
| Follow the order of the physical tests | [reconstruction.py](../src/wcte_duet/_solver/reconstruction.py) groups the stages that act on the shared event. |
| Examine the optical hypotheses | [early_single.py](../src/wcte_duet/_solver/early_single.py) calls the [track engine](../src/wcte_duet/_solver/optics/api.py). [fast_track_search.py](../src/wcte_duet/_solver/optics/fast_track_search.py) scores particle paths and showers. |
| Trace pulse selection and channel mapping | [io.py](../src/wcte_duet/_solver/optics/model/detector/wctering/seeding/io.py) |
| Inspect how the beam and decay alternatives reach the result | [interpret.py](../src/wcte_duet/interpret.py), [connected_readouts.py](../src/wcte_duet/_solver/stages/connected_readouts.py) and [entry.py](../src/wcte_duet/entry.py) |
| Check missing arcs and apparent duplicates | [continuity.py](../src/wcte_duet/continuity.py) tests missing sectors. [resolution.py](../src/wcte_duet/resolution.py) compares shared images. |
| Trace the vertex choice | [vertex.py](../src/wcte_duet/vertex.py) converts to detector coordinates. [timed_endpoint.py](../src/wcte_duet/_solver/vertices/timed_endpoint.py), [endpoint_response.py](../src/wcte_duet/_solver/vertices/endpoint_response.py), [scatter_endpoint.py](../src/wcte_duet/_solver/vertices/scatter_endpoint.py) and [entrance_light.py](../src/wcte_duet/_solver/vertices/entrance_light.py) calculate the alternatives. |
| Investigate an installation | [integrity.py](../src/wcte_duet/integrity.py) checks the shipped source and detector tables. [engine.py](../src/wcte_duet/_solver/optics/engine.py) initializes the numerical libraries. |

## Follow one call

1. `fit_hits` validates pulse arrays, selects one survey for the process and enters the event-specific settings. A manual prompt interval disables the interaction test.
2. `reconstruct` starts with `initial_views`. Its `_flight` stage checks the beam path, stopping and decay. The next comparisons test secondary light and shared trajectories. Each stage can use results of the earlier stages. Reordering them can change the fitted event.
3. `interpret` reads the chosen groups. It checks optical overlap, charge sharing and PMT support, then fills the fit result. The pion endpoint search uses the incident assignment after the PMT check and before the final discrete charge adjustment. It cannot feed its position back into the selected rings. To reproduce the endpoint input, read the incident column of `result.before_charge_balance` when present and `result.hadronic` otherwise. Proton positions use the existing paths saved by [interaction_fit.py](../src/wcte_duet/_solver/vertices/interaction_fit.py) and [flight_readouts.py](../src/wcte_duet/_solver/stages/flight_readouts.py). [unbroken.py](../src/wcte_duet/_solver/beam/unbroken.py) computes the weighted depth while testing the beam. The fallback selection in [vertex.py](../src/wcte_duet/vertex.py) reads only those summaries. In automatic mode [proton_trajectory.py](../src/wcte_duet/_solver/vertices/proton_trajectory.py) then compares entrance light and paths using the finalized `hadronic` assignment. It cannot change the original assignments or event classification. To reproduce the test use `pmt_ids`, `charges_pe`, `times_ns`, `hadronic` and the original position from the same event.
4. If requested, momentum uses the final incident fractions. The numerical module is loaded only after the active survey is set. Both the live-result and saved-file interfaces use this same calculation.
5. To add a field, give its units and unavailable state in the result class. Include it in `save_result`, test it on the relevant branch and show how to interpret it in the physics guide.

## Conventions inside the solver

* The public API uses cm, ns and PE. Some optical routines use mm or normalized coordinates. The timed endpoint uses a frame relative to the incident port. In [vertex.py](../src/wcte_duet/vertex.py), `_position_cm` maps the absolute solver position to WCTE for measured data and preserves WCSim for simulation. Every position uses `result.vertex_frame`.
* To trace the late elastic decision, start at `elastic_turn` in [interpret.py](../src/wcte_duet/interpret.py). [motion_choices.py](../src/wcte_duet/_solver/tracks/motion_choices.py) combines the existing continuation and bend tests. The standard interaction flag can change after the partitions are fixed.
* In the lower level routines, `q` is charge, `t` is time, `F` is a fractional assignment matrix, `b` is the incident column and `sp` is the beam species. A zero beam index means no assignment. Component numbers are local to a partition.
* Numerical routines may cache geometry, spectra and compiled functions. Event-specific results are scoped to the current fit. Keep each process on a single detector survey. Calls in one process are serialized.
* The default cache root is `~/.cache/wcte`. For a batch cluster, set `WCTE_NUMBA_CACHE` and `WCTE_CACHE_DIR` to writable private directories before importing the fitter. Use `CC` to select a C compiler. Unsupported native calculations fall back to the portable implementation.
* Solver tables include the active-tube survey, optical response, particle range and material data. The numbered `lickety-dome-*.npz` parts form one optical calibration. Retain every part when copying the repository.

## Saved events

An output NPZ has a scalar JSON string in `metadata` and numeric arrays readable with `allow_pickle=False`. It contains the active input indices, mapped PMT IDs, selected charges and times, the three partitions and available intermediate assignments. Column and flag metadata accompany the arrays. The ID convention in the header describes the **input**. Use `input_indices` to recover the original IDs. The file records the chosen vertex mode and the type of the preferred vertex.

The header includes `momentum_requested`, `momentum` and the proton angular spread in mrad. Measured fits also carry the `active_pmt_ids` array. The header has no run-specific calibration lookup. See [the momentum guide](momentum.md).

See [the worked reader](../examples/inspect_fit.py) and [the contributor checks](../CONTRIBUTING.md).
