# Analysis guide

The commands below assume you are in the repository root. Start with the [tutorial](../examples/WCTE_Ring_Finder_Tutorial.ipynb) for two complete events.

## Install from a checkout

Use Python 3.11 or 3.12. From the directory containing `pyproject.toml`, run

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install .
python -m wcte_duet verify
python tools/runtime_report.py --detector simulation > runtime.json
```

**Keep a consistent numerical environment.** Save the runtime report with each production batch. Numerical libraries and compiler availability can change which hypothesis wins. See [the reproducibility notes](validation.md#reproducibility-and-computing-cost).

For direct access to the active channels in production ROOT files, install with `python -m pip install '.[root]'` in place of the plain installation. Passing a NumPy array of channel IDs needs only the base dependencies.

The first fit compiles numerical routines. Keep the same Python process for a batch. A C compiler enables additional optimizations on supported platforms. The installer includes the detector response tables, about 200 MB. No additional download of experiment files is needed.

## Try it without a data file

From the checkout root, use a fresh output directory or unused filenames.

```sh
python examples/make_event.py event.npz
python -m wcte_duet fit event.npz event.fit.npz --particle pion --detector simulation --ids wcsim --momentum
python examples/inspect_fit.py event.fit.npz
```

This produces 229 synthetic pulses on one cone. The toy track ends abruptly after 70 cm. It can trigger an in-flight flag even with just one visible ring. The example demonstrates the file format and charge accounting. It omits the physics needed to measure efficiency or vertex resolution.

## Fit one event

Supply the full event, including delayed light. Use one row per pulse. The arrays contain tube IDs, calibrated charge in photoelectrons (PE) and times in nanoseconds. Repeated IDs are allowed.

```python
from wcte_duet import fit_hits, load_pulses, save_result

ids, pe, ns = load_pulses("event.npz")
result = fit_hits(
    ids, pe, ns,
    incoming_particle="pion",
    detector="simulation",
    pmt_id_space="wcsim",
    min_pmts=15,
    fit_momentum=True,
)

print(result.info)
print(result.hadronic.count, result.mixed.count, result.resolved.count)
print(result.in_flight, result.first_interaction_cm)
if result.momentum is not None:
    m = result.momentum
    print(m.momentum_mev_c, m.kinetic_mev, m.quality)

beam = result.hadronic.beam_column
if beam:
    initial = result.hits(beam)
    print(initial.pmt_ids, initial.charges_pe, initial.times_ns)
    print(result.incoming_charge_pe)
background = result.hits(0)
save_result("python.fit.npz", result)
```

**Check the tube numbering before fitting.** For the included simulation, `pmt_id_space="wcsim"` takes **zero-based** indices from 0 to 1842. If a ROOT branch stores one-based tube numbers, use `np.asarray(tube_numbers, dtype=np.int64) - 1` exactly once. Look up the branch convention because a single event can miss either end of the range. For `"wcte"`, use `100 * slot + sensor_index` with the sensor index starting at zero. Returned IDs are always mapped WCTE IDs. Recover original inputs with `ids[result.input_indices]`.

For a ROOT tree, pass the three corresponding arrays from each entry directly to `fit_hits`. The NPZ reader accepts `pmt_ids, charges_pe, times_ns` or `raw_pmt_ids, charges, times`. File field names do not determine the numbering scheme. Check the ID convention and inspect `result.info` for unmapped or inactive channels.

| Keyword | Meaning |
| --- | --- |
| `incoming_particle` | Required. Use `"pion"`, `"proton"` or `"muon"`. |
| `detector` | `"simulation"` by default. Use `"wcte"` with `active_pmt_ids` for data. |
| `active_pmt_ids` | All live WCTE channels, including those that did not fire. Omit for simulation. |
| `fit_momentum` | Default `False`. Set `True` for pion or proton entry momentum and kinetic energy. |
| `slot_efficiency` | Optional correction for the momentum fit. On for data, off for simulation. Set `False` for data already corrected with the same curves. |
| `pmt_id_space` | `"wcte"` by default. Select `"wcsim"` for zero-based WCSim tube IDs. Measured data require WCTE IDs. |
| `min_pmts` | Minimum distinct prompt PMTs per reported ring, default 15. Try 20 for a stricter requirement. This also changes the track search. |
| `track_merge_angle_deg` | Optional turn threshold in degrees, from 0 to 180. Leaving it unset keeps the native thresholds. It does not impose a final angular cut on every pair. |
| `prompt_search_ns` | Optional pair of times limiting where a pion or proton prompt peak can be found. Keeps the automatic interaction and delayed-flash tests. |
| `prompt_window_ns` | Optional fixed pair of start and end times. For an interaction study, leave this unset. A fixed window disables the interaction decision. |
| `vertex_mode` | `"auto"` uses all eligible position tests. `"timing"` skips early pion turns, entrance flashes and the proton endpoint readout. `"basic"` uses the original candidate alone. |
| `proton_beam_sigma_mrad` | Angular standard deviation per transverse direction. Measured data and simulation both default to 4 mrad. Passing `None` also uses that default. The command-line flag is `--proton-beam-sigma-mrad`. |
| `event_id` | Integer recorded in the output, default 0. It has no influence on reconstruction. |

## Measured data

Use the measured WCTE geometry for every real run. The input pulses must already be calibrated and associated with the desired trigger. Read the active PMT list **once per configuration**. You can also pass a one-dimensional integer array obtained directly from the acquisition system.

```python
from wcte_duet import fit_hits, load_active_pmts, save_result

live = load_active_pmts("production.root")  # Configuration.good_wcte_pmts
# ids, pe and ns are aligned arrays for one calibrated event.
result = fit_hits(
    ids, pe, ns,
    incoming_particle="proton",  # or "pion"
    detector="wcte",
    active_pmt_ids=live,
    fit_momentum=True,
)
save_result("measured.fit.npz", result)
```

The active list describes exposure. Never construct it from the PMTs that fired. A live PMT with no charge constrains the fit. A disabled PMT contributes no constraint. A powered-down module still occupies space in the water. No run number or nominal momentum enters the calculation.

`load_active_pmts` also accepts a one-dimensional NPY file or a text list of integer IDs. If the ROOT file contains different masks, use `entry=` to select the correct row of the **Configuration tree** for the batch. This is a configuration index, independent of the event number. Each Python process keeps one survey and mask because the numerical kernels cache detector geometry. Start a fresh process for a different mask. Multiple runs with identical masks can share a worker.

## Displaying the centre of a stopping pion

Use `result.hadronic` for the pre-interaction analysis. For an optical display of that same track, `result.inclusive` can also show prompt light from the end of a stopping pion's path. The two views have the same ring count. Each conserves the measured charge, including the unassigned column. Never add the two partitions.

```python
tag = result.inclusive.beam_column
if tag:
    light = result.hits(tag, view="inclusive")
    print(light.pmt_ids, light.charges_pe, light.times_ns)
if result.pion_extra is not None:
    print("Additional light for display in PE", result.charges_pe @ result.pion_extra)
```

The extra light can include contributions outside the 30 MeV analysis margin. A delayed flash can accompany an ordinary stop. Keep `result.incoming` for the analysis. To display a mixed event with showers, continue to use `result.mixed`. See [the interior test](physics.md#central-light-from-a-stopping-pion).

In a saved event, `inclusive` is stored only when the interior test made an assignment. Use `event["inclusive"] if "inclusive" in event else event["hadronic"]` to read either case. `pion_restored` is the per-pulse fraction already returned to the analysis ring. `pion_extra` is the additional per-pulse fraction used only for the inclusive image. Both are optional Python properties or fields. The file stores `before_interior` only for modified analysis rings. Subtract this array from the incident column to obtain `pion_restored`. The JSON header gives any recovered totals as `pion_restored_pe` and `pion_extra_pe`.

## Prompt timing

Automatic selection normally looks across the full readout. When a separate trigger identifies the interval containing the prompt peak, use `prompt_search_ns=(start, end)` or `--prompt-search-ns START END`. Supply times in the same ns clock as the pulses. The peak search uses the interval from start inclusive to end exclusive. The fit retains the usual 15 ns integration around that peak and can still use later light to test pion decay. An empty search interval yields no prompt hits. Keep the entire pulse list. Avoid combining this option with a manually fixed integration window.

## Entrance momentum

The default estimator uses `result.momentum_incoming`, the incident fractions before the interior test. This prevents a range-dependent recovery from biasing the momentum. Replay from disk uses the same input.

The parameter `fit_momentum=True` stores the estimate in `result.momentum` and the saved JSON header. `None` with `momentum_requested=True` means that no estimate was obtained. For the selection used in the single-ring study, require one mixed ring, one hadronic ring and `result.hadronic.beam_column == 1`. The fit also accepts an identified incoming track in a multiple-ring event. That broader selection has a different detector response.

To estimate momentum from an existing result without repeating the ring search, use

```python
from wcte_duet import estimate_momentum

m = estimate_momentum("measured.fit.npz")  # or estimate_momentum(result)
if m is not None:
    print(m.momentum_mev_c, m.kinetic_mev, m.single_ring)
```

New files include the live mask. For real-data fits saved before rc7, supply `active_pmt_ids=live` to `estimate_momentum`. Old run labels never select calibration data. To read an estimate already in a file without recomputing it, see [the reader](../examples/inspect_fit.py). See [the momentum guide](momentum.md) for the physical model, controls, quality flag and limitations.

## Read the assignments

Column **0** is background. Ring columns run from **1** through `count`. A zero `beam_column` means that no incident ring was identified. Always check it before indexing. A pulse can contribute to several columns. The PE returned by `hits` already include the assigned fraction.

```python
for column in range(result.mixed.count + 1):
    hits = result.hits(column, view="mixed")
    print(column, hits.charges_pe.sum(), hits.input_indices)

# Includes the background in element zero.
print(result.mixed.pmt_counts(result.pmt_ids))
print(result.mixed.charge_pe(result.charges_pe))
```

Use `input_indices` to map selected rows back to the original event. Pulses outside the prompt selection have no row in these matrices. The three partitions describe the same prompt charge, so analyze one view at a time. A column number in one view has no guaranteed counterpart in another.

## Use the first interaction

```python
if result.in_flight is None:
    print("Interaction test unavailable")
elif not result.in_flight:
    print("No in-flight interaction tagged")
elif result.first_vertex is None:
    print("Tagged event without a position")
else:
    x, y, z = result.first_interaction_cm
    print("Position frame", result.vertex_frame)
    print("Detector z (cm)", z)
    if not result.axial_position_only:
        print("Measured x, y (cm)", x, y)
    if result.proton_review is not None:
        test = result.proton_review
        print("Proton vertex decision and agreement", test.decision, test.reliability)
    if result.proton_endpoint is not None:
        point = result.proton_endpoint
        print("Original proton endpoint method", point.method)
        print("Close to optical threshold", point.near_threshold)
    print("Turn angle if measured (degrees)", getattr(result.first_vertex, "angle_deg", None))
```

`detector="wcte"` returns **WCTE survey coordinates in cm**. The nominal beam enters at (0, 0, −134.8763) cm. `detector="simulation"` retains the WCSim frame. All vertex candidates, fitted entry points and saved positions use the frame named by `result.vertex_frame`. Detector z increases along the beam. Subtract the entry z to obtain depth. A missing angle has no implied value.

**Proton positions.** Call `fit_hits` once with `incoming_particle="proton"`. Automatic mode first recovers missing positions from the existing beam paths. Then it checks for a short entrance signal, a gradual change in direction and a single abrupt turn, even when a position was already found. It uses the same prompt hits. The in-flight flag, ring counts and PMT assignments stay fixed. A turn used to estimate a position does not establish a separately visible ring.

Use `result.first_interaction_cm` for the selected position. For a tagged proton, `result.vertex_candidate or result.proton_endpoint` gives the position before the trajectory review. `result.proton_review` records the decision and the competing solutions. `supported` indicates agreement between measurements, `ambiguous` indicates competing or weak evidence, and `unassessed` indicates that the comparison was unavailable. These categories need separate detector response studies. A hard cut can preferentially remove the very early interactions of interest.

Simulated positions use the nominal entry (0, −42.476249695, −134.8763) cm. If `result.axial_position_only` is true, only z was measured. Measured data use the same automatic proton search and default beam spread as simulation. Check `result.proton_review.beam_sigma_mrad` on reviewed events to see the value used. See [proton endpoints](physics.md#proton-endpoints), [the trajectory test](physics.md#proton-trajectory-review) and [the validation checks](validation.md).

`result.elastic_continuation` identifies a standard interaction tag added when the outgoing pion continues to its expected light endpoint. This decision requires a well-supported turn and an explicit comparison with pion decay. See [the decision rules](physics.md#continuing-pions) and [the validation checks](validation.md) before using this selection.

## Command line and batches

```sh
python -m wcte_duet fit event.npz tighter.fit.npz --particle pion --detector simulation --ids wcsim --min-pmts 20
python examples/inspect_fit.py tighter.fit.npz
python examples/fit_events.py inputs/*.npz --out results --particle pion --detector simulation --ids wcsim --momentum
python -m wcte_duet fit pulses.npz data.fit.npz --particle proton --detector wcte --ids wcte --active-pmts production.root --momentum
python -m wcte_duet momentum data.fit.npz
```

The `momentum` command prints a JSON object or `null` and leaves its input unchanged. With either command, `--no-slot-efficiency` disables the relative efficiency correction for the momentum calculation. Use `--active-pmts` with an older real-data fit that lacks its mask.

The writer refuses to replace an existing file. [Inspect a saved event](../examples/inspect_fit.py) with NumPy alone. [Fit a directory](../examples/fit_events.py) in one worker. For parallel processing use separate spawned worker processes, each processing several events.

## Before counting interactions

* The hadronic interaction flag is unavailable for muons and for a fixed prompt window. Treat `None` separately from `False`.
* A flag can come from missing light, even if no ring meets the PMT threshold. Check `has_prompt_hits`, `has_ring_support`, the beam trigger and readout quality. Count these cases separately when measuring acceptance.
* A missing `first_interaction_cm` means no tagged position was obtained. A true `axial_position_only` means only depth was measured. The reported x and y are then the nominal beam center.
* A visible ring count and an in-flight interaction count answer different questions. In particular, a stopping particle can scatter without producing a second visible ring. Capture at rest and decay alone are negatives in the interaction reference.

[How it works and output definitions](physics.md) · [Validation](validation.md) · [Source guide](source-guide.md) · [Contributing](../CONTRIBUTING.md) · [Provenance and notices](../NOTICE.md)
