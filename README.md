# CRACK · Cherenkov Ring Arc Clustering Kit

CRACK reconstructs Cherenkov rings in the Water Cherenkov Test Experiment
(WCTE). Its analytic fitter, **Duet**, uses detector geometry, charge and
arrival times to estimate how much light each track contributed to each pulse.
It supports pion, proton and muon beams.

[Run the tutorial](examples/WCTE_Ring_Finder_Tutorial.ipynb) ·
[Fit your data](docs/usage.md) · [How the fitter works](docs/physics.md) ·
[Updating from the previous API](docs/migration.md)

![Simulated pion event with measured PMT charge on the left and two fitted rings plus background on the right](docs/images/simulated-pion.png)

*WCSim event 0. Each circle represents a 19-PMT module. The right panel
colors each tube by its largest contribution. The fit retains the fractional
shares, including background, for analysis.*

## Install

Use Python 3.11 or 3.12 on Linux or macOS. From a new terminal, run

```sh
git clone https://github.com/jakobrim121/CRACK.git
cd CRACK
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[notebook]'
python -m wcte_duet verify
```

The notebook installation includes ROOT reading and plotting. For a worker
without Jupyter, install `.` for array inputs or `'.[root]'` for ROOT support.
The checkout includes about 200 MB of detector and optical response tables.
A C compiler enables additional optimizations. The first fit compiles numerical
routines and can take several minutes. Reuse the process for a batch.

## Try two events

```sh
jupyter lab examples/WCTE_Ring_Finder_Tutorial.ipynb
```

The [notebook](examples/WCTE_Ring_Finder_Tutorial.ipynb) fits a simulated
300 MeV pion and a measured pion from Run 2079. It shows prompt charge,
ring assignments and the initial track. The inputs are included. To run
just the simulation from the command line, use an unused output filename.

```sh
python -m wcte_duet fit examples/data/wcsim_pion_300mev_event0.npz pion.fit.npz \
  --particle pion --detector simulation --ids wcsim --momentum
python examples/inspect_fit.py pion.fit.npz
```

## Fit one event in Python

```python
from wcte_duet import fit_hits, load_pulses

ids, pe, ns = load_pulses("examples/data/wcsim_pion_300mev_event0.npz")
result = fit_hits(
    ids, pe, ns,
    incoming_particle="pion",
    detector="simulation",
    pmt_id_space="wcsim",
    min_pmts=15,
    fit_momentum=True,
)

print("Visible ring candidates", result.mixed.count)
print("In-flight interaction", result.in_flight)
for column in range(result.mixed.count + 1):
    hits = result.hits(column, view="mixed")
    name = "Background" if column == 0 else f"Ring {column}"
    print(name, hits.charges_pe.sum(), "PE")

beam = result.hadronic.beam_column
if beam:
    initial = result.hits(beam, view="hadronic")
    print(initial.pmt_ids, initial.charges_pe, initial.times_ns)
```

Supply **one row per pulse**. Charge is in photoelectrons (PE) and time is
in nanoseconds. Repeated photomultiplier tube (PMT) IDs are valid. Retain
delayed light when available. WCSim indices start at zero. WCTE IDs use
`100 * slot + position` with positions from 0 to 18.

## Measured data

Start a fresh Python process when changing detector or live channel list.
Provide calibrated pulses from one selected trigger and the complete live
PMT list, including tubes with zero charge.

```python
from wcte_duet import fit_hits, load_active_pmts

live = load_active_pmts("production.root")  # Configuration.good_wcte_pmts
result = fit_hits(
    ids, pe, ns,                       # Calibrated WCTE pulses for one event
    incoming_particle="proton",
    detector="wcte",
    active_pmt_ids=live,
    pmt_id_space="wcte",
)
```

See [the ROOT example](examples/run2079.py) for the supplied excerpt.
Use your own trigger, calibration and channel configuration for a new run.
The fitter needs no run number or nominal beam momentum.

## Read the result

| Analysis question | Use |
| --- | --- |
| How many visible candidates are there, including electron and positron rings? | `result.mixed.count` |
| Which distinct images can be separated optically? | `result.resolved` and its mapping `result.sources` |
| Which light belongs to the initial track? | `result.hadronic.beam_column` and `result.incoming`. A zero beam column means the initial ring was unidentified. |
| Which pulses contributed to a particular ring? | `result.hits(column, view="mixed")` returns mapped IDs, assigned PE, times, fractions and original input indices. |
| Is there evidence for an in-flight hadronic interaction? | `result.in_flight`. A muon or a fixed prompt window gives `None`, meaning unavailable. |
| Where was the first interaction? | `result.first_interaction_cm` and `result.vertex_frame`. A missing point is `None`. Check `result.axial_position_only` before using x or y. |
| What was the incident momentum? | Request `fit_momentum=True` for pions or protons. Check `result.momentum` before reading `momentum_mev_c` or `kinetic_mev`. |

The three partitions describe the **same prompt pulses**. Column zero is
background in each. Ring columns start at one and belong to one partition.
A pulse can contribute to more than one ring. The charges from `hits` are
already weighted. Use `result.input_indices` to recover the original rows.

Ring count and the interaction flag answer different questions. A projectile
can stop producing light after a collision, or produce a visible shower
without a second hadronic track. See [validation and limitations](docs/validation.md)
before interpreting rates or selecting vertices.

## Where to go next

- [Analysis guide](docs/usage.md) covers timing, adjustable cuts, input formats and batches.
- [Momentum guide](docs/momentum.md) explains the estimator and its quality checks.
- [Source guide](docs/source-guide.md) traces one fit through the solver.
- [Contributing](CONTRIBUTING.md) covers tests, numerical changes and builds.
- [Notices](NOTICE.md) records the origins of code, examples and calibration tables.
