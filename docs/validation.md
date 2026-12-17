# Validation and limitations

A fitted ring, an interaction tag and a vertex are separate results. Treat
each as a measurement with its own acceptance. A detector event by itself
cannot establish the true reaction type.

## Reproduce a release check

Run the [tutorial](../examples/WCTE_Ring_Finder_Tutorial.ipynb) in a fresh
environment. The following are reference outputs from the two included
events, using automatic timing, 15 PMTs and the default angle settings on
Linux with Python 3.11. The beam column is one-based.

| Input | Prompt PMTs | Mixed rings | Hadronic groups | Hadronic beam column |
| --- | ---: | ---: | ---: | ---: |
| WCSim pion, event 0 | 500 | 2 | 2 | 1 |
| WCTE Run 2079, event 15 | 278 | 3 | 2 | 1 |

These are reconstruction outputs. The measured event has no simulation
truth. For any event, first check that the selected pulse indices and mapped
PMT IDs agree. The sum of the assigned charges, including background, must
reproduce each measured pulse. For example, after `result = fit_hits(...)`
run

```python
import numpy as np

for view in (result.hadronic, result.mixed, result.resolved):
    shares = view.fractions
    np.testing.assert_allclose(shares.sum(axis=1), 1.0, rtol=0, atol=1e-8)
    np.testing.assert_allclose(view.charge_pe(result.charges_pe).sum(), result.charges_pe.sum())
    assert np.all(view.pmt_counts(result.pmt_ids)[1:] >= result.min_pmts)
```

In a paired check on Fir, the reorganized solver and the previous research
solver with the same prompt-window fix matched exactly on the two tutorial
events, two additional simulated pions and two simulated protons. All 73
saved arrays matched. The JSON headers differed only in software version.
This small comparison tests preservation of the calculation.

Version 2.4.0rc8 includes the prompt timing correction used in those research
runs. When an earlier, weaker peak is selected, the fitter retains all valid
pulses inside its 15 ns window. The 30 ns exclusion applies only to the
search for that earlier peak. See the [boundary test](../tests/test_trigger.py).

## What to measure on simulation

Use a sample independent of the events used to choose the settings. Document
the beam, detector response, live channels, trigger, sample selection and truth
definition. Compare the fitters on identical events, including failures.

- **Multiplicity** measures the fraction of events with the correct count.
  Compare each partition to a matching truth definition. Record the table of
  predicted and true counts so large mistakes are visible.
- **Initial track** needs a beam assignment before any overlap can be measured.
  Report the fraction with an assigned beam separately from its quality.
  Compare the tagged column to the true incoming segment directly. Choosing
  the best matching ring after looking at truth would hide identification
  mistakes.
- **Assignment quality** can use a charge-weighted Dice score. For true and
  fitted initial charges per pulse, sum the smaller of the two charges over
  pulses, multiply by two and divide by the sum of both charge totals.
  Score a missed nonempty track as zero. State how empty truth tracks and
  pulses outside the prompt window are handled.
- **Interaction efficiency** is the number of correctly tagged interactions
  divided by all true interactions in the selected sample. **Purity** uses
  the same numerator divided by all positive tags. Define the incident
  kinetic-energy threshold, target volume and allowed processes in advance.
  For an in-flight hadronic study, exclude capture at rest and decay alone.
  Keep an unavailable flag separate from a negative flag. Report events
  without a supported ring, including any positive tags.
- **First vertex** needs both coverage and residuals. Report how many true
  first interactions have a returned position. For those with a position,
  compare fitted minus true coordinates in the same frame. Report bias and
  spread against true depth. Include axial-only results in the depth study
  and exclude them from transverse and full 3D resolution.
- **Momentum** should be checked against true water-entry momentum. Report
  the fraction with an estimate, the quality selection and the residual
  distribution at each beam setting. See the [momentum guide](momentum.md).

Repeat the comparisons separately by particle, energy and distance from
the entrance. Vary optical calibration and live-channel exposure. Purity
depends on the relative abundance of the processes in the selected sample.

## Reproducibility and computing cost

Use `python -m wcte_duet verify` to check the source and numerical tables.
Save the output of `python tools/runtime_report.py --detector simulation`
alongside a batch. For measured data, use `--detector wcte --active-pmts`
with the configuration file. Record the commit, input checksums and
nondefault options as well.

The compiler, numerical libraries and CPU can affect which of several close
likelihood minima wins. Recheck a representative sample before combining
results from different environments. Measure the first fit separately from
the average CPU time of subsequent events. Reuse one geometry and active
mask per worker to amortize initialization.
