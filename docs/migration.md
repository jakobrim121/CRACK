# Updating an analysis from the previous CRACK API

The Duet package uses the distribution name `wcte-duet` and the Python
import `wcte_duet`. Use a fresh environment to avoid accidentally loading
the older `wcte` package. Existing scripts that unpack three return values
need to switch to a single [FitResult](../src/wcte_duet/result.py).

| Previous interface | Current interface |
| --- | --- |
| `from wcte.api import fit_hits` | `from wcte_duet import fit_hits` |
| `prediction, hypotheses, diagnostics = fit_hits(...)` | `result = fit_hits(...)`. Read [the output definitions](physics.md) for the new diagnostics. |
| `prediction["fractions"]` | `result.mixed.fractions` for a display including showers |
| `prediction["shared_charge_pe"]` | `result.charges_pe[:, None] * result.mixed.fractions` |
| `prediction["hard_labels"]` | `result.mixed.fractions.argmax(axis=1)` for a per-pulse display |
| `prediction["input_indices"]` | `result.input_indices` |
| `min_track_pmts` | `min_pmts`, a positive integer. The default is 15. |
| `count_method` and `partition_method` | Omit both. The package exposes the analytic Duet fit. |
| `WCTE_SURVEY` or `survey=` | Clear the environment variable, set `detector="wcte"` and pass `active_pmt_ids`. The physical survey ships with Duet. |
| `wcte.session.fit_event` | Run `fit_hits` in a separate process for each detector configuration. The [notebook](../examples/WCTE_Ring_Finder_Tutorial.ipynb) shows how. |
| `wcte.display.plot_event` | `wcte_duet.display.plot_event` |
| `python -m wcte` | `python -m wcte_duet fit INPUT.npz OUTPUT.npz --particle pion --detector simulation --ids wcsim` |

Duet fits full pulse times. Omit the legacy `clock_decimals` argument.
A fixed `prompt_window_ns` disables the hadron interaction decision. To
restrict only the peak search for a beam pion or proton, use
`prompt_search_ns`. Leave `track_merge_angle_deg` unset to keep the native
angle tests. It controls the optical track search and does not set a
universal final separation angle.

The earlier [reference implementation](https://github.com/jakobrim121/CRACK/tree/cf9dca18ed73bf3828dc013a4707fb1cebb08606)
remains available for reproducing historical results. A change of fitter
can change pulse selection, multiplicity and assignments. Compare results
on the same inputs before combining measurements from different versions.
