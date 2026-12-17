# Contributing

Use a clean Python 3.11 or 3.12 environment from the checkout root.

```sh
python -m pip install -e '.[test,root]' build
python -m wcte_duet verify
python -m pytest -q
ruff check src tests examples tools
ruff format --check src tests examples tools
python -m build
```

The quick tests check selection, shared charge, detector geometry, numerical derivatives, overlapping images, vertex choice, sparse inputs and saved results. They run without private events. Run `python tools/build_capture_grid.py` to independently recompute the stopping-light calibration. To check the rendered examples, install the notebook extra and run the [tutorial](examples/WCTE_Ring_Finder_Tutorial.ipynb) from a fresh kernel.

## Numerical changes

Review a solver or calibration change before refreshing hashes. Compare accelerated calculations to a direct implementation and test boundary cases. Then run `python tools/refresh_manifest.py`, inspect the manifest changes and repeat the checks. The manifests are part of the compiler cache identity. Keep line endings stable in numerical tables. Keep compiled libraries and generated event data out of the source tree. The two tutorial events and their survey are the only tracked event inputs.

## Changes to reconstruction

1. Fix the pulse arrays, survey, input convention, beam particle, window selection policy and options. Keep truth labels outside the reconstruction.
2. Check prompt indices, IDs, charges and times before comparing assignments. Check that each row sums to one, including background. Verify the PMT minimum on distinct channel numbers.
3. Check the tagged initial ring, its charge, all three counts, shower recovery, in-flight and decay decisions, position coverage and position errors. Record paired gains and losses. Report false interactions and large count errors separately.
4. Compare vertex errors on the same collisions, then report the additional events with a position. Exclude depth-only estimates from transverse-resolution claims.
5. Record startup and warm CPU time separately. Confirm results in an installed wheel, including a batch that changes settings between successive calls.

Keep the meaning of a saved field stable. When the physics selection changes, update the [measurement definitions](docs/validation.md) and provide an independent comparison.
