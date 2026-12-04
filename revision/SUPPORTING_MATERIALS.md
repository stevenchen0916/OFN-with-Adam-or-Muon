# OFN revision results and supporting materials

The two benchmark directories contain test results for seeds 292–301. Each `evaluation_*.json` gives the individual test errors, the paired log interactions and their intervals, and any applicable interaction changes or within-architecture contrasts.

- [`matched`](../revision_runs/heat/evaluation_matched.json) compares the published setting, a common-rate comparison, and the matched two-rate Adam control.
- [`joint`](../revision_runs/heat/evaluation_joint.json) uses architecture-specific local learning-rate selection. Each benchmark has a `selection.json` with archived and newly evaluated validation scores.
- [`raw`](../revision_runs/heat/evaluation_raw.json), [`gate`](../revision_runs/heat/evaluation_gate.json), and [`long`](../revision_runs/heat/evaluation_long.json) cover removal of hidden-layer normalization, a Full OFN gate fixed at 0.5, and training from initialization for 40,000 updates.
- The [Burgers results](../revision_runs/burgers/) use the [original frozen Burgers test set](../burgers/data/). The [heat results](../revision_runs/heat/) use the same set of [1,000 independent heat inputs](../results_fresh_test_revision/data/test.npz) for original and new models. The [heat score directory](../results_fresh_test_revision/scores/) contains all 90 original-model evaluations, including the individual input errors. The [heat analysis](../results_fresh_test_revision/analysis/) includes grouped errors, the primary interaction, and the input-paired ranking.
- The [heat run archive](../revision_runs/heat_runs.zip) and [Burgers run archive](../revision_runs/burgers_runs.zip) each include 140 formal runs and their final weights, 36 validation search runs, and six smoke runs. `result.json` records validation observations, timing summaries, and the final checkpoint hash. Each benchmark also has its frozen protocol, software manifest, and source snapshot. The ZIP paths are relative to the repository root.

## Regenerate the figures

The [figure directory](../revision_figures/) provides PDF and PNG versions and the R source. From the repository root, install the R packages `ggplot2`, `jsonlite`, `patchwork`, `scales`, and `ragg`, then run:

```sh
Rscript revision_figures/plot_revision.R
```

The accuracy figure uses the independent heat scores and the archived Burgers scores. Training times are medians from the original formal runs. The time-to-target figure uses the original validation traces and reports the median among runs that attained each target. The controls figure reads the revision interaction estimates and paired 95% t intervals.

To check the archived files before regenerating figures or launching jobs, run `sha256sum -c revision/SHA256SUMS` from the repository root. See the [Slurm commands](SLURM.md) for the training and scoring entry points.
