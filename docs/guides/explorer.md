# Three questions for the offline explorer

Run these commands from the repository root with the pinned uv and Python versions. They use the checked synthetic fixtures and local Python generators. No Java, notebook server, API key, browser package, or prior study output is needed.

```bash
uv sync --frozen --extra dev
uv run --frozen python scripts/31_explore.py
uv run --frozen python scripts/31_explore.py --verify-only
```

Open `output/runs/explorer/index.html` locally in a browser. All plots, controls and data travel with this file. The snapshot download contains the full numerical record. Keep the whole directory to verify it.

## Can timing reconstruct a cell?

Open **Belief replay**. Leave location withheld and select any traveller. Step through adjacent reports with the arrow keys on the slider. The left plot links up to 72 recent observations in report order. A segment says nothing about the path taken between observations. Axes are in kilometres. The right grid uses zero-based cell coordinates with row zero at the bottom. A cell's ID is the row times the grid width plus the column.

The orange outline marks the synthetic truth. Read the mass on that cell alongside the most probable cell. A wrong top choice can still give the right cell substantial probability. Entropy measures the spread of that distribution. The sparkline summarizes the whole selected record. The report loss uses the predictive probability of that report before conditioning. The top-1 numerator counts correct posterior modes across **all** travellers.

Switch location to **Visible** without changing report. This restores an almost direct readout of the target. Both runs use the same square grid and fit all rows. Withholding cell labels during filtering still allows features derived from consecutive positions. Loss covers a different set of channels in each mode. Avoid treating the two losses as scores for the same event. The separate sensitivity sweep also changes how cell boundaries are defined. See [inference models](../methods/inference-models.md).

## Can an approximation change what looks best?

Open **Forecast disagreement**. Start at one step, set the logit to zero, then increase it through the orange span. Watch which row minimizes each cost column. Try a longer horizon. The span endpoints come from line intersections. The slider samples one grid, so the exact endpoints need not be selectable.

This experiment fits a separate factorial model to the small checked fixture. Each combination of controls repeats for the entire forecast without observing new evidence. The two forecasts differ in how they propagate dependence. The [joint forecast guide](../methods/joint-forecast.md) derives the scores, explains ties and error certificates, and shows how to export arbitrary grids.

## Does memory improve next-cell prediction?

Open **Model comparison**. Read the paired differences from zero. A positive value means the comparator had higher loss than region memory on the same steps. Switch among the four synthetic processes. The x-axis rescales per process. Expand the table to distinguish log loss from top-1 accuracy, mean squared probability error per cell and expected calibration error (ECE).

The quick view uses 12 travellers, four comparison models and 500 traveller resamples. For 64 travellers, the complete comparison roster and 2,000 resamples, run the full view. Optional repeats generate additional paths, splits and noise for two fixed controls. These can take several minutes.

```bash
uv run --frozen python scripts/31_explore.py --full --repeats 10
uv run --frozen python scripts/31_explore.py --verify-only --output-dir output/runs/explorer_full_r10
```

Open `output/runs/explorer_full_r10/index.html`. Compare the intervals for one fit against the dot strip for ten fresh fits. An interval that excludes zero on one sample can coexist with mixed directions across new simulations. The [region memory method](../methods/region-memory.md) describes training, replication and limits on interpretation.

## Audit a snapshot

| File | What to check |
| --- | --- |
| `index.html` | Self-contained interactive reader. It runs without network access. |
| `snapshot.json` | Source, lock and input digests, posterior vectors, action forecasts, decision boundaries, model fits, timings, split metadata and per-traveller gains. |
| `replay.csv` | One row per traveller, report and channel setting. Reports start at one. Cells start at zero. |
| `comparison.csv` | One row per process and model, with paired gain limits and task identity. |
| `replications.csv` | Present for positive repeat counts. Contains both control comparisons for every generated sample. |
| `manifest.json` | SHA-256 of every other member. Written last after staging the bundle. |

Use one writer per destination. `--full` alone uses `output/runs/explorer_full`. A positive `--repeats N` appends `_rN`. Choose `--output-dir PATH` to keep another version. A rebuild checks existing contents and refuses unrelated files, symlinks, altered views and different run modes. An intact bundle in the selected mode can be replaced. Timings vary across builds.

Verification recounts the top choices from the saved posterior vectors and checks the report losses. It checks accuracy against counts of correct predictions and compares each gain with the difference between the two saved losses. It also checks the optional replicate gains, recomputes slider decisions at the integer horizons and compares every regenerated view byte for byte. Use the same source revision for this check. It does not refit models, authenticate the producer or verify a signature. Keep a separate digest of the manifest to establish identity later. The explorer lives outside the manuscript and promotion gates.
