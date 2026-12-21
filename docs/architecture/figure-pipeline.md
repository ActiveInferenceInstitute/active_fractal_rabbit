# From synthetic run files to manuscript figures

[Figure generation](../../src/active_fractal_rabbit/figures.py) reads one
completed run and the shared summaries in its parent `runs/` directory.
`generate_figures(run_dir, figure_dir=None)` preserves the order in
`figures.enabled`. An explicit output directory takes precedence over
the directory containing the configured registry. By default the files go
under `output/figures/`.

## Follow a figure from source to claim

| Step | Owner | What to check |
| --- | --- | --- |
| Load a run | [inputs.py](../../src/active_fractal_rabbit/figure_renderers/inputs.py) | Trace CSVs and metrics belong to the named run. Several panels may use one shared summary. |
| Declare the source | [catalog.py](../../src/active_fractal_rabbit/figure_renderers/catalog.py) | `SUMMARY_FILES` maps figure keys to shared JSON filenames. The same mapping supplies primary source paths in the registry. |
| Draw the panels | [Figure families](../../src/active_fractal_rabbit/figure_renderers/) | Waypoint, inference, recovery, sensitivity, sensing, baseline, regime, gate, privacy, comparison, evidence and overview renderers share [label helpers](../../src/active_fractal_rabbit/figure_renderers/common.py) and the [font and palette contract](../../src/active_fractal_rabbit/figure_style.py). |
| State what the figure supports | [catalog.py](../../src/active_fractal_rabbit/figure_renderers/catalog.py) | Each caption names its evidence and claim boundary. The template reads the corresponding alt text and description from the same registry. |
| Write and verify the batch | [output.py](../../src/active_fractal_rabbit/figure_renderers/output.py) | Check the image checksum, primary source checksum when applicable, and the binding of key, caption and hashes. The contact sheet is for manual review. |

For example, the [reference policy panel](../../src/active_fractal_rabbit/figure_renderers/policy.py)
compares predictive entropy and divergence from preferences. Equal totals can
come from different component values. The number of ties counts reports where
all controls have equal scores **at the precision saved in `policy_trace.csv`**.
A small difference can disappear when written to CSV. The chart therefore
uses `policy_exploration_selected_fraction` in the run's `metrics.json` for
the two-control selection shares. It omits those shares when that metric is
unavailable or the controls differ from the continuation and exploration pair.
A mean posterior weight is a probability, while a selection share counts
the choices made by the reference filter.

## Regenerate and inspect

Use the [fixture quickstart](../guides/quickstart.md) and the
[run guide](../RUN_GUIDE.md). Supply a complete synthetic study for the
default selection. The [visual quality audit](../../src/active_fractal_rabbit/visual_quality.py)
checks image readability, registered files and checksum bindings. The
[visual claim audit](../../src/active_fractal_rabbit/visual_claim_audit.py)
checks the figures against manuscript citations and the evidence available
for each claim. Inspect the contact sheet and the full-size panels for
clipped labels, overlapping legends and misleading scales.

A bad key, repeated key, empty selection or invalid resolution stops the
batch before rendering. Each renderer has a temporary Matplotlib style,
and the batch leaves the caller's open figures in place. Images and JSON
are built in a private staging directory. The
[publication helper](../../src/active_fractal_rabbit/publication.py) installs
the registry last and restores prior files if a replacement fails. Use one
writer per destination. Readers can observe successive file replacements,
so verify the completed registry before consuming an updated batch. If
rollback fails, the error identifies the retained backup directory.

## Add a panel

1. Put the drawing code in its family module. Register a single-summary
   renderer in `_SUMMARY_RENDERERS` and its input in `SUMMARY_FILES`. Bind
   figures with extra inputs explicitly in `_prepare_figures`.
2. Add the source, caption and claim boundary to the catalog. Match the
   [visual expectation](../../src/active_fractal_rabbit/visual_claim_audit.py)
   to the actual data, encoding and limitations.
3. Update [the default keys](../../src/active_fractal_rabbit/config.py),
   [fixture settings](../../configs/default.yaml), manuscript references
   and count checks together. Keep the synthetic scope explicit.
4. Extend [the figure tests](../../tests/test_figure_pipeline.py), regenerate
   the study and check the unchanged panels against the same input files.
   The [font audit](../../tests/test_visual_quality.py) scans the entire
   renderer package, including new modules.
