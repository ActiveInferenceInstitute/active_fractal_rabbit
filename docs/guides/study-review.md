# Review a completed synthetic study

Use the [explorer](explorer.md) to run small experiments on the checked
fixtures with `scripts/31_explore.py`. Use `scripts/32_review_study.py` to
inspect decisions already recorded in a study. The review reads six JSON
files, checks their consistency and builds a single HTML file. Opening that
file requires only a browser with JavaScript enabled.

## Build and verify the page

Start at the repository root with Python 3.14, uv 0.13.7 and the locked
dependencies available locally. The [quickstart](quickstart.md) covers
environment setup. Reading a completed study requires neither Java nor
the manuscript renderer. For an offline session, keep uv offline too.

```bash
export UV_OFFLINE=1 UV_PYTHON_DOWNLOADS=never
uv run --frozen python scripts/32_review_study.py
uv run --frozen python scripts/32_review_study.py --verify-only
```

Open `output/review/study.html`. **Save measurements** exports the selected
fields embedded in the page. Keep the original JSON files for verification.

If you need inputs, follow the [study execution guide](study-execution.md).
Run `uv run --frozen python scripts/07_run_full_study.py --lane fixture`
for the no-Java path or use the combined run below. A single pipeline run,
the explorer and `--lane external` alone each omit required analyses. Wait
until the writer finishes and check its report in `output/runs/study_reports/`.
Use an isolated checkout to preserve an earlier study.

## Six source files

The default input directory is `output/runs/`. The
[consistency checks](../../src/active_fractal_rabbit/study_checks.py)
read these regular files directly. Paths recorded inside them are metadata.

| Source | What to inspect |
| --- | --- |
| `multiplicity_ledger.json` | Individual intervals, corrected decisions and the primary and diagnostic counts |
| `poisoning_robustness.json` | Fixture detection scores by seed, perturbation and training protocol |
| `variance_bands.json` | Execution lane, generation ID, expected draws and source digests for the repeat audit |
| `privacy_utility_frontier_repeats.json` | Availability, duplicated inputs, coarsening and minimum-collection decisions |
| `factorial_pymdp_analysis_fixture.json` | Fixture prediction targets, scored rows and coverage of policy and free-energy calculations |
| `anticipatory_analysis.json` | Gap-filling and location-blind Brier skill on the indicated source |

## Four questions to ask

### Which comparisons survive adjustment?

In **Comparisons**, select **Primary only** and switch between **Individual
interval**, **Holm** and **Benjamini–Hochberg**. Select a tile to inspect
the mean gain, interval and p-value together. A positive gain favors the
candidate. A small one-sided p-value alone cannot clear the interval rule.
Both adjustments use the full family even when the display shows only
diagnostics. A diagnostic clearance applies to its own test conditions.
A regime shows the lowest lower bound across realizations. Combining it
with the highest upper bound could mix two different intervals. Only
generator lanes display paired endpoints. The interval and adjustment
counts describe comparisons. A generator lane must also pass its separate
leakage screen to qualify for the program. The program requires all canonical
lanes to pass.

The directional tail counts nonpositive bootstrap means. For each lane and
each individual regime realization, the reader checks whether that count
permits the signs of both percentiles. Interpolation across zero permits
either sign. A zero in a rounded historical table has an unknown sign.
This check never pairs a regime-wide interval extreme with another draw's
tail.

Each paired comparison needs at least two held-out travellers and a separate
training partition. For current generator tables the reader replays the seeded
split and checks the recorded IDs and counts. Diagnostic lanes also list the
reports retained for each traveller. The first report starts the filter, so
each held-out traveller must contribute at least one further report to the
paired comparison. The reader reconciles those totals with candidate scores,
matches each regime row to its declared split and verifies that the diagnostic
CSV files reproduce their JSON tables. Older summaries may omit split metadata.

A full score table needs one finite, nonnegative loss for each declared
candidate. The reader checks the named pair against the complete roster and
the producer's family definitions. Each program lane tests its fixed AIF
candidate against the lowest-loss eligible baseline. Each regime selects
the lowest loss within both families. Embedded scores use their stored
precision. The six-decimal leaderboards allow tied minima and must agree
with the selected losses, roles and paired interval at that precision.
An empty header cannot waive the score checks. The reader inspects every
lane and realization for a split, scored steps, a sampling protocol or a
named loss pair. A population on a grid or a row population paired with
a program's run size or candidate names also requires the full roster.

Some historical summaries report only held-out counts, intervals and
tails. Program summaries may also give just a run size or an unnamed
training-partition count. The reader can check their reported comparisons
and counts. These summaries cannot verify a candidate ranking.

The portable reader checks the reported counts, thresholds and adjustments.
Current producers keep the exact bootstrap probabilities. For older six-place
tables with a declared resample count, the ledger can recover a probability
when it identifies a unique count on the bootstrap grid. It applies the
thresholds and adjustments before rounding the displayed values.

The challenge pack and release checks also have the producer tables.
They recheck the declared
lanes and every regime and seed, reconstruct the interval minima and maximum
tail probabilities, then recompute the whole ledger. A matching set of source
digests alone cannot establish that the decisions came from those sources.

### What information did the detector have?

In **Integrity**, choose a disturbance and rate, then expand the scores by
seed. The two protocols score identical damaged reports against the same
Markov baseline. Initial reports are excluded from the scored rows.

- **Reported prefix.** Both predictors learn from earlier reported cells
  in stored traveller order. The reference filter scores each report
  before updating its counts. It also sees the unchanged time, speed and
  burst categories. The experiment fixes the categories before corruption,
  so it does not simulate online processing of raw waypoints.
- **Full clean fit.** The sensitivity check fits the reference on the
  complete undamaged fixture, including future rows. Its extra information
  can change the result. Keep this check separate from the primary one.

The lines span the 2.5th to 97.5th percentiles of area under the ROC curve
(AUC) across perturbation seeds on one fixture. Separation requires the
filter's lower endpoint to exceed the Markov upper endpoint. The paired
check instead takes the difference within each seed and tests whether its
lower endpoint exceeds zero. The two decisions can differ. Even in a
combined run this panel describes the fixture. Consult the separate
`poisoning_robustness_external.json` for simulator results when available.
Each control retains its shuffled AUCs in draw order. The reader checks
the interpolated percentile, the count at or above the observed score and
the mean against those same draws. The benchmark also matches the lane
and the digest of the parsed observations. Regenerate earlier summaries
without these fields in an isolated directory before using them as evidence.

### How many distinct inputs were tested?

In **Privacy**, both results use the configured fixture and each completed
variance draw. A success on the fixture alone can therefore give a positive
count even when every variance draw fails. Copies count toward completion.
Identical sequences of parsed reports count once in the distinct total.
Unavailable draws enter neither total. The downloaded measurements list the
fixture first, followed by the requested draws and their availability.

The repeat audit checks the generation ID, execution lane and
expected draw count against the variance file. For each completed repeat
it checks the file digest and the digest of the parsed waypoint rows.
Changing number formatting or line endings cannot create a new draw.
The repeated criteria require at least two current simulator results,
all distinct from the configured fixture, both distributed samples and one
another. The producer records those exclusions using the parsed observations.
A standalone replay can score files without establishing a current producer.
Distinct observations alone leave statistical independence unknown.

The joint test requires both excess utility and event uniqueness to stay
level or fall at every coarsening step. The reader checks the measurements
at each grid, including intermediate steps. The minimum-collection criterion is
separate. It includes the utility floor and excludes the risk ceiling.
Both comparisons use the unrounded measurements, so a value shown at the
cutoff can fall on either side. Event uniqueness is a synthetic risk indicator
and cannot establish privacy protection for people.

### Are the prediction targets comparable?

In **Prediction**, check the target, available information and scored rows
before comparing losses. A next-cell score and joint scores over four or six
fields answer different questions. Read the policy and free-energy counts
separately. On rows without a direct free-energy evaluation, the factorial
analysis records predictive loss as a proxy. All six model rows must be
present, even when a measurement is unavailable.

For gap filling, positive Brier skill means lower error than persistence.
A negative value means higher error. Both filters fit the full sequence
before locations are masked during scoring. Both observe speed,
which is derived from displacement. Only one conditions the transition on
speed. Gap scores cover masked non-initial reports and persistence holds
the last reported cell. In the blind test, filters see the first location
per traveller and all reports count. Persistence uses a base rate first
and the true previous cell thereafter. Check the source label before
comparing this panel across runs.

## Preserve and recheck a review

To inspect retained files, point `--runs` at the directory containing the
six inputs and choose an unused `.html` path. Repeat the same paths for
verification.

```bash
uv run --frozen python scripts/32_review_study.py --runs retained/runs --output output/review/retained.html
uv run --frozen python scripts/32_review_study.py --runs retained/runs --output output/review/retained.html --verify-only
```

The builder refuses to replace a different page. Verification reads all
six sources, checks their contents, rebuilds the page in memory and
compares every byte. Expand **Source files and SHA-256 digests** to identify
the exact input bytes. Even a whitespace change to a JSON input changes
its digest. Changes to the reader can also change the page.

Keep the original page, source files, study report and code revision
together. If verification fails, inspect the named input or use the
original reader revision. Preserve older studies when a schema changes.
A matching page establishes consistency with the supplied files. It cannot
authenticate the producer, prove that all files came from a single run,
replay raw trajectories or establish publication readiness. Use the
[run guide](../RUN_GUIDE.md) for the separate project checks.

## Run the pinned simulator offline

The optional combined study needs Git, JDK 21, Maven, locally available
build plugins and dependencies, and a clean, writable simulator source
cache. The [external configuration](../../configs/fractalrabbit_external.yaml)
specifies the upstream URL and full commit. The source checkout lives in
`.cache/fractalrabbit/fractalrabbit-<first 12 commit characters>/` and
must have the configured `origin` and commit available locally. Use a
dedicated cache because the runner checks out the pinned commit detached.
Set `AFR_JAVA_HOME` if needed for [JDK discovery](external_lane.md).

```bash
export AFR_OFFLINE=1 UV_OFFLINE=1 UV_PYTHON_DOWNLOADS=never
uv run --frozen python scripts/00_preflight.py
uv run --frozen python scripts/07_run_full_study.py --lane both --dry-run
uv run --frozen python scripts/07_run_full_study.py --lane both
```

Preflight checks the toolchain. The dry run lists planned work. Neither
proves that the cache contains a buildable revision. With `AFR_OFFLINE=1`
the [simulator runner](../../src/active_fractal_rabbit/fractalrabbit.py)
skips upstream fetches and runs Maven offline. It checks the commit and
tree in a private local checkout, builds a fresh dependency JAR, and checks
its SHA-256 digest before and after execution. A previously built JAR
alone cannot satisfy these requirements. Missing source or Maven inputs
can block the run. The separate upstream sensitivity comparison also needs
cached candidate revisions and may report a blocked result.

The flag applies to the simulator build. It does not configure uv, the
GNN reader or the manuscript renderer. The simulator generates synthetic
trajectories and can produce different draws on the same pinned revision.
