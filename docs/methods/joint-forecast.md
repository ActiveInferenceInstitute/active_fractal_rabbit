# When replacing a joint forecast changes a speed choice

The [projection diagnostic](../../src/active_fractal_rabbit/projection.py)
compares two ways to carry beliefs forward from the **same** fitted synthetic
model. One keeps the complete distribution over cell, movement and reporting
proxy. The other keeps only its factor marginals after each step. A speed
reading depends on both movement and cell, so dependence lost during projection
can change the preferred controls. Later steps can also change the marginals.

This is an opt-in calculation for a single speed channel. It fits every row of
the selected fixture and scores open-loop forecasts with no new observations.
It estimates neither held-out accuracy nor a change in the default agent's
policy. The controls label synthetic model transitions. They do not prescribe
actions for people or animals.

## Replay

Run the [CLI](../../scripts/30_run_projection.py) from the repository root.

```sh
uv run --frozen --extra dev python scripts/30_run_projection.py
uv run --frozen --extra dev python scripts/30_run_projection.py \
  --fixture large --horizon 24 --speed-class 2 --logits -1 0 0.7 1 2 \
  --output-dir output/runs/projection-large
```

The first command uses the small regression fixture. The second selects the
larger checked fixture explicitly. Both use the observation and model settings
in [the default configuration](../../configs/default.yaml). No Java, network
or simulation is needed once the Python environment is ready. Use separate
output directories to preserve comparisons. Each run stages both tables,
checks existing outputs against the previous report and publishes the JSON
last. A changed CSV, missing report or symlink at a target stops replacement.
Keep one writer per directory and use a fresh directory for manual edits.

For an in-memory result with no writes, call the Python API. The example
prints disagreement intervals, including any that fall between grid points.

```python
from active_fractal_rabbit.projection import run_projection

report = run_projection(fixture="small", horizon=12, speed_class=2)
for span in report["intervals"]:
    if span["reversal"]:
        print(
            span["step"],
            span["lower"],
            span["upper"],
            span["joint_winners"],
            span["projected_winners"],
        )
```

Speed classes use zero-based indexing. The default logit grid runs from zero
through two in increments of 0.025. A custom grid must be strictly increasing
and finite in the range from −100 to 100. The dense reference calculation
accepts horizons from 1 through 256 and at most 50,000 combinations of horizon
prefix and grid point. A single logit produces decisions without intervals.

## What each row measures

For each combination of cell control (continue or explore) and movement
control (persist or reset), repeat that fixed combination for the entire
horizon. The code verifies that movement transitions are invariant to the
previous proxy and speed excludes the proxy. Either proxy control therefore
gives the same speed forecasts. The calculation holds it at persistence.

Let $K$ be the column-stochastic joint transition matrix for a combination.
Its entries multiply the three conditional transition probabilities given
the same previous state. Let $\Pi$ replace a distribution by the product
of its marginals. Starting both forecasts from the product of the fitted
priors, compute

$$
P_t=K P_{t-1},\qquad U_t=K Q_{t-1},\qquad Q_t=\Pi U_t.
$$ {#eq:projection-rollout}

The projected path uses its **own** previous forecast. Comparing $P_t$ with
$\Pi P_t$ would miss accumulated error. The exact reference constructs the
full transition matrix and uses memory quadratic in the number of joint
states. The test suite checks it against explicit conditional enumeration
and the projected path against the native factor rollout.

For a forecast $R$, let $y=AR$ be its speed distribution after marginalizing
the proxy, and $h$ the column entropies of the speed likelihood $A$. Give
class $k$ logit $d$ and all other classes zero. With $m$ speed classes, each
step contributes risk plus ambiguity in nats. Summing through step $t$ gives

$$
G_t(d)=
\underbrace{\sum_{i=1}^t [D_{\mathrm{KL}}(y_i\Vert \mathrm{uniform})
  + \langle h,R_i\rangle]}_{\text{offset}}
-d\underbrace{\sum_{i=1}^t y_{i,k}}_{\text{mass}}
+t\log((e^d+m-1)/m).
$$ {#eq:projection-cumulative-cost}

The last term is common to all controls. The remaining affine scores permit
pairwise intersections throughout the requested logit range. The calculation
sorts intersections, evaluates the open spans and merges adjacent spans with
unchanged winners. Consult the boundary records for ties. These calculations
use floating point with an absolute tie tolerance recorded in the report.

## Interpreting the output

The default directory is `output/runs/projection/`. The complete
`projection.json` contains the input settings, provenance and these tables.

| Table | Reading |
| --- | --- |
| `actions` | One row per fixed combination and prefix. Speed distributions and distances describe the current step. Score offsets, masses, KL sums and error coefficients are cumulative. |
| `decisions` | Minimum-cost sets at each grid point. A reversal requires disjoint sets. Regret is the smallest joint excess cost among projected winners, treated as zero if the sets overlap. |
| `intervals` | Open spans within the grid extent. Endpoints come from score crossings or the requested extent. |
| `boundaries` | Decisions at the extent limits and retained crossings, with tied controls included. |

`projection_actions.csv` and `projection_decisions.csv` mirror the first two
tables. List-valued cells use JSON. Keep the JSON report with both tables to
retain the fixture and configuration hashes, source and lock hashes, runtime
versions, fit row count, transition count and scoring contract.

Total variation (TV) is half the sum of absolute probability differences.
`joint_tv` compares $P_t$ with $Q_t$. `marginal_tv` is the largest TV across
the corresponding individual factors. `speed_tv` compares the speed laws.
`total_correlation_nats` is $D_{\mathrm{KL}}(P_t\Vert\Pi P_t)$ and measures
dependence inside the joint forecast alone.

## Two different guarantees

**Can a projection alone guarantee the same winner?** Let $\delta(K)$ denote
the maximum TV between columns of $K$. A stochastic kernel contracts signed
differences of probability laws by at most this factor. This follows by
splitting the difference into positive and negative parts of equal total
mass and comparing their conditional mixtures. The triangle inequality gives
a recurrence starting at $b_0=0$,

$$
\mathrm{TV}(P_t,Q_t)\le b_t=
\min(1,\delta(K)b_{t-1}+\mathrm{TV}(U_t,Q_t)).
$$ {#eq:projection-tv-bound}

The last term is `projection_residual`. It needs only the current
pre-projection law and its projected product. The speed TV bound is
$v_t=\delta(A)b_t$. The speed entropy difference is bounded by
$H_2(x)+x\log(m-1)$, where $H_2$ is binary entropy in nats and
$x=\min(v_t,1-1/m)$. To see this, couple the two speed laws at their
minimum mismatch probability. Conditional entropy is bounded by the entropy
of the mismatch indicator plus the log of the remaining choices weighted by
the mismatch rate. Maximizing this bound up to $v_t$ gives the stated cap.

The ambiguity difference is at most $b_t(\max h-\min h)$. The preference
difference is at most $|d|v_t$. Summing these bounds yields
`error_offset + abs(d) * error_slope`. The flag `projected_certified` requires
the projected winner's upper cost to be strictly below every rival's lower
cost after allowing for this error. This conservative bound can grow loose
over long horizons.

**What does a comparison of both speed laws establish?** With joint and
projected speed laws $y,z$, the tangent bounds for the convex function
$\sum_i y_i\log y_i$ have remainders $D_{\mathrm{KL}}(y\Vert z)$ and
$D_{\mathrm{KL}}(z\Vert y)$. The cumulative bracket around the joint score
subtracts `forward_kl_nats` and adds `reverse_kl_nats`. The separate flag
`certified` reports strict separation of the joint winner under these
retrospective bounds. It can hold even when the projected winner differs.
Failure of either separation test is inconclusive.

See the [one-step derivation](../validation/validation.md#when-factor-marginals-change-a-one-step-action-ranking)
and the [multistep regression tests](../../tests/test_projection.py).
