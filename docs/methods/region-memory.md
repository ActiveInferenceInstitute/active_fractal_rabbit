# Region memory under noisy observation

Can a filter remember just enough of its past to distinguish a return from a departure? The [region memory filter](../../src/active_fractal_rabbit/region_memory.py) keeps the previous **quadrant** and the current **cell** uncertain together. A coarse history gives repeated transitions a chance to accumulate support even when the full previous cell is rare.

Run the [offline explorer](../guides/explorer.md) for a small example or import the comparison directly from a repository checkout.

```python
from pathlib import Path
from active_fractal_rabbit.region_trial import run_trial

trial = run_trial(Path("configs/default.yaml"), full=True)
for lane in trial["lanes"]:
    control = next(row for row in lane["rows"] if row["name"] == lane["comparator"])
    print(lane["lane"], control["name"], control["gain_nats"], control["gain_ci"])
```

## Estimate a conditional transition

Let $j$ denote the current cell, $k$ the next, and $r$ the quadrant of the previous cell. Coordinates are zero based on a square grid. Each axis splits at half its width, with an extra cell in the low half for odd widths. Count a triple only when both consecutive links belong to a single training trajectory. A missing training row or a trajectory boundary breaks the chain.

Let $B$ be the shared training transition, $N$ the counts and $s$ a positive concentration. A smoothed conditional is

$$
K_{rkj}=\frac{N_{rkj}+s B_{kj}}{\sum_u N_{ruj}+s}.
$$ {#eq:region-memory-kernel}

An unseen context recovers $B$ exactly in real arithmetic. The model selects $s$ from 512, 64, 8 and 1 by pooled log loss on inner validation travellers. The inner fit recomputes both $B$ and $N$. Ties within $10^{-12}$ favor earlier, more strongly regularized settings. The final fit uses all outer training travellers. The shared grid defines the synthetic target across the entire generated sequence. Its bounds are part of task construction.

## Filter instead of guessing a previous quadrant

Use the same noisy-cell emission matrix $A$ as the other predictors. At the first observation, normalize the corresponding likelihood row and propagate once with $B$, retaining the quadrant of the source cell. Subsequent predictions use $L_{rj}$, the joint distribution of previous quadrant and current cell before observing $o$. With quadrant map $q$,

$$
W_{rj}=\frac{A_{oj}L_{rj}}{\sum_{a,b}A_{ob}L_{ab}},\qquad
L'_{uk}=\sum_{j:q(j)=u}\sum_r K_{rkj}W_{rj}.
$$ {#eq:region-memory-filter}

Sum over $u$ to predict the next cell. At prediction time the filter consumes past noisy observations. True cell IDs serve as training labels and scoring targets. A single cached prefix saves repeated filtering. A new traveller or nonmatching prefix reconstructs the law. A dense update costs $O(4n^2)$ for $n$ cells. The joint state has $4n$ entries. The shared harness still materializes each past prefix.

## Read the paired comparisons

[The trial](../../src/active_fractal_rabbit/region_trial.py) scores all predictors on exactly the same held-out steps after each traveller's first report. A task digest checks the data identity before pairing. Mean gain is comparator loss minus region memory loss in natural log units per step. Positive values favor region memory. The 95% percentile intervals resample entire travellers, retaining their steps and pairing. The selected comparator has the smallest observed pooled mean loss among **all** included alternatives, including active-inference candidates. The per-traveller records always use the soft filter as reference.

| Mode | Travellers per process | Comparison roster |
| --- | ---: | --- |
| Quick | 12 | Soft filter, hard filter, online base rate, higher-order backoff Markov |
| Full | 64 | The complete [canonical roster](../../src/active_fractal_rabbit/sota_program_harness.py) |

All four processes use Python generators. The FractalRabbit-labelled process is a synthetic benchmark generator. The Java simulator has a [separate execution path](../guides/study-execution.md). Conditional intervals reuse the fitted model and one split. Selecting the strongest comparator on that same split and testing many contrasts both limit interpretation. The default benchmark roster, gates, manuscript and claim ledger exclude this opt-in challenger.

## Separate simulation variability from resampling

[Independent repeats](../../src/active_fractal_rabbit/region_replication.py) vary the generator, split and observation-noise seeds. Each run refits the filter and compares it against the same soft filter and online base rate. The reporting-gap mechanism retains its configured thinning rule. Seeds depend on process and replicate ID, so extending a run preserves its prefix. Record each task digest, fit strength, sample size, loss and paired gain. The summary gives equal weight to each simulation and reports its mean, range and positive count. The range is descriptive.

Changes in generator, split and noise occur together, so observed variation cannot be attributed to one source. A moving grid can change the quadrant assigned to the same coordinates. Sparse transition counts and homogeneous mobility can make a simpler frequency model preferable. Any proposed change to the canonical roster needs a separate decision and fresh evaluation.
