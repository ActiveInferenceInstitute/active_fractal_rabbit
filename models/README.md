# GNN model specifications

This directory holds the Generalized Notation Notation (GNN) specifications for
the active-inference generative models declared by this repository. The GNN
files are the **single source of truth for model structure**: hidden factors
and their cardinalities, observation modalities and their cardinalities, the
`A` (likelihood) and `B` (transition) factor-dependency structure, the control
cardinalities, and whether the conditional-independence approximation applies.

## Reading a coupled transition

The first axis of each transition tensor identifies the next state of the
target factor. Each incoming hidden-state edge contributes a previous-state
axis in the order recorded in `Connections`. The last axis selects the control.
For example, `B_cell` in the factorial model conditions on the previous
cell and the previous movement mode. The reference model conditions only on
the previous cell. Dropping the movement axis changes the model, even when a
parser can still recover the dependency graph.

The local loader checks every declared axis. The parser test compares the
pinned reader's dimensions with both dependency lists. The fixture test
also checks the shapes and parent order of the learned native tensors.

## Files

| File | Model | Scope |
| --- | --- | --- |
| `single_factor_reference.gnn.md` | `single_factor_reference` | One hidden factor (`cell`, 16 states) and four modalities (`location` 16, `time_of_day` 4, `speed` 4, `report_burst` 2); every `A` depends on `cell`; `B` on `cell`; 2 controls. |
| `factorial_latent_mode.gnn.md` | `factorial_latent_mode` | Three hidden factors (`cell` 16, `movement_mode` 3, `cognitive_proxy_mode` 3) and six modalities (`location` 16, `time_of_day` 4, `speed` 4, `report_burst` 2, `cell_delta` 2, `return_flag` 2); coupled `A`/`B` dependencies; controls (2, 2, 2). |

Both files describe the default 4x4 fixture surface (16 spatial cells, 4 time
bins, 4 speed categories, 2 burst categories).

## Tensors are learned from declared initialization defaults

The `A`/`B`/`D` tensors are estimated from declared training rows by the
in-repo model builders (`src/active_fractal_rabbit/pomdp.py` and
`src/active_fractal_rabbit/factorial_pymdp.py`). They are not fixed numeric
constants; the `## InitialParameterization` section declares the exact
initialization defaults the builders start from (the smoothing floor and the
uniform/degenerate slices), and learning overrides them. The `default=` hint on
a `D_*` declaration (for example `D_cell[16,type=float,default=uniform]`) names
the same floor at the declaration site. The `## ModelAnnotation` section records
the estimation and tuning contracts, and the `## ModelParameters` section
records `model_id` and `conditional_independence`.

## Loader and drift guard

`src/active_fractal_rabbit/gnn_spec.py` parses these files into the
`GenerativeModelSpec` dataclass from `model_spec.py`. `gnn_spec.load_specs()`
returns the parsed specs; `single_factor_spec()` and `factorial_spec()` keep
working unchanged for existing callers. `tests/test_gnn_spec.py` asserts the
GNN-derived specs equal the in-code declarations field by field, so editing one
side without the other fails the test suite. When the pinned upstream checkout
is available, the same suite also re-parses each file with the upstream
`gnn.parsers.markdown_parser.MarkdownGNNParser` and compares the parsed factor,
observation, and control cardinalities plus the `A`/`B` dependency edges against
the in-code declarations; it skips with an explicit reason when the checkout or
its virtualenv is absent.

## Upstream pin

[The machine-readable pin](../.github/gnn-pin.json) records the release tag,
source revision, package version, and record date. [The conformance pointer](../.github/GNN.md#canonical-pin)
shows those coordinates alongside the gate that reads them. Consult the
[upstream syntax reference](https://github.com/ActiveInferenceInstitute/Generalized_Notation_Notation/blob/fe5f9cc0d717e71e3855e0029843da4cc98ef3d4/docs/gnn/reference/gnn_syntax.md)
from that source revision.

Run the model checks from this repository root:

```bash
./run.sh gnn
```

The gate prepares the pinned checkout, runs the shared reader to validate the
pin, pointer, and both declared specifications, then runs
[`tests/test_gnn_spec.py`](../tests/test_gnn_spec.py). Those tests run the pinned
validator and compare the parsed structure with the in-code declarations.
The gate requires a nonempty suite with zero skips. For offline execution, set
`GNN_CHECKOUT` to a prepared clean checkout at the pinned revision. See the
[GNN conformance arm](../docs/RUN_GUIDE.md#gnn-conformance-arm).

## Claim boundary

Synthetic-only. These specs describe the structure of models scored on the
fixture-first synthetic FractalRabbit lane; they are not evidence of
real-world behavioral validation, and the factorial latent-mode model remains a
diagnostic surface rather than a locked predictive candidate. The
cognitive-proxy factor is a synthetic reporting-process state, not real
cognition or intent.
