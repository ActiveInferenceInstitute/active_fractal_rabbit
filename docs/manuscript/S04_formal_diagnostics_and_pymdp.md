# Supplementary S4 - Formal Diagnostics Stay Proxies and Provenance Checks {#sec:formal-robustness}

This supplement collects the implementation-level formalisms — robustness, privacy-proxy, and provenance contracts, plus the pymdp performance/interpretability boundary — that underpin but are not part of the main-line generative-model argument ([@sec:formal-model]).

The robustness extensions keep the same artifact discipline as the generative model of [@sec:formal-model]. A return-conditioned prior introduces a visited-destination feature

$$
r_i = \mathbb{1}\{s_i \in V_{i-1}\},
\qquad
V_i = V_{i-1} \cup \{s_i\},
$$ {#eq:return-feature}

and promotes it only when the move-step conditional entropy reduction

$$
\Delta H_\mathrm{return}
= H(s_i \mid s_{i-1}) - H(s_i \mid s_{i-1}, r_i)
$$ {#eq:return-entropy}

meets its threshold and the persistence Brier loss exceeds the numerical floor (`output/runs/return_structure_analysis.json`). The candidate's clipped Brier improvement over persistence is a separate descriptive measure ([@fig:return-structure]). We summarize variation across synthetic realizations with empirical bands.

$$
\mathcal{B}_\alpha(z)
=
\left[
Q_\alpha(\{z_j\}),
Q_{1-\alpha}(\{z_j\})
\right],
$$ {#eq:variance-band}

where $z_j$ is a scalar verdict metric from realization $j$. These bands are descriptive synthetic-realization intervals, not population confidence intervals.
They should be read like bootstrap-style uncertainty summaries over generated software runs, not like a guarantee that the same interval would cover a real-world population quantity [@efron1994bootstrap].

For each synthetic traveller $a$ in $\mathcal{A}$, the signature for representation $M$ is a sorted list. Repeated events remain in the list. Its support $E_a$ contains each distinct event once.

$$
\Gamma_a(M)=\operatorname{sort}\big[(\tau_i,c_i^M)\mid \mathrm{traveller}(i)=a\big],
\qquad E_a(M)=\operatorname{supp}\Gamma_a(M).
$$ {#eq:signature}

The time bin $\tau_i$ is always present. In the column called `all`, the code $c_i^M$ is the spatial cell. The `no_location` code combines time, speed and burst. The remaining codes retain time with burst or time alone. Switching from the first representation to the second changes which variables enter the signature. The representations therefore do not form a nested sequence.

For the set $\mathcal P$ of unordered pairs of distinct travellers, the two summary statistics are

$$
U(M)=\frac{|\{\Gamma_a(M)\mid a\in\mathcal A\}|}{|\mathcal A|},
\qquad
C(M)=\frac{1}{|\mathcal P|}\sum_{(a,b)\in\mathcal P}
\mathbb{1}\{E_a(M)\cap E_b(M)\neq\varnothing\}.
$$ {#eq:privacy-frontier}

In [@eq:privacy-frontier], unicity $U$ is the number of distinct signatures per traveller. Two travellers with the same events but different visit counts can have different signatures. For coincidence, the set-valued signature is intentional. $C$ counts a pair once if it shares any coded event and returns zero when there are no pairs. Both summaries ignore sequence order. Shared codes alone establish neither an encounter nor a privacy guarantee [@sweeney2002kanonymity; @dwork2006differential_privacy; @buchholz2024trajectory_privacy_sok].

The hardened anomaly probe in [@fig:hardened-anomaly-detection] compares reference surprise with an online Markov baseline that uses only cells, with the following forecast score

$$
\mathcal{S}_i^\mathrm{Markov}
= -\log \widehat{P}_{i-1}(s_i \mid s_{i-1}),
$$ {#eq:markov-surprise}

and reports both AUC and operating-point metrics. The comparator expresses the configured decimal pseudocount and observed counts in common integer units before division. Equal conditional probabilities then yield identical surprise scores. A tied positive–negative pair contributes half credit to AUC.

Finally, result-critical manuscript tokens are bound to source artifacts by a provenance tuple

$$
\pi_k = (k, p_k, \eta_k, h_k, v_k),
$$ {#eq:token-provenance}

where $k$ is the token, $p_k$ the source artifact path, $\eta_k$ the JSON key path, $h_k$ the source checksum, and $v_k$ the rendered value. Rendering is trusted only if the artifact exists, the key resolves, the checksum is current, and the formatted artifact value byte-matches the token.

## pymdp Adds Interpretability Without Predictive Leadership {#sec:pymdp-performance-interpretability}

The pinned single-factor `pymdp` agent consumes the same `A`, `B`, `C` and `D` arrays as the reference filter. The benchmark matrix reports performance status `{{PYMDP_SOTA_STATUS}}` and diagnostic status `{{PYMDP_INTERPRETABILITY_STATUS}}`. The agent exposes variational free energy, policy posteriors and expected free energy under this model ([@fig:pymdp-diagnostics]). A comparison with the next-cell predictors in [@sec:results-sequence-reporting-gates] would require the same scored target, observation history and evaluation rows. The factorial state checks and policy counts are reported separately in [@sec:factorial-pymdp-latent-modes]. The promotion criteria in [@sec:roadmap-sota-gates] concern matched comparisons.

When `model.engine` is `both`, the pipeline constructs a batched JAX `Agent` from the tensors above and runs a sequential perception-action loop: variational state inference under the current empirical prior, policy inference returning the policy posterior and expected free energy, deterministic action selection, and an empirical-prior update through the selected control's transition slice [@heins2022pymdp; @pymdp2026docs; @pymdp2026jaxmigration]. Two comparisons are emitted. First, a matched-prior validation: at every step the pymdp variational posterior is compared against the exact Bayes posterior computed from the same prior and tensors; on the default run the maximum absolute difference is {{PYMDP_EXACT_INFERENCE_DELTA}}, which validates the inference implementations against each other. Second, a closed-loop comparison: the full trajectories diverge (maximum absolute posterior difference {{PYMDP_LOOP_POSTERIOR_DELTA}} on this run) through policy-induced prior divergence — differing action-selection criteria (expected free energy versus the preference-cross-entropy proxy score of [@eq:policy-proxy]) select different controls, which propagate different empirical priors, so subsequent posteriors legitimately differ. Because the posteriors agree under matched priors at every step, the closed-loop divergence is fully explained by differing action sequences rather than any latent inference discrepancy. Its magnitude is trajectory-specific, not a stable property of the implementations. Both traces are emitted side by side in `output/runs/default/pymdp_trace.csv` and `output/runs/default/policy_trace.csv`. The pymdp trace additionally records, per timestep, the agent's own variational free energy (the final fixed-point iterate returned by `infer_states`), the wall-clock step runtime, the policy posterior, and the expected free energy of every policy, so the full diagnostic surface of the pinned library is a run artifact rather than an internal quantity.
