# Results: Belief Helps Only When Emissions Are Noisy {#sec:results}

The clearest replicated result concerns a specific prediction problem. When a known noisy channel obscures a synthetic cell, propagating the full belief improves next-cell prediction over committing to the most probable cell. When the observation reveals the cell exactly, the two predictions coincide. Several filtering methods can preserve this information.

The broader benchmark compares active inference with the strongest fair alternatives on common held-out rows. The canonical comparisons determine promotion. The multiplicity analysis also includes diagnostic comparisons so that an exploratory finding can be examined without changing the original benchmark decision.

The following sections report the noisy-emission experiment, recovery relative to explicit baselines and the complete multiplicity analysis. Across the synthetic studies, belief-preserving methods form a leading group under noisy observations, adaptive baselines regain the lead under regime switching, and metadata alone gives limited recovery of the withheld cell. The supplements document fixture diagnostics, external simulator runs and the scope of the privacy and safety analyses ([@sec:results-location-risk-integrity]).
