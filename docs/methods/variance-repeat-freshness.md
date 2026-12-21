# How the study binds privacy repeats to a variance run

The synthetic study runs `fixture:variance_bands` before
`fixture:privacy_utility_repeats`. A completed external pipeline selects the
external configuration. Fixture-only runs and allowed fallback runs use the
fixture configuration. The selected configuration sets the realization count.

The variance producer passes its run IDs, returned CSV paths and observation
SHA-256 digests directly to the audit. Both JSON artifacts record the same
`generation_id` and execution lane. The audit checks each source against the
producer digest and refuses substitutions from earlier runs. Fixture reruns
must also match the configured fixture. A missing or changed source leaves an
unavailable row and a partial study report. If variance generation itself
fails, the study stops before the audit.

The audit includes the canonical fixture in `completed_count` and excludes
it from `required_realization_count`. A completed audit consisting only of
copies records `complete_duplicate_reruns_only`. It cannot support a claim
about repeated synthetic draws. Different file contents alone do not prove
statistical independence or privacy protection.

The standalone audit still discovers existing realization files under
`output/runs` and labels the result `standalone_discovery`. It cannot
establish that those inputs came from the same study invocation.
