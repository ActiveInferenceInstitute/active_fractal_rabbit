# Active Inference Skills for active_fractal_rabbit

Use this portable bundle to choose a procedure and record what its result supports.

| Skill | Observable output | Role |
| --- | --- | --- |
| [Audit a fixture waypoint trace](aii-audit-waypoint-trace/SKILL.md) | Event lineage with missing, repeated and out-of-order records identified | Task skill |
| [Reproduce a research artifact](aii-reproduce-artifact/SKILL.md) | Artifact comparison and source-bound run record | Task skill |
| [Trace a research claim to its evidence](aii-trace-research-claim/SKILL.md) | Versioned source-to-claim evidence trail | Prerequisite |

## Choose a workflow

- [audit-waypoint-trace-worked-procedure](https://github.com/ActiveInferenceInstitute/active_fractal_rabbit/blob/66e7c42704c4edeccf9be2eac1ce1bc0bc029aa2/docs/guides/quickstart.md) uses `local`. Catalog status `reference`. Documentary route.
- [repo-1298742934](https://github.com/ActiveInferenceInstitute/active_fractal_rabbit/blob/66e7c42704c4edeccf9be2eac1ce1bc0bc029aa2/docs/guides/quickstart.md) uses `unspecified runtime`. Catalog status `reference`. Documentary route.

The source links identify reviewed procedures. Check the runtime, input and revision listed by the route before using a retained check as evidence. Record a new observation separately.

## Install or refresh

Use the [pinned Active Inference Skills source](https://github.com/ActiveInferenceInstitute/aii-active-inference-skills/tree/472c77a40b751349e09583bae328e5879249ee55) with Python 3.14 or 3.15. Set the source and destination to your checkouts. Review the dry run before installing in a project.

```sh
skills_source=/path/to/aii-active-inference-skills
project=/path/to/agent-project
test "$(git -C "$skills_source" rev-parse HEAD)" = "472c77a40b751349e09583bae328e5879249ee55" && \
PYTHONPATH="$skills_source/src" python3.14 -m aii_skills export \
  --target codex --out "$project" --repository ActiveInferenceInstitute/active_fractal_rabbit --dry-run
```

For Claude Code use `--target claude`. For Markdown that can be read without agent discovery use `--target portable`. An existing managed installation can be upgraded after inspecting conflicts. A fresh export to an empty staging directory gives an independent copy for comparison.

The [selection receipt](repository-selection.json) records the host baseline, source revision, closure and route evidence. The [install manifest](.aii-skills-install.json) maps files to SHA-256 hashes. Each skill directory carries its own license and notices.
