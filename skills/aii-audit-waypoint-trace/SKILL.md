---
name: aii-audit-waypoint-trace
description: "Trace a synthetic waypoint result through its fixture observations, chosen actions and stopping condition using local records."
---


# Audit a fixture waypoint trace

Trace a synthetic waypoint result through its fixture observations, chosen actions and stopping condition using local records.

## Procedure

1. Identify the fixture and the reported run in its manifest. Use the retained synthetic trace as the input.
2. Walk events in recorded order. Key IDs by event kind, check each action's referenced observation occurred earlier, and verify the terminal condition against the run's target.
3. Bind the conclusion to the checked trace and state sequence. List simulator or real-world evidence separately when it was supplied.

## Stop condition

Stop the fixture claim when a record is missing, a link points forward, or a terminal event precedes an action claimed to lead to it.

## Worked case

Use the [worked case](references/worked-case.md) to check a known input and see how the result changes under the negative control.

## Inputs

- One retained fixture lane, seed, manifest and ordered synthetic events
- Expected terminal event and links from actions to consumed observations

## Expected outputs

- Event lineage with missing, repeated and out-of-order records identified
- A claim scoped to the fixture lane and retained states

## Sources

- <https://github.com/ActiveInferenceInstitute/active_fractal_rabbit/blob/66e7c42704c4edeccf9be2eac1ce1bc0bc029aa2/docs/guides/quickstart.md>
