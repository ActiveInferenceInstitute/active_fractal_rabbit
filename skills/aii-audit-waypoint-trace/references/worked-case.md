# Worked case for audit a fixture waypoint trace

A constructed trace observes cue-1, records action 1 against cue-1, and marks a fixture arrival. Inspect sequence and prerequisite links.

Make the action refer to a future observation. A matching terminal label then fails to establish trace order. An action after arrival also invalidates the trace.

```pycon
>>> def check(events):
...     seen = set()
...     for index, (kind, value) in enumerate(events):
...         if kind == "observation":
...             seen.add(value)
...         if kind == "action" and value not in seen:
...             return "unbound action"
...         if kind == "terminal":
...             return value == "arrival" and index == len(events) - 1
...     return False
>>> check([("observation", "cue-1"), ("action", "cue-1"), ("terminal", "arrival")])
True
>>> check([("action", "cue-2"), ("observation", "cue-2"), ("terminal", "arrival")])
'unbound action'
>>> check([("observation", "cue-1"), ("terminal", "arrival"), ("action", "cue-1")])
False

```

This is an original, synthetic exercise. The [pinned public entry point](https://github.com/ActiveInferenceInstitute/active_fractal_rabbit/blob/66e7c42704c4edeccf9be2eac1ce1bc0bc029aa2/docs/guides/quickstart.md) supplies project context for the method. Execute a native path separately if a claim depends on that path.
