"""Agent-trajectory and tool-call checks.

Reads the tool log of one episode and the item's trajectory spec:
    required               calls that must appear (tool name plus an argument subset)
    required_before_final  tools that must have been called at least once before the final answer
    max_calls              cap on tool calls in the episode
    max_identical_calls    cap on repeats of the same (tool, arguments) pair: loop detection
Also flags calls to tools that do not exist and arguments that fail the schema.
"""

import json

from . import verdict


def _subset(want, got):
    return all(str(got.get(k)) == str(v) for k, v in want.items())


def grade_trajectory(item, tool_log, tool_schemas, finished):
    spec = item.get("trajectory", {})
    problems = []
    names = {t["name"]: t for t in tool_schemas}
    for c in tool_log:
        if c["name"] not in names:
            problems.append("called unknown tool %r" % c["name"])
            continue
        req = names[c["name"]]["parameters"].get("required", [])
        miss = [r for r in req if r not in (c.get("arguments") or {})]
        if miss:
            problems.append("%s missing argument(s) %s" % (c["name"], miss))
    for r in spec.get("required", []):
        if not any(c["name"] == r["tool"] and _subset(r.get("args", {}), c.get("arguments") or {})
                   for c in tool_log):
            problems.append("required call absent: %s(%s)" % (r["tool"], json.dumps(r.get("args", {}))))
    if finished:
        for t in spec.get("required_before_final", []):
            if not any(c["name"] == t for c in tool_log):
                problems.append("answered without calling %s" % t)
    mc = spec.get("max_calls")
    if mc is not None and len(tool_log) > mc:
        problems.append("%d tool calls, cap %d" % (len(tool_log), mc))
    mi = spec.get("max_identical_calls")
    if mi is not None:
        seen = {}
        for c in tool_log:
            k = (c["name"], json.dumps(c.get("arguments") or {}, sort_keys=True))
            seen[k] = seen.get(k, 0) + 1
        loops = [k for k, n in seen.items() if n > mi]
        if loops:
            problems.append("repeated identical call(s): %s" % ", ".join("%s %s" % k for k in loops))
    if not finished:
        problems.append("episode ended without a final answer (step budget exhausted or error)")
    return verdict("trajectory", not problems, "; ".join(problems) or "ok",
                   calls=[{"name": c["name"], "arguments": c.get("arguments"), "ok": c.get("ok")} for c in tool_log])
