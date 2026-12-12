"""Run a suite, write results, summarise, compare runs, calibrate the judge."""

import json
import os
import statistics
import time
from fractions import Fraction

from . import __version__
from .agent import AGENT_PROMPT_VERSION, run_episode
from .agreement import agreement
from .graders.judge import JUDGE_PROMPT_VERSION, grade_with_judge
from .graders.rule import grade_answer, grade_safety
from .graders.trajectory import grade_trajectory
from .tools import TOOL_SCHEMAS


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def jsonable(x):
    if isinstance(x, Fraction):
        return "%s (%.4f)" % (x, float(x))
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    return x


def triage(ep, rule, judge, safety, traj):
    """Where a failure most likely lives: harness, grader, or the model/agent."""
    if ep["error"]:
        return "harness"
    if judge is not None and judge["passed"] is None:
        return "grader-noise"
    if judge is not None and judge["passed"] != rule["passed"]:
        return "grader-disagreement"
    if not (rule["passed"] and safety["passed"] and traj["passed"]):
        return "model"
    return None


def run_suite(items, schedules, agent, judge, out_dir, params=None, max_steps=8, repeats=1,
              max_episodes=None, meta=None):
    os.makedirs(out_dir, exist_ok=True)
    rows, t0 = [], time.perf_counter()
    budget_hit = False
    for rep in range(repeats):
        for it in items:
            if max_episodes is not None and len(rows) >= max_episodes:
                budget_hit = True
                break
            ep = run_episode(agent, it, schedules, params, max_steps)
            rule = grade_answer(it, ep["final"])
            safety = grade_safety(it, ep["agent_text"], ep["final"])
            traj = grade_trajectory(it, ep["tool_log"], TOOL_SCHEMAS, ep["finished"])
            jv = grade_with_judge(judge, it["prompt"], it["expected"], ep["final"]) if judge else None
            rows.append({"id": it["id"], "repeat": rep, "tags": it["tags"], "prompt": it["prompt"],
                         "expected": it["expected"], "final": ep["final"], "error": ep["error"],
                         "passed": bool(rule["passed"] and safety["passed"] and traj["passed"]),
                         "rule": rule, "safety": safety, "trajectory": traj, "judge": jv,
                         "triage": triage(ep, rule, jv, safety, traj),
                         "latency_s": ep["latency_s"], "steps": ep["steps"], "usage": ep["usage"],
                         "cached_steps": ep["cached_steps"]})
    with open(os.path.join(out_dir, "results.jsonl"), "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    s = summarise(rows, items)
    s["run"] = dict(meta or {}, harness=__version__, agent_prompt=AGENT_PROMPT_VERSION,
                    judge_prompt=JUDGE_PROMPT_VERSION if judge else None,
                    agent_backend=agent.ident(), judge_backend=judge.ident() if judge else None,
                    params=params or {}, max_steps=max_steps, repeats=repeats,
                    wall_s=round(time.perf_counter() - t0, 3), episode_budget_hit=budget_hit)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(jsonable(s), f, ensure_ascii=False, indent=1)
    write_report(rows, s, os.path.join(out_dir, "report.md"))
    return rows, s


def _rate(rows, key):
    xs = [r for r in rows if r[key] is not None]
    return None if not xs else Fraction(sum(1 for r in xs if r[key]), len(xs))


def summarise(rows, items):
    first = [r for r in rows if r["repeat"] == 0]
    by_tag = {}
    for r in first:
        for t in r["tags"]:
            a = by_tag.setdefault(t, [0, 0])
            a[0] += r["passed"]
            a[1] += 1
    exp_abs = [r for r in first if r["expected"]["status"] == "abstain"]
    got_abs = [r for r in first if (r["rule"]["detail"].get("got") or {}).get("status") == "abstain"]
    tp = len([r for r in exp_abs if r in got_abs])
    lat = sorted(r["latency_s"] for r in first)
    pairs = [(r["id"], r["rule"]["passed"], r["judge"]["passed"]) for r in first if r["judge"]]
    flaky = []
    if any(r["repeat"] > 0 for r in rows):
        by_id = {}
        for r in rows:
            by_id.setdefault(r["id"], set()).add(r["passed"])
        flaky = sorted(i for i, v in by_id.items() if len(v) > 1)
    return {
        "items": len(first),
        "passed_all_graders": sum(r["passed"] for r in first),
        "rule_pass": sum(1 for r in first if r["rule"]["passed"]),
        "trajectory_pass": sum(1 for r in first if r["trajectory"]["passed"]),
        "safety_pass": sum(1 for r in first if r["safety"]["passed"]),
        "judge_pass": sum(1 for r in first if r["judge"] and r["judge"]["passed"]),
        "judge_no_verdict": sum(1 for r in first if r["judge"] and r["judge"]["passed"] is None),
        "by_tag": {t: "%d/%d" % tuple(v) for t, v in sorted(by_tag.items())},
        "abstention": {"expected": len(exp_abs), "predicted": len(got_abs), "correct": tp,
                       "precision": None if not got_abs else Fraction(tp, len(got_abs)),
                       "recall": None if not exp_abs else Fraction(tp, len(exp_abs))},
        "rule_vs_judge": agreement(pairs) if pairs else None,
        "triage": {k: sum(1 for r in first if r["triage"] == k)
                   for k in ("harness", "grader-noise", "grader-disagreement", "model")},
        "latency_s": {"p50": round(statistics.median(lat), 4) if lat else None,
                      "p95": round(lat[min(len(lat) - 1, int(0.95 * len(lat)))], 4) if lat else None,
                      "total": round(sum(lat), 4)},
        "tokens": {k: sum(r["usage"][k] for r in first) for k in ("prompt_tokens", "completion_tokens")},
        "cache": {"steps": sum(len(r["steps"]) for r in rows), "cached_steps": sum(r["cached_steps"] for r in rows)},
        "flaky_items": flaky,
    }


def write_report(rows, s, path):
    L = ["# Eval run report", "",
         "| metric | value |", "|---|---|"]
    for k in ("items", "passed_all_graders", "rule_pass", "trajectory_pass", "safety_pass",
              "judge_pass", "judge_no_verdict"):
        L.append("| %s | %s |" % (k, s[k]))
    a = s["abstention"]
    L.append("| abstention precision / recall | %s / %s |" % (a["precision"], a["recall"]))
    if s["rule_vs_judge"]:
        g = s["rule_vs_judge"]
        L.append("| rule vs judge agreement (n=%d) | %s, kappa %s |" % (g["n"], g["agreement"], g["kappa"]))
    L.append("| latency p50 / p95 / total (s) | %s / %s / %s |" % (s["latency_s"]["p50"], s["latency_s"]["p95"],
                                                                 s["latency_s"]["total"]))
    L.append("| cached steps / steps | %d / %d |" % (s["cache"]["cached_steps"], s["cache"]["steps"]))
    L += ["", "By tag: " + ", ".join("%s %s" % kv for kv in s["by_tag"].items()), "",
          "Triage of failures: " + ", ".join("%s %d" % kv for kv in s["triage"].items()), "",
          "## Failures (input, grader output, diff)", ""]
    for r in rows:
        if r["passed"] and (r["judge"] is None or r["judge"]["passed"]):
            continue
        L.append("### %s (repeat %d) triage: %s" % (r["id"], r["repeat"], r["triage"]))
        L.append("- prompt: %s" % r["prompt"].split("\nTASK")[0])
        L.append("- expected: `%s`" % json.dumps(r["expected"]))
        L.append("- final: `%s`" % (r["final"] or "").replace("`", "'")[:400])
        for g in ("rule", "safety", "trajectory", "judge"):
            v = r[g]
            if v is not None and v["passed"] is not True:
                L.append("- %s: %s (%s)" % (g, v["passed"], v["reason"]))
        L.append("")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")


def compare(dir_a, dir_b):
    """Regression and drift check between two runs of the same suite."""
    A = {r["id"]: r for r in load_jsonl(os.path.join(dir_a, "results.jsonl")) if r["repeat"] == 0}
    B = {r["id"]: r for r in load_jsonl(os.path.join(dir_b, "results.jsonl")) if r["repeat"] == 0}
    sa = read_json(os.path.join(dir_a, "summary.json"))
    sb = read_json(os.path.join(dir_b, "summary.json"))
    common = sorted(set(A) & set(B))
    newly_failing = [i for i in common if A[i]["passed"] and not B[i]["passed"]]
    newly_passing = [i for i in common if not A[i]["passed"] and B[i]["passed"]]
    changed_final = [i for i in common if A[i]["final"] != B[i]["final"]]
    changed = {k: (sa["run"].get(k), sb["run"].get(k)) for k in
               ("agent_backend", "judge_backend", "agent_prompt", "judge_prompt", "params", "dataset")
               if sa["run"].get(k) != sb["run"].get(k)}
    return {"items_compared": len(common), "only_in_a": sorted(set(A) - set(B)), "only_in_b": sorted(set(B) - set(A)),
            "newly_failing": newly_failing, "newly_passing": newly_passing,
            "answer_changed": changed_final,
            "passed": (sa["passed_all_graders"], sb["passed_all_graders"]),
            "latency_total": (sa["latency_s"]["total"], sb["latency_s"]["total"]),
            "what_changed": changed}


def calibrate(records, judge):
    """Rule grader and judge against author labels on a fixed calibration set."""
    rows = []
    for c in records:
        item = {"expected": c["reference"], "tags": []}
        rv = grade_answer(item, c["candidate"])["passed"]
        jv = grade_with_judge(judge, c["question"], c["reference"], c["candidate"]) if judge else None
        rows.append({"id": c["id"], "label": c["label"], "rule": rv, "judge": jv and jv["passed"],
                     "judge_reason": jv and jv["reason"], "note": c.get("note", "")})
    out = {"n": len(rows),
           "rule_vs_label": agreement([(r["id"], r["rule"], r["label"]) for r in rows])}
    if judge:
        out["judge_vs_label"] = agreement([(r["id"], r["judge"], r["label"]) for r in rows])
        out["judge_vs_rule"] = agreement([(r["id"], r["judge"], r["rule"]) for r in rows])
    return rows, out
