"""Command line.

    python -m harness run       --agent scripted:reference --judge scripted:judge_strict --out runs/ref
    python -m harness run       --agent ollama:qwen3:14b --judge ollama:qwen3:14b --live --out runs/qwen3-14b
    python -m harness compare   runs/ref runs/qwen3-14b [--fail-on-regression]
    python -m harness calibrate --judge scripted:judge_lenient
    python -m harness check     runs/ref --expect configs/ci_expect.json

Without --live, any backend other than scripted can only be served from the cache:
a cache miss stops the run instead of calling a model.
"""

import argparse
import json
import os
import sys

from .backends import make_backend
from .cache import DiskCache
from .runner import calibrate, compare, jsonable, load_jsonl, read_json, run_suite

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _p(*a):
    return os.path.join(ROOT, *a)


def cmd_run(a):
    cache = DiskCache(a.cache)
    agent = make_backend(a.agent, cache, offline=not a.live)
    judge = make_backend(a.judge, cache, offline=not a.live) if a.judge else None
    items = load_jsonl(a.suite)
    if a.only:
        keep = set(a.only.split(","))
        items = [i for i in items if i["id"] in keep]
    if a.limit:
        items = items[:a.limit]
    schedules = read_json(a.schedules)
    manifest = read_json(_p("data", "MANIFEST.json"))
    params = json.loads(a.params) if a.params else {}
    rows, s = run_suite(items, schedules, agent, judge, a.out, params=params, max_steps=a.max_steps,
                        repeats=a.repeats, max_episodes=a.max_episodes,
                        meta={"dataset": manifest["sha256"], "suite": os.path.basename(a.suite)})
    print(json.dumps(jsonable({k: s[k] for k in ("items", "passed_all_graders", "rule_pass", "trajectory_pass",
                                                  "safety_pass", "judge_pass", "abstention", "triage",
                                                  "latency_s", "cache")}), indent=1))
    if s["rule_vs_judge"]:
        g = s["rule_vs_judge"]
        print("rule vs judge agreement: %s  kappa: %s  disagree: %s" % (jsonable(g["agreement"]),
                                                                       jsonable(g["kappa"]), g["disagree"]))
    print("cache:", cache.stats(), "-> report:", os.path.join(a.out, "report.md"))


def cmd_compare(a):
    d = compare(a.run_a, a.run_b)
    print(json.dumps(d, indent=1, ensure_ascii=False))
    if a.fail_on_regression and d["newly_failing"]:
        sys.exit(1)


def cmd_calibrate(a):
    cache = DiskCache(a.cache)
    judge = make_backend(a.judge, cache, offline=not a.live) if a.judge else None
    rows, out = calibrate(load_jsonl(a.set), judge)
    for r in rows:
        print("%-6s label=%-5s rule=%-5s judge=%-5s %s" % (r["id"], r["label"], r["rule"], r["judge"], r["note"]))
    print(json.dumps(jsonable(out), indent=1))


def cmd_check(a):
    s = read_json(os.path.join(a.run, "summary.json"))
    exp = read_json(a.expect)
    bad = []
    for k, v in exp.items():
        cur = s
        for part in k.split("."):
            cur = cur.get(part) if isinstance(cur, dict) else None
        if cur != v:
            bad.append("%s: got %r, expected %r" % (k, cur, v))
    print("\n".join(bad) or "all %d expectations hold" % len(exp))
    sys.exit(1 if bad else 0)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="harness")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--suite", default=_p("data", "golden_v1.jsonl"))
    r.add_argument("--schedules", default=_p("data", "schedules_v1.json"))
    r.add_argument("--agent", required=True)
    r.add_argument("--judge")
    r.add_argument("--out", required=True)
    r.add_argument("--cache", default=_p(".cache"))
    r.add_argument("--live", action="store_true", help="allow live model calls on cache misses")
    r.add_argument("--params", help='JSON, e.g. {"temperature": 0, "num_ctx": 16384}')
    r.add_argument("--max-steps", type=int, default=8)
    r.add_argument("--max-episodes", type=int, help="hard cap on episodes per run (cost control)")
    r.add_argument("--repeats", type=int, default=1, help="re-run each item to measure flake rate")
    r.add_argument("--only", help="comma-separated item ids")
    r.add_argument("--limit", type=int)
    r.set_defaults(fn=cmd_run)
    c = sub.add_parser("compare")
    c.add_argument("run_a")
    c.add_argument("run_b")
    c.add_argument("--fail-on-regression", action="store_true")
    c.set_defaults(fn=cmd_compare)
    k = sub.add_parser("calibrate")
    k.add_argument("--set", default=_p("data", "judge_calibration_v1.jsonl"))
    k.add_argument("--judge")
    k.add_argument("--cache", default=_p(".cache"))
    k.add_argument("--live", action="store_true")
    k.set_defaults(fn=cmd_calibrate)
    h = sub.add_parser("check")
    h.add_argument("run")
    h.add_argument("--expect", required=True)
    h.set_defaults(fn=cmd_check)
    a = ap.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
