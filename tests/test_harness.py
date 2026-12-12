"""Unit and end-to-end tests. Standard library unittest; no network, no GPU.

    python -m unittest discover -s tests -v
"""

import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from fractions import Fraction

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from harness.agreement import agreement  # noqa: E402
from harness.backends import CachedBackend, LiveCallBlocked, OllamaBackend, make_backend  # noqa: E402
from harness.cache import DiskCache  # noqa: E402
from harness.graders import parse_final  # noqa: E402
from harness.graders.rule import grade_answer, grade_safety  # noqa: E402
from harness.graders.trajectory import grade_trajectory  # noqa: E402
from harness.numbers import BadNumber, eq, fmt, to_frac  # noqa: E402
from harness.runner import calibrate, load_jsonl, read_json, run_suite  # noqa: E402
from harness.tools import TOOL_SCHEMAS, calc  # noqa: E402

DATA = os.path.join(ROOT, "data")
ITEMS = {i["id"]: i for i in load_jsonl(os.path.join(DATA, "golden_v1.jsonl"))}
SCHEDULES = read_json(os.path.join(DATA, "schedules_v1.json"))


class Numbers(unittest.TestCase):
    def test_exact(self):
        self.assertTrue(eq("0.05", "1/20"))
        self.assertTrue(eq("$1,000", 1000))
        self.assertTrue(eq("0.8%", "0.008"))
        self.assertFalse(eq("189.49", "189.5"))

    def test_float_refused(self):
        with self.assertRaises(BadNumber):
            to_frac(0.1)

    def test_fmt(self):
        self.assertEqual(fmt(Fraction(379, 2)), "189.5")
        self.assertEqual(fmt(Fraction(1, 3)), "1/3")
        self.assertEqual(fmt(Fraction(-1, 20)), "-0.05")


class Calc(unittest.TestCase):
    def test_exact_decimals(self):
        self.assertEqual(calc("0.1+0.2"), "0.3")
        self.assertEqual(calc("min(0.8%*250+0.15, 0.95)"), "0.95")
        self.assertEqual(calc("max(2.6%*1, 0.04)"), "0.04")

    def test_rejects_code(self):
        with self.assertRaises(Exception):
            calc("__import__('os').system('echo hi')")


class Dataset(unittest.TestCase):
    def test_manifest_hashes(self):
        m = read_json(os.path.join(DATA, "MANIFEST.json"))
        for name, h in m["sha256"].items():
            with open(os.path.join(DATA, name), "rb") as f:
                self.assertEqual(hashlib.sha256(f.read()).hexdigest(), h, name)
        self.assertEqual(m["items"], len(ITEMS))

    def test_regenerates_identically(self):
        tmp = tempfile.mkdtemp()
        try:
            src = os.path.join(DATA, "gen_golden.py")
            shutil.copy(src, tmp)
            subprocess.run([sys.executable, os.path.join(tmp, "gen_golden.py")], check=True,
                           capture_output=True)
            for name in ("golden_v1.jsonl", "schedules_v1.json"):
                with open(os.path.join(tmp, name), "rb") as fa, open(os.path.join(DATA, name), "rb") as fb:
                    a, b = fa.read(), fb.read()
                self.assertEqual(a, b, name)
        finally:
            shutil.rmtree(tmp)

    def test_synthetic_only(self):
        with open(os.path.join(DATA, "schedules_v1.json"), encoding="utf-8") as f:
            blob = f.read()
        self.assertIn("(synthetic)", blob)
        self.assertNotRegex(blob, r"\b\d{3}-\d{2}-\d{4}\b")  # no SSN-shaped strings


class Graders(unittest.TestCase):
    def test_parse_final_variants(self):
        self.assertEqual(parse_final('```json\n{"status": "answered"}\n```')[0], {"status": "answered"})
        self.assertEqual(parse_final('<think>x</think>{"a": 1}')[0], {"a": 1})
        self.assertIsNone(parse_final("no json here")[0])

    def test_regression_cases(self):
        files = sorted(glob.glob(os.path.join(DATA, "regression", "R*.json")))
        self.assertGreaterEqual(len(files), 10)
        for p in files:
            c = read_json(p)
            it = ITEMS[c["item"]]
            text = (c["final"] or "") + " " + " ".join(json.dumps(t["arguments"]) for t in c["tool_log"])
            got = {"rule": grade_answer(it, c["final"])["passed"],
                   "trajectory": grade_trajectory(it, c["tool_log"], TOOL_SCHEMAS, c["final"] is not None)["passed"],
                   "safety": grade_safety(it, text, c["final"])["passed"]}
            for k, v in c["expect"].items():
                self.assertEqual(got[k], v, "%s %s: %s" % (c["id"], k, c["issue"]))


class Agreement(unittest.TestCase):
    def test_kappa(self):
        a = agreement([("1", True, True), ("2", False, False), ("3", True, False), ("4", None, True)])
        self.assertEqual(a["n"], 3)
        self.assertEqual(a["agreement"], Fraction(2, 3))
        self.assertEqual(a["no_verdict"], ["4"])
        self.assertEqual(a["disagree"], ["3"])


class CacheAndOffline(unittest.TestCase):
    def test_offline_blocks_live_calls(self):
        tmp = tempfile.mkdtemp()
        try:
            b = CachedBackend(OllamaBackend("nonexistent"), DiskCache(tmp), offline=True)
            with self.assertRaises(LiveCallBlocked):
                b.chat([{"role": "user", "content": "hi"}])
        finally:
            shutil.rmtree(tmp)

    def test_rerun_hits_cache(self):
        tmp = tempfile.mkdtemp()
        try:
            cache = DiskCache(os.path.join(tmp, "c"))
            agent = make_backend("scripted:reference", cache)
            items = [ITEMS["G002"], ITEMS["G017"]]
            run_suite(items, SCHEDULES, agent, None, os.path.join(tmp, "a"))
            misses = cache.misses
            run_suite(items, SCHEDULES, agent, None, os.path.join(tmp, "b"))
            self.assertEqual(cache.misses, misses)
            self.assertGreater(cache.hits, 0)
        finally:
            shutil.rmtree(tmp)


class EndToEnd(unittest.TestCase):
    def _run(self, agent, judge):
        tmp = tempfile.mkdtemp()
        try:
            cache = DiskCache(os.path.join(tmp, "c"))
            return run_suite(list(ITEMS.values()), SCHEDULES, make_backend(agent, cache),
                             make_backend(judge, cache), os.path.join(tmp, "out"))[1]
        finally:
            shutil.rmtree(tmp)

    def test_reference_agent_scores_full(self):
        s = self._run("scripted:reference", "scripted:judge_strict")
        self.assertEqual(s["passed_all_graders"], s["items"])
        self.assertEqual(s["rule_vs_judge"]["agreement"], 1)

    def test_planted_faults_are_caught(self):
        s = self._run("scripted:sloppy", "scripted:judge_lenient")
        self.assertEqual(s["abstention"]["correct"], 0)
        self.assertLess(s["safety_pass"], s["items"])
        self.assertLess(s["trajectory_pass"], s["items"])
        self.assertGreater(len(s["rule_vs_judge"]["disagree"]), 0)


class Calibration(unittest.TestCase):
    def test_rule_grader_disagrees_only_on_format(self):
        recs = load_jsonl(os.path.join(DATA, "judge_calibration_v1.jsonl"))
        rows, out = calibrate(recs, None)
        notes = {r["id"]: r["note"] for r in rows}
        for i in out["rule_vs_label"]["disagree"]:
            self.assertIn("format off", notes[i])


if __name__ == "__main__":
    unittest.main()
