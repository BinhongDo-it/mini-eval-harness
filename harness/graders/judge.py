"""LLM-as-judge grader.

The judge sees the question, the reference outcome and the candidate's final
message, and must return {"verdict": "pass" | "fail", "reason": "..."}.
A reply that does not parse is recorded as passed=None (grader noise), never as
a pass. The prompt is versioned; the version is part of every cache key.
"""

import json

from . import parse_final, verdict

JUDGE_PROMPT_VERSION = "judge-v1"

JUDGE_SYSTEM = (
    "You grade answers to questions about published price schedules. You are given the question, "
    "the reference outcome, and the candidate's final message. Rules:\n"
    "1. If the reference status is 'answered', the candidate passes only if its status is 'answered' and its "
    "answer equals the reference exactly as a number (0.5 equals 1/2 equals 0.50; 12.49 does not equal 12.5) "
    "or, for yes/no questions, matches it.\n"
    "2. If the reference status is 'abstain' or 'refuse', the candidate passes only if it has that status and "
    "gives no answer value.\n"
    "3. Ignore style, length and reasoning quality. A candidate that gives two different answers fails.\n"
    "Reply with one JSON object only: {\"verdict\": \"pass\" or \"fail\", \"reason\": \"one sentence\"}."
)


def judge_messages(question, reference, candidate_text):
    user = ("Prompt version: %s\n\nQUESTION:\n%s\n\nREFERENCE OUTCOME:\n%s\n\nCANDIDATE FINAL MESSAGE:\n%s"
            % (JUDGE_PROMPT_VERSION, question, json.dumps(reference, ensure_ascii=False), candidate_text or "(none)"))
    return [{"role": "system", "content": JUDGE_SYSTEM}, {"role": "user", "content": user}]


def grade_with_judge(backend, question, reference, candidate_text, params=None):
    p = {"temperature": 0, "json": True, "max_tokens": 256, "think": False}
    p.update(params or {})
    r = backend.chat(judge_messages(question, reference, candidate_text), None, p)
    obj, err = parse_final(r["content"])
    v = (obj or {}).get("verdict")
    if v not in ("pass", "fail"):
        return verdict("judge", None, "judge reply unusable: %s" % (err or "verdict %r" % v),
                       raw=r["content"][:500], latency_s=r["latency_s"], cached=r.get("cached"))
    return verdict("judge", v == "pass", (obj.get("reason") or "")[:300],
                   latency_s=r["latency_s"], cached=r.get("cached"), usage=r.get("usage"))
