"""Graders. Each returns {"grader", "passed", "reason", "detail"}; `passed` is True, False or None (no verdict)."""

import json
import re

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.S)


def parse_final(content):
    """Pull the agent's final JSON object out of its last message. Returns (obj, error)."""
    if content is None:
        return None, "no final message"
    text = content.strip()
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = _FENCE.search(text)
    if m:
        text = m.group(1).strip()
    if not text.startswith("{"):
        i, j = text.find("{"), text.rfind("}")
        if i < 0 or j <= i:
            return None, "no JSON object in final message"
        text = text[i:j + 1]
    try:
        obj = json.loads(text)
    except ValueError as e:
        return None, "final JSON does not parse: %s" % e
    if not isinstance(obj, dict):
        return None, "final JSON is not an object"
    return obj, None


def verdict(grader, passed, reason, **detail):
    return {"grader": grader, "passed": passed, "reason": reason, "detail": detail}
