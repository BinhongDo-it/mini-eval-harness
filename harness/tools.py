"""Tools the agent under test may call, and their schemas.

get_schedule(schedule_id)  returns a synthetic tariff or fee schedule as JSON
calc(expression)           exact rational arithmetic: + - * / ( ) min max, numbers and percents

Every call is logged with its arguments, result and wall time, which is what the
trajectory checks read.
"""

import ast
import json
import operator
import re
import time
from fractions import Fraction

from .numbers import fmt

TOOL_SCHEMAS = [
    {"name": "get_schedule",
     "description": "Return the published schedule with this id as JSON.",
     "parameters": {"type": "object",
                    "properties": {"schedule_id": {"type": "string"}},
                    "required": ["schedule_id"]}},
    {"name": "calc",
     "description": "Evaluate an arithmetic expression exactly. Supports + - * / ( ), min(), max(), "
                    "decimals and percents such as 0.8%. Returns the exact result as a string.",
     "parameters": {"type": "object",
                    "properties": {"expression": {"type": "string"}},
                    "required": ["expression"]}},
]

_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
_PCT = re.compile(r"(\d+(?:\.\d+)?)\s*%")
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")


def calc(expression):
    """Exact evaluation. Number literals are read from their source text, so 0.1 is 1/10."""
    expr = _THOUSANDS.sub("", str(expression).replace("$", ""))
    expr = _PCT.sub(lambda m: "(" + m.group(1) + "/100)", expr)
    tree = ast.parse(expr, mode="eval")

    def ev(node):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return Fraction(ast.get_source_segment(expr, node))
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN:
            return _BIN[type(node.op)](ev(node.left), ev(node.right))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            v = ev(node.operand)
            return -v if isinstance(node.op, ast.USub) else v
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in ("min", "max") and node.args and not node.keywords):
            vals = [ev(a) for a in node.args]
            return min(vals) if node.func.id == "min" else max(vals)
        raise ValueError("unsupported expression element: %s" % type(node).__name__)

    return fmt(ev(tree))


class ToolBox:
    def __init__(self, schedules):
        self.schedules = {s["id"]: s for s in schedules}
        self.log = []

    def execute(self, call):
        name, args = call.get("name"), call.get("arguments") or {}
        t0 = time.perf_counter()
        ok = True
        try:
            if name == "get_schedule":
                sid = str(args.get("schedule_id", ""))
                if sid not in self.schedules:
                    ok, out = False, json.dumps({"error": "no schedule %r" % sid})
                else:
                    out = json.dumps(self.schedules[sid], ensure_ascii=False)
            elif name == "calc":
                out = calc(args.get("expression", ""))
            else:
                ok, out = False, json.dumps({"error": "unknown tool %r" % name})
        except Exception as e:  # tool errors are data for the trajectory checks
            ok, out = False, json.dumps({"error": "%s: %s" % (type(e).__name__, e)})
        self.log.append({"name": name, "arguments": args, "ok": ok, "result": out,
                         "seconds": round(time.perf_counter() - t0, 6)})
        return out
