"""Agreement between two graders (or a grader and human labels).

Reports raw agreement, Cohen's kappa, the 2x2 table, how many pairs had no
verdict on one side (grader noise), and the ids that disagree.
"""

from fractions import Fraction


def agreement(pairs):
    """pairs: list of (id, a, b) with a, b in {True, False, None}."""
    usable = [(i, a, b) for i, a, b in pairs if a is not None and b is not None]
    noise = [i for i, a, b in pairs if a is None or b is None]
    n = len(usable)
    t = {(x, y): 0 for x in (True, False) for y in (True, False)}
    for _, a, b in usable:
        t[(a, b)] += 1
    if n == 0:
        return {"n": 0, "agreement": None, "kappa": None, "table": {}, "no_verdict": noise, "disagree": []}
    po = Fraction(t[(True, True)] + t[(False, False)], n)
    pa = Fraction(t[(True, True)] + t[(True, False)], n)
    pb = Fraction(t[(True, True)] + t[(False, True)], n)
    pe = pa * pb + (1 - pa) * (1 - pb)
    kappa = None if pe == 1 else (po - pe) / (1 - pe)
    return {"n": n, "agreement": po, "kappa": kappa,
            "table": {"both_pass": t[(True, True)], "a_pass_b_fail": t[(True, False)],
                      "a_fail_b_pass": t[(False, True)], "both_fail": t[(False, False)]},
            "no_verdict": noise,
            "disagree": [i for i, a, b in usable if a != b]}
