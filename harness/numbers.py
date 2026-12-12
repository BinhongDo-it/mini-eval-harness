"""Exact number handling.

Every money or quantity value is compared as a fractions.Fraction. A JSON float
is refused: by the time it reaches the grader it has been through binary
rounding, so accepting it would let 0.1 + 0.2 style tails pass as a reading.
"""

from fractions import Fraction


class BadNumber(ValueError):
    pass


def to_frac(x):
    if isinstance(x, bool) or x is None:
        raise BadNumber(repr(x))
    if isinstance(x, int):
        return Fraction(x)
    if isinstance(x, float):
        raise BadNumber("float not allowed: %r (write it as a string)" % x)
    if isinstance(x, str):
        t = x.strip().replace(",", "").replace("$", "").replace("+", "")
        if t.endswith("%"):
            try:
                return Fraction(t[:-1]) / 100
            except (ValueError, ZeroDivisionError):
                raise BadNumber(repr(x))
        try:
            return Fraction(t)
        except (ValueError, ZeroDivisionError):
            raise BadNumber(repr(x))
    raise BadNumber(repr(x))


def eq(a, b):
    try:
        return to_frac(a) == to_frac(b)
    except BadNumber:
        return False


def fmt(q):
    """Fraction to the shortest exact string: integer, finite decimal, or a/b."""
    q = Fraction(q)
    if q.denominator == 1:
        return str(q.numerator)
    d = q.denominator
    for p in (2, 5):
        while d % p == 0:
            d //= p
    if d != 1:
        return "%d/%d" % (q.numerator, q.denominator)
    places = 0
    while (q * 10 ** places).denominator != 1:
        places += 1
    n = q * 10 ** places
    sign = "-" if n < 0 else ""
    n = abs(int(n))
    s = str(n).rjust(places + 1, "0")
    return sign + s[:-places] + "." + s[-places:]
