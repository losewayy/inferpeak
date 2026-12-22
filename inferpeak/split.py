"""Minimize a fixed-work resource bound over one continuous allocation fraction."""

import argparse
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path

from .bounds import analyze


def _milliseconds(row):
    # Convert the inputs before division so an exact budget match stays feasible.
    if "work" in row:
        return Fraction(str(row["work"])) * 1000 / Fraction(str(row["rate_per_s"]))
    return Fraction(str(row["ms"]))


def _interval(lines, budget):
    lo, hi = Fraction(0), Fraction(1)
    for a, slope in lines.values():
        if slope > 0:
            hi = min(hi, (budget - a) / slope)
        elif slope < 0:
            lo = max(lo, (budget - a) / slope)
        elif a > budget:
            return None
    return [float(lo), float(hi)] if lo <= hi else None


def _solve(lines, budget):
    if not lines:
        return None
    # A convex piecewise-linear maximum attains its minimum at an endpoint
    # or intersection. Rational arithmetic retains ties at the intersections.
    points = {Fraction(0), Fraction(1)}
    for (a, b), (c, d) in combinations(lines.values(), 2):
        if b != d:
            x = (c - a) / (b - d)
            if 0 < x < 1:
                points.add(x)

    def cost(x):
        return max(a + b * x for a, b in lines.values())

    best = min(cost(x) for x in points)
    return dict(min_ms=float(best), minimizers=_interval(lines, best),
                within_budget=_interval(lines, budget),
                at_zero_ms=float(cost(0)), at_one_ms=float(cost(1)))


def solve(case):
    """Interpolate each constraint separately. Never interpolate observed wall times."""
    if not isinstance(case, dict) or set(case) != {"budget_ms", "zero", "one"}:
        raise ValueError("expected budget_ms and two endpoints: zero and one")
    ends = []
    for key in ("zero", "one"):
        end = case[key]
        if not isinstance(end, dict) or set(end) - {"paths", "resources"}:
            raise ValueError("expected constraints at each endpoint")
        rows = analyze(dict(end, wall_ms=case["budget_ms"]))["terms"]
        ends.append({r["name"]: r for r in rows})
    left, right = ends
    if left.keys() != right.keys() or not left:
        raise ValueError("expected matching, nonempty sets of constraints")
    strict, combined, unknown = {}, {}, []
    for name, row in left.items():
        other = right[name]
        if (row["kind"] != other["kind"] or row.get("rate_per_s") != other.get("rate_per_s")
                or ("work" in row) != ("work" in other)):
            raise ValueError(f"{name}: inconsistent kind, source or rate")
        if row["ms"] is None or other["ms"] is None:
            unknown.append(name)
            continue
        a, c = _milliseconds(row), _milliseconds(other)
        combined[name] = (a, c - a)
        if row["kind"] == "strict":
            strict[name] = combined[name]
    budget = Fraction(str(case["budget_ms"]))
    return dict(strict=_solve(strict, budget), conditional=_solve(combined, budget),
                unknown=unknown)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    args = parser.parse_args()
    try:
        result = solve(json.loads(args.case.read_text(encoding="utf-8-sig")))
        print(json.dumps(result, indent=2, allow_nan=False))
    except (OSError, ValueError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
