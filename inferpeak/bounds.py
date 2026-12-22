"""Lower bounds for one fixed workload. Only like-for-like terms share a scope."""

import argparse
import json
import math
from pathlib import Path


def _number(value, label, *, positive=False):
    if (type(value) not in (int, float) or not math.isfinite(value)
            or value < 0 or (positive and value == 0)):
        raise ValueError(f"{label}: expected a finite {'positive' if positive else 'non-negative'} number")
    return value


def _term(row, group):
    keys = {"work", "rate_per_s"} if group == "resources" else {"ms"}
    if not isinstance(row, dict) or set(row) != keys | {"name", "basis", "kind"}:
        raise ValueError(f"{group}: expected name, basis, kind and {sorted(keys)}")
    for field in ("name", "basis"):
        if not isinstance(row[field], str) or not row[field].strip():
            raise ValueError(f"{field}: expected non-empty text")
    if row["kind"] not in ("strict", "calibrated"):
        raise ValueError(f"{row['name']}: expected strict or calibrated")
    for key in keys:
        if row[key] is not None:
            _number(row[key], key, positive=key == "rate_per_s")
    if group == "paths":
        return dict(row)
    ms = None
    if row["work"] is not None and row["rate_per_s"] is not None:
        ms = _number(row["work"] / row["rate_per_s"] * 1000, "computed ms")
    return dict(row, ms=ms)


def analyze(case):
    """Take the maximum across possibly overlapping resource and path bounds.

    The caller must justify mandatory work and rate ceilings for strict terms.
    A calibrated term is a scenario estimate and can exceed observed wall time.
    """
    if not isinstance(case, dict) or set(case) - {"wall_ms", "resources", "paths"}:
        raise ValueError("expected one workload with wall_ms and optional resources, paths")
    wall = _number(case.get("wall_ms"), "wall_ms", positive=True)
    terms = []
    names = set()
    for group in ("resources", "paths"):
        rows = case.get(group, [])
        if not isinstance(rows, list):
            raise ValueError(f"{group}: expected a list")
        for row in rows:
            term = _term(row, group)
            if term["name"] in names:
                raise ValueError(f"duplicate constraint: {term['name']}")
            names.add(term["name"])
            terms.append(term)

    known = [t for t in terms if t["ms"] is not None]
    report = dict(wall_ms=wall, terms=terms,
                  unknown=[t["name"] for t in terms if t["ms"] is None],
                  exceeds_wall=[t["name"] for t in known if t["ms"] > wall])
    for scope in ("strict", "conditional"):
        items = [t for t in known if scope == "conditional" or t["kind"] == "strict"]
        bound = max((t["ms"] for t in items), default=None)
        report[scope + "_ms"] = bound
        report[scope + "_limiters"] = [t["name"] for t in items if t["ms"] == bound]
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("workload", type=Path, help="JSON file for a single measured workload")
    args = parser.parse_args()
    try:
        report = analyze(json.loads(args.workload.read_text(encoding="utf-8-sig")))
    except (ValueError, OSError, OverflowError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
