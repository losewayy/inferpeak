"""Compare speculative policies for one matched request. Times are in ms."""

import argparse
import json
from pathlib import Path

from .bounds import _number


def _count(value, name, *, positive=False):
    if type(value) is not int:
        raise ValueError(f"{name}: expected an integer")
    return _number(value, name, positive=positive)


def _project(sample, target):
    required = {"policy", "generated_tokens", "accepted", "rounds", "wall_ms",
                "decode_ms", "steady_draft_ms", "steady_verify_ms"}
    if not isinstance(sample, dict) or set(sample) != required:
        raise ValueError(f"expected sample fields {sorted(required)}")
    label = sample["policy"]
    if not isinstance(label, str) or not label.strip():
        raise ValueError("empty policy")
    n = _count(sample["generated_tokens"], "generated_tokens", positive=True)
    rounds = _count(sample["rounds"], "rounds", positive=True)
    accepted = _count(sample["accepted"], "accepted")
    # One target token plus accepted proposals per completed round, after TTFT.
    if rounds + accepted != n - 1 or target < n:
        raise ValueError("need complete round accounting and target >= observed length")
    decode = _number(sample["decode_ms"], "decode_ms", positive=True)
    wall = _number(sample["wall_ms"], "wall_ms", positive=True)
    draft = _number(sample["steady_draft_ms"], "steady_draft_ms")
    verify = _number(sample["steady_verify_ms"], "steady_verify_ms", positive=True)
    steady = draft + verify
    if not steady <= decode <= wall:
        raise ValueError("expected draft + verify <= decode <= wall; check timing scopes")

    # Fractional expected rounds; no rounding a mean into a concrete trajectory.
    produced = (n - 1) / rounds
    expected = (target - 1) / produced
    scale = (target - 1) / (n - 1)
    residual = decode - steady
    projected = _number(steady * scale + residual, "projected decode")
    return dict(policy=label, tokens_per_round=produced, expected_rounds=expected,
                fixed_http_ms=wall - decode, residual_ms=residual,
                draft_ms=draft * scale, verify_ms=verify * scale,
                decode_ms=projected, wall_ms=_number(wall - decode + projected, "wall"),
                linear_wall_ms=_number(wall - decode + decode * scale, "linear wall"),
                decode_tok_s=_number((target - 1) * 1000 / projected, "decode speed"))


def forecast(case):
    """Predict HTTP latency at fixed input and output budget under two residual models."""
    if not isinstance(case, dict) or set(case) != {"target_tokens", "samples"}:
        raise ValueError("expected target_tokens and samples")
    target = _count(case["target_tokens"], "target_tokens", positive=True)
    samples = case["samples"]
    if not isinstance(samples, list) or not samples:
        raise ValueError("expected at least one sample")
    rows = [_project(s, target) for s in samples]
    if len({r["policy"] for r in rows}) != len(rows):
        raise ValueError("duplicate policy")
    if len({s["generated_tokens"] for s in samples}) != 1:
        raise ValueError("compare equal calibration lengths")
    rows.sort(key=lambda r: r["wall_ms"])
    best = rows[0]["wall_ms"]
    linear = min(r["linear_wall_ms"] for r in rows)
    for r in rows:
        # How much extra serial time per round can this plan afford before
        # losing to its best competitor? Negative means a required saving.
        rival = min((q["wall_ms"] for q in rows if q is not r), default=None)
        r["margin_ms_per_round"] = ((rival - r["wall_ms"]) / r["expected_rounds"]
                                    if rival is not None else None)
    return dict(target_tokens=target, policies=rows,
                fastest=[r["policy"] for r in rows if r["wall_ms"] == best],
                linear_fastest=[r["policy"] for r in rows if r["linear_wall_ms"] == linear])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", type=Path)
    args = parser.parse_args()
    try:
        report = forecast(json.loads(args.case.read_text(encoding="utf-8-sig")))
        print(json.dumps(report, indent=2, allow_nan=False))
    except (ValueError, OSError, OverflowError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
