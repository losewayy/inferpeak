import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from inferpeak.objective import forecast
from inferpeak.split import solve


def sample(policy="small", **kw):
    return dict(dict(policy=policy, generated_tokens=11, rounds=5, accepted=5,
                     wall_ms=85, decode_ms=70, steady_draft_ms=10,
                     steady_verify_ms=40), **kw)


def row(name, ms, kind="strict"):
    return dict(name=name, kind=kind, ms=ms, basis="synthetic test")


def pair(budget=7):
    def end(a, b):
        return dict(paths=[row("CPU", a), row("link", b), row("shared", 6, "calibrated")])
    return dict(budget_ms=budget, zero=end(10, 0), one=end(0, 10))


class ForecastTests(unittest.TestCase):
    def test_first_token_is_in_prefill(self):
        r = forecast(dict(target_tokens=21, samples=[sample()]))["policies"][0]
        self.assertEqual((10, 120, 135, 155), (r["expected_rounds"], r["decode_ms"],
                                               r["wall_ms"], r["linear_wall_ms"]))
        self.assertAlmostEqual(20e3 / 120, r["decode_tok_s"])
        self.assertIsNone(r["margin_ms_per_round"])

    def test_ranking_can_depend_on_residual(self):
        other = sample("wide", rounds=4, accepted=6, steady_verify_ms=55, wall_ms=81)
        r = forecast(dict(target_tokens=21, samples=[other, sample()]))
        self.assertEqual(["small"], r["fastest"])
        self.assertEqual(["wide"], r["linear_fastest"])
        a, b = r["policies"]
        self.assertEqual(1.1, a["margin_ms_per_round"])
        self.assertEqual(-11/8, b["margin_ms_per_round"])

    def test_identity_and_tie(self):
        r = forecast(dict(target_tokens=11, samples=[sample(), sample("other")]))
        self.assertEqual(["small", "other"], r["fastest"])
        self.assertEqual(85, r["policies"][0]["wall_ms"])
        self.assertEqual(0, r["policies"][0]["margin_ms_per_round"])

    def test_reject_mixed_lengths_incomplete_counts_and_doubled_wait(self):
        for bad in [sample(), sample("b", rounds=4), sample("b", accepted=True),
                    sample("b", generated_tokens=12, accepted=6), sample("b", rounds=0),
                    sample("b", steady_verify_ms=65), sample("b", steady_verify_ms=None),
                    sample("b", wall_ms=float("inf")), sample("b", decode_ms=88),
                    sample("b", pool_wait_ms=10)]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                forecast(dict(target_tokens=21, samples=[sample(), bad]))
        for target in (10, 0, True, 21.0):
            with self.assertRaises(ValueError):
                forecast(dict(target_tokens=target, samples=[sample()]))


class SplitTests(unittest.TestCase):
    def test_exact_budget_is_feasible_before_rate_rounding(self):
        # 2007 / 1000 * 1000 rounds up in binary floating point.
        end = dict(resources=[dict(name="wire", work=2007, rate_per_s=1000,
                                   kind="strict", basis="test")])
        case = dict(budget_ms=2007, zero=end, one=end)
        self.assertEqual([0, 1], solve(case)["strict"]["within_budget"])
        case["budget_ms"] = 2006.999999
        self.assertIsNone(solve(case)["strict"]["within_budget"])

    def test_intersection_plateau_and_budget(self):
        r = solve(pair())
        self.assertEqual([.5, .5], r["strict"]["minimizers"])
        self.assertEqual([.4, .6], r["conditional"]["minimizers"])
        self.assertEqual([.3, .7], r["conditional"]["within_budget"])
        self.assertEqual(5, r["strict"]["min_ms"])
        self.assertEqual(6, r["conditional"]["min_ms"])
        self.assertIsNone(solve(pair(4))["strict"]["within_budget"])
        self.assertIsNone(solve(pair(5))["conditional"]["within_budget"])

    def test_endpoint_resource_and_unknown(self):
        case = pair()
        for key, work in [("zero", 60), ("one", 0)]:
            case[key] = dict(resources=[dict(name="wire", work=work, rate_per_s=6000,
                                             kind="strict", basis="test")],
                             paths=[row("GPU", None if work else 1)])
        r = solve(case)
        self.assertEqual(["GPU"], r["unknown"])
        self.assertEqual([1, 1], r["strict"]["minimizers"])
        self.assertEqual([.3, 1], r["strict"]["within_budget"])
        case["zero"]["resources"][0]["rate_per_s"] = 3000
        with self.assertRaises(ValueError):
            solve(case)

    def test_unknown_is_not_free(self):
        case = pair()
        for key in ("zero", "one"):
            case[key]["paths"] = [row("GPU", None)]
        self.assertIsNone(solve(case)["strict"])
        case["one"]["paths"][0]["name"] = "other"
        with self.assertRaises(ValueError):
            solve(case)

    def test_constant_and_parallel(self):
        case = pair()
        case["zero"]["paths"] = [row("a", 4), row("b", 3)]
        case["one"]["paths"] = case["zero"]["paths"]
        self.assertEqual([0, 1], solve(case)["strict"]["minimizers"])

    def test_commands(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "case.json"
            for mod, case, expected in [("objective", dict(target_tokens=21, samples=[sample()]), forecast),
                                        ("split", pair(), solve)]:
                path.write_text(json.dumps(case), encoding="utf-8-sig")
                raw = subprocess.check_output([sys.executable, "-m", "inferpeak." + mod, str(path)])
                self.assertEqual(expected(case), json.loads(raw))
