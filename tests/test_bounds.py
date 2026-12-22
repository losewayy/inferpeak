import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from inferpeak.bounds import analyze


def transfer(work=60_000_000, rate=10e9, kind="calibrated"):
    return dict(name="H2D", work=work, rate_per_s=rate, kind=kind, basis="test bus")


def path(ms):
    return dict(name="chain", ms=ms, kind="strict", basis="serial dependencies")


class BoundTests(unittest.TestCase):
    def test_overlap_and_ties(self):
        r = analyze(dict(wall_ms=10, resources=[transfer()], paths=[path(4)]))
        self.assertEqual((4, 6), (r["strict_ms"], r["conditional_ms"]))
        self.assertEqual(["H2D"], r["conditional_limiters"])
        r = analyze(dict(wall_ms=10, resources=[transfer(kind="strict")], paths=[path(6)]))
        self.assertEqual(["H2D", "chain"], r["strict_limiters"])

    def test_unknown_is_distinct_from_zero(self):
        r = analyze(dict(wall_ms=3, resources=[transfer(rate=None)], paths=[path(None)]))
        self.assertIsNone(r["conditional_ms"])
        self.assertEqual(["H2D", "chain"], r["unknown"])
        r = analyze(dict(wall_ms=3, resources=[transfer(work=0)]))
        self.assertEqual(0, r["conditional_ms"])
        self.assertIsNone(r["strict_ms"])

    def test_contradictions_are_visible(self):
        r = analyze(dict(wall_ms=3, resources=[transfer()], paths=[path(4)]))
        self.assertEqual(["H2D", "chain"], r["exceeds_wall"])
        self.assertEqual(6, r["conditional_ms"])

    def test_bad_input(self):
        for bad in [transfer(rate=0), transfer(work=-1), transfer(rate=float("inf")),
                    transfer(work=True), transfer(kind="approx"), dict(transfer(), basis=" ")]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                analyze(dict(wall_ms=10, resources=[bad]))
        for bad in [dict(wall_ms=0), dict(wall_ms=10, resource=[]),
                    dict(wall_ms=10, paths=[path(1), path(2)])]:
            with self.assertRaises(ValueError):
                analyze(bad)

    def test_cli(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder) / "case.json"
            case = dict(wall_ms=8, resources=[transfer()])
            source.write_text(json.dumps(case), encoding="utf-8-sig")
            output = subprocess.check_output([sys.executable, "-m", "inferpeak.bounds", str(source)])
            self.assertEqual(analyze(case), json.loads(output))
