"""Regressions for activation drift."""

import json
import math
import unittest
from decimal import Decimal, localcontext
from pathlib import Path

from buffershiftlens import analyze

ROOT = Path(__file__).resolve().parents[1] / "examples"


def example(name="activation_drift"):
    return json.loads((ROOT / (name + ".json")).read_text(encoding="utf-8"))


class ActivationDriftTests(unittest.TestCase):
    def test_published_report_and_input_stability(self):
        data = example()
        self.assertEqual(analyze(data, ROOT), example("activation_drift.report"))
        self.assertEqual(data, example())

    def test_peak_matches_explicit_forward_pass(self):
        data = example()
        item = analyze(data, ROOT)["details"]["layers"][0]["channels"][0]
        differences = [abs((x - 1) / 1 - x / 2) for x in range(-4, 5)]
        self.assertEqual(item["peak_shift"], max(differences))
        self.assertFalse(item["pass"])
        del data["output_check"]
        self.assertTrue(analyze(data, ROOT)["ok"])

    def test_inclusive_bound_and_zero_radius(self):
        for radius, limit in [(0, 1), (2, 3)]:
            self.assertTrue(
                analyze(dict(example(), output_check={"radius": radius, "max_shift": limit}), ROOT)[
                    "ok"
                ]
            )

    def test_channel_still_has_to_meet_buffer_limits(self):
        data = example()
        data.update(mean_limit=0, output_check={"radius": 0, "max_shift": 1})
        self.assertFalse(analyze(data, ROOT)["ok"])

    def test_invalid_policies_and_unrepresentable_values(self):
        for rule in [False, {}, {"radius": True, "max_shift": 1}, {"radius": -1, "max_shift": 0}]:
            with self.assertRaises(ValueError):
                analyze(dict(example(), output_check=rule), ROOT)
        data = example()
        data["reference"]["stem"]["var"] = [1e308]
        with self.assertRaises(ValueError):
            analyze(dict(data, epsilon=1e308), ROOT)

    def test_adjacent_variances_exceed_zero_shift_in_both_directions(self):
        high = math.nextafter(1.0, math.inf)
        for left, right in [(high, 1.0), (1.0, high)]:
            with self.subTest(left=left):
                data = {
                    "reference": {"x": {"mean": [0], "var": [left]}},
                    "current": {"x": {"mean": [0], "var": [right]}},
                    "epsilon": 1e-18,
                    "mean_limit": 0,
                    "ratio_limit": 2,
                    "output_check": {"radius": 3, "max_shift": 0},
                }
                with localcontext() as ctx:
                    ctx.prec = 60
                    eps = Decimal.from_float(data["epsilon"])
                    ratio = (Decimal(left) + eps) / (Decimal(right) + eps)
                    peak = float(3 * abs(ratio.sqrt() - 1))
                result = analyze(data, ROOT)
                item = result["details"]["layers"][0]["channels"][0]
                self.assertTrue(math.isclose(item["peak_shift"], peak, rel_tol=1e-14))
                self.assertFalse(result["ok"])

    def test_large_buffers_keep_finite_standardized_differences(self):
        data = {
            "reference": {"x": {"mean": [1e308, 0], "var": [1e308, 1.69e308]}},
            "current": {"x": {"mean": [-1e308, 0], "var": [1e308, 1e308]}},
            "epsilon": 1,
            "mean_limit": 2e155,
            "ratio_limit": 2,
            "output_check": {"radius": 2, "max_shift": 2e155},
        }
        result = analyze(data, ROOT)
        first, second = result["details"]["layers"][0]["channels"]
        self.assertTrue(result["ok"])
        self.assertTrue(math.isclose(first["peak_shift"], 2e154))
        self.assertAlmostEqual(second["peak_shift"], 0.6)

    def test_shared_epsilon_does_not_erase_the_variance_delta(self):
        data = example()
        data["reference"]["stem"] = {"mean": [0], "var": [1e-20]}
        data["current"]["stem"] = {"mean": [0], "var": [0]}
        data["output_check"] = {"radius": 2, "max_shift": 0}
        channel = analyze(data, ROOT)["details"]["layers"][0]["channels"][0]
        self.assertTrue(math.isclose(channel["peak_shift"], 1e-20))
        self.assertFalse(channel["output_pass"])
