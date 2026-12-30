"""Regressions for activation drift."""

import json
import unittest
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
