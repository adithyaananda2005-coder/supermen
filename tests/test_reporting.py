
"""Unit testing untuk intake, recommendation, dan report."""

import json
import unittest
from pathlib import Path
from copy import deepcopy

from nodes.intake import intake_node
from nodes.recommendation import recommendation_node
from nodes.report import report_node


ROOT = Path(__file__).resolve().parents[1]


def load_patient(filename="patient_valid.json"):
    path = ROOT / "examples" / filename
    return json.loads(path.read_text(encoding="utf-8"))


class TestIntake(unittest.TestCase):

    def setUp(self):
        self.patient = load_patient()

    def test_valid_input(self):
        result = intake_node(self.patient)
        self.assertTrue(result["is_valid"])

    def test_one_missing_field(self):
        del self.patient["raw_input"]["platelets"]
        result = intake_node(self.patient)
        self.assertTrue(result["is_valid"])

    def test_two_missing_fields(self):
        patient = load_patient("patient_imputed.json")
        result = intake_node(patient)

        self.assertTrue(result["is_valid"])
        self.assertIn(
            "platelets",
            " ".join(result["validation_notes"])
        )
        self.assertIn(
            "serum_sodium",
            " ".join(result["validation_notes"])
        )

    def test_too_many_missing_fields(self):
        for field in ("age", "platelets", "serum_sodium"):
            self.patient["raw_input"][field] = None

        result = intake_node(self.patient)

        self.assertFalse(result["is_valid"])
        self.assertEqual(result["risk_category"], "REVIEW")
        self.assertIsNone(result["probability_rf"])
        self.assertEqual(result["imputed_fields"], [])

    def test_invalid_numeric_range(self):
        cases = [
            ("age", -10),
            ("ejection_fraction", 150),
            ("serum_creatinine", -1),
            ("serum_sodium", 200),
            ("creatinine_phosphokinase", -5),
            ("platelets", 0),
        ]

        for field, value in cases:
            with self.subTest(field=field, value=value):
                patient = deepcopy(self.patient)
                patient["raw_input"][field] = value

                result = intake_node(patient)

                self.assertFalse(result["is_valid"])
                self.assertEqual(
                    result["risk_category"], "REVIEW"
                )

    def test_invalid_binary_value(self):
        self.patient["raw_input"]["diabetes"] = 2
        result = intake_node(self.patient)

        self.assertFalse(result["is_valid"])

    def test_non_numeric_value(self):
        self.patient["raw_input"]["age"] = "abc"
        result = intake_node(self.patient)

        self.assertFalse(result["is_valid"])

    def test_non_finite_values(self):
        for value in (
            float("nan"),
            float("inf"),
            float("-inf"),
            "NaN",
            "Infinity",
        ):
            with self.subTest(value=value):
                patient = deepcopy(self.patient)
                patient["raw_input"]["age"] = value

                result = intake_node(patient)
                self.assertFalse(result["is_valid"])

    def test_numeric_string(self):
        self.patient["raw_input"]["age"] = "60"
        result = intake_node(self.patient)

        self.assertTrue(result["is_valid"])

    def test_empty_string(self):
        self.patient["raw_input"]["age"] = " "
        result = intake_node(self.patient)

        self.assertTrue(result["is_valid"])

    def test_invalid_raw_input(self):
        result = intake_node({"raw_input": None})

        self.assertFalse(result["is_valid"])
        self.assertEqual(result["risk_category"], "REVIEW")

    def test_input_not_modified(self):
        original = deepcopy(self.patient)
        intake_node(self.patient)

        self.assertEqual(self.patient, original)


class TestRecommendation(unittest.TestCase):

    def test_all_categories(self):
        expected = {
            "LOW": "tidak menjamin",
            "HIGH": "Prioritaskan",
            "UNCERTAIN": "peninjauan lebih lanjut",
            "REVIEW": "Prediksi belum dilakukan",
        }

        for category, text in expected.items():
            with self.subTest(category=category):
                result = recommendation_node({
                    "risk_category": category
                })

                self.assertIn(
                    text, result["recommendation"]
                )

    def test_unknown_category(self):
        with self.assertRaises(ValueError):
            recommendation_node({
                "risk_category": "UNKNOWN"
            })


class TestReport(unittest.TestCase):

    def create_state(self, category, probability):
        # State simulasi, bukan hasil model Random Forest.
        state = {
            "patient_id": "SIM-TEST",
            "is_valid": category != "REVIEW",
            "validation_notes": ["Data pengujian."],
            "imputed_fields": [],
            "probability_rf": probability,
            "risk_category": category,
        }

        state.update(recommendation_node(state))
        return state

    def test_report_all_categories(self):
        cases = [
            ("LOW", 0.20, "20.00%"),
            ("HIGH", 0.75, "75.00%"),
            ("UNCERTAIN", 0.45, "45.00%"),
            ("REVIEW", None, "Tidak dihitung"),
        ]

        for category, probability, expected in cases:
            with self.subTest(category=category):
                state = self.create_state(
                    category, probability
                )
                report = report_node(state)["report"]

                self.assertIn("SIM-TEST", report)
                self.assertIn(category, report)
                self.assertIn(expected, report)
                self.assertIn("simulasi akademik", report)

    def test_report_imputed_fields(self):
        state = self.create_state("HIGH", 0.75)
        state["imputed_fields"] = [
            "platelets", "serum_sodium"
        ]

        report = report_node(state)["report"]

        self.assertIn("platelets, serum_sodium", report)

    def test_invalid_probability(self):
        for probability in (
            None, -0.1, 1.1, float("nan"),
            float("inf"), True, "0.75"
        ):
            with self.subTest(probability=probability):
                state = self.create_state(
                    "HIGH", probability
                )

                with self.assertRaises(ValueError):
                    report_node(state)

    def test_review_flow(self):
        state = load_patient("patient_review.json")

        state.update(intake_node(state))
        state.update(recommendation_node(state))
        state.update(report_node(state))

        self.assertEqual(state["risk_category"], "REVIEW")
        self.assertIsNone(state["probability_rf"])
        self.assertIn("Tidak dihitung", state["report"])
        self.assertIn("TIDAK VALID", state["report"])
        self.assertNotIn("0.00%", state["report"])


if __name__ == "__main__":
    unittest.main()
