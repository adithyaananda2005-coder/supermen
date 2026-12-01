"""Pengujian kontrak dan percabangan; tidak mengevaluasi model medis."""
import math
import unittest
from unittest.mock import Mock, patch

from demo import build_demo_graph
from graph import build_graph, build_live_graph, route_after_intake
from main import run_case
from nodes.triage import triage_node

VALID_PATH = ["intake", "cleaning", "classification", "triage", "recommendation", "report"]


class RoutingTests(unittest.TestCase):
    def test_thresholds(self):
        for probability, expected in [
            (0.0, "LOW"), (0.2999, "LOW"), (0.30, "UNCERTAIN"),
            (0.45, "UNCERTAIN"), (0.60, "UNCERTAIN"), (0.6001, "HIGH"), (1.0, "HIGH")
        ]:
            with self.subTest(probability=probability):
                self.assertEqual(triage_node({"probability_rf": probability}),
                                 {"risk_category": expected})

    def test_invalid_probabilities(self):
        for probability in [None, True, "0.5", -0.1, 1.1, math.nan, math.inf, -math.inf]:
            with self.subTest(probability=probability):
                with self.assertRaises(ValueError):
                    triage_node({"probability_rf": probability})

    def test_intake_must_return_boolean(self):
        for value in [None, "false", 0, 1]:
            with self.subTest(value=value):
                with self.assertRaises(ValueError):
                    route_after_intake({"is_valid": value})

    def test_valid_demo_paths(self):
        graph = build_demo_graph()
        for case, expected in [("stub_low", "LOW"), ("stub_high", "HIGH"),
                               ("stub_uncertain", "UNCERTAIN")]:
            with self.subTest(case=case):
                final, visited = run_case(graph, {"patient_id": case, "raw_input": {}})
                self.assertEqual(visited, VALID_PATH)
                self.assertEqual(final["risk_category"], expected)
                self.assertIn("STUB", final["report"])

    def test_review_skips_model_and_cleaning(self):
        clean = Mock(side_effect=AssertionError("Cleaning tidak boleh dipanggil"))
        predict = Mock(side_effect=AssertionError("Model tidak boleh dipanggil"))
        graph = build_graph({
            "intake": lambda state: {"is_valid": False, "risk_category": "REVIEW",
                                     "probability_rf": None},
            "cleaning": clean,
            "classification": predict,
            "recommendation": lambda state: {"recommendation": "Periksa input"},
            "report": lambda state: {"report": state["recommendation"]},
        })
        final, visited = run_case(graph, {"patient_id": "bad", "raw_input": {}})
        self.assertEqual(visited, ["intake", "recommendation", "report"])
        self.assertIsNone(final["probability_rf"])
        clean.assert_not_called()
        predict.assert_not_called()

    def test_no_state_leak_between_patients(self):
        graph = build_demo_graph()
        high, _ = run_case(graph, {"patient_id": "stub_high", "raw_input": {}})
        review, _ = run_case(graph, {"patient_id": "stub_review", "raw_input": {}})
        self.assertEqual(high["probability_rf"], 0.8)
        self.assertIsNone(review["probability_rf"])
        self.assertEqual(review["risk_category"], "REVIEW")

    def test_missing_node_is_clear(self):
        with self.assertRaisesRegex(ValueError, "Node belum tersedia"):
            build_graph({})

    def test_live_graph_does_not_fall_back_to_stub(self):
        error = ModuleNotFoundError("missing", name="nodes.intake")
        with patch("graph.import_module", side_effect=error):
            with self.assertRaisesRegex(RuntimeError, "belum tersedia"):
                build_live_graph()

    def test_diagram_contains_nodes_and_review_route(self):
        diagram = build_demo_graph().get_graph().draw_mermaid()
        for name in VALID_PATH:
            self.assertIn(name, diagram)
        self.assertIn("recommendation", diagram)


if __name__ == "__main__":
    unittest.main()
