"""Unit testing model Random Forest Tim Supermen."""

import unittest
import math

import pandas as pd

from schema import FEATURES
from nodes.cleaning import cleaning_node, load_bundle
from nodes.classification import classification_node
from train_model import train_model, MODEL_PATH, DATA_PATH


class TestRandomForestModel(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        # Training otomatis jika model belum tersedia.
        if not MODEL_PATH.exists():
            train_model()

        cls.bundle = load_bundle()

        cls.dataset = pd.read_csv(DATA_PATH)

    def setUp(self):

        # Menyiapkan input baru untuk setiap pengujian.
        self.raw_input = (
            self.dataset[list(FEATURES)]
            .iloc[0]
            .to_dict()
        )

        self.state = {
            "patient_id": "UNIT-TEST",
            "is_valid": True,
            "raw_input": self.raw_input,
            "probability_rf": None,
        }

    # ==============================================
    # TEST 1: KETERSEDIAAN MODEL
    # ==============================================

    def test_model_exists(self):

        self.assertTrue(MODEL_PATH.exists())

    # ==============================================
    # TEST 2: MODEL BUNDLE
    # ==============================================

    def test_model_bundle(self):

        self.assertIn("model", self.bundle)
        self.assertIn("preprocessor", self.bundle)
        self.assertIn("features", self.bundle)
        self.assertIn("versions", self.bundle)

        self.assertEqual(
            list(self.bundle["features"]),
            list(FEATURES),
        )

        self.assertIn(
            1,
            self.bundle["model"].classes_,
        )

    # ==============================================
    # TEST 3: CLEANING INPUT LENGKAP
    # ==============================================

    def test_cleaning_complete_input(self):

        result = cleaning_node(self.state)

        self.assertEqual(
            len(result["cleaned_input"]),
            11,
        )

        self.assertEqual(
            list(result["cleaned_input"]),
            list(FEATURES),
        )

        self.assertEqual(
            result["imputed_fields"],
            [],
        )

        for value in result["cleaned_input"].values():

            self.assertIsInstance(value, float)
            self.assertTrue(math.isfinite(value))

    # ==============================================
    # TEST 4: IMPUTASI DUA FITUR KOSONG
    # ==============================================

    def test_cleaning_missing_values(self):

        self.raw_input["age"] = None
        self.raw_input["diabetes"] = None

        result = cleaning_node(self.state)

        self.assertEqual(
            result["imputed_fields"],
            ["age", "diabetes"],
        )

        preprocessor = self.bundle["preprocessor"]

        numeric_imputer = (
            preprocessor.named_transformers_["numeric"]
        )

        binary_imputer = (
            preprocessor.named_transformers_["binary"]
        )

        from schema import NUMERIC_FEATURES, BINARY_FEATURES

        age_index = list(NUMERIC_FEATURES).index("age")

        diabetes_index = (
            list(BINARY_FEATURES).index("diabetes")
        )

        expected_age = numeric_imputer.statistics_[age_index]

        expected_diabetes = (
            binary_imputer.statistics_[diabetes_index]
        )

        self.assertAlmostEqual(
            result["cleaned_input"]["age"],
            expected_age,
        )

        self.assertAlmostEqual(
            result["cleaned_input"]["diabetes"],
            expected_diabetes,
        )

        for value in result["cleaned_input"].values():

            self.assertTrue(math.isfinite(value))

    # ==============================================
    # TEST 5: LEBIH DARI DUA FITUR KOSONG
    # ==============================================

    def test_too_many_missing_values(self):

        self.raw_input["age"] = None
        self.raw_input["diabetes"] = None
        self.raw_input["sex"] = None

        with self.assertRaises(ValueError):

            cleaning_node(self.state)

    # ==============================================
    # TEST 6: INPUT TIDAK VALID
    # ==============================================

    def test_invalid_input(self):

        self.state["is_valid"] = False

        with self.assertRaises(ValueError):

            cleaning_node(self.state)

        with self.assertRaises(ValueError):

            classification_node(self.state)

    # ==============================================
    # TEST 7: PREDIKSI INPUT LENGKAP
    # ==============================================

    def test_classification_probability(self):

        self.state.update(
            cleaning_node(self.state)
        )

        result = classification_node(self.state)

        probability = result["probability_rf"]

        self.assertIsInstance(probability, float)

        self.assertTrue(math.isfinite(probability))

        self.assertGreaterEqual(probability, 0.0)

        self.assertLessEqual(probability, 1.0)

    # ==============================================
    # TEST 8: PREDIKSI SETELAH IMPUTASI
    # ==============================================

    def test_classification_after_imputation(self):

        self.raw_input["age"] = None
        self.raw_input["diabetes"] = None

        self.state.update(
            cleaning_node(self.state)
        )

        result = classification_node(self.state)

        probability = result["probability_rf"]

        self.assertTrue(math.isfinite(probability))

        self.assertGreaterEqual(probability, 0.0)

        self.assertLessEqual(probability, 1.0)

        self.assertEqual(
            self.state["imputed_fields"],
            ["age", "diabetes"],
        )

    # ==============================================
    # TEST 9: PREDIKSI TANPA CLEANING
    # ==============================================

    def test_classification_without_cleaning(self):

        with self.assertRaises(ValueError):

            classification_node(self.state)


if __name__ == "__main__":

    unittest.main(verbosity=2)