"""Uji aturan kategori triage_node (ambang demonstrasi, bukan klinis)."""
import math

import pytest

from nodes.triage import triage_node


@pytest.mark.parametrize(
    ("probability", "expected"),
    [
        (0.0, "LOW"),
        (0.2999, "LOW"),
        (0.30, "UNCERTAIN"),   # batas bawah inklusif
        (0.3001, "UNCERTAIN"),
        (0.45, "UNCERTAIN"),
        (0.5999, "UNCERTAIN"),
        (0.60, "UNCERTAIN"),   # batas atas inklusif
        (0.6001, "HIGH"),
        (1.0, "HIGH"),
        (0, "LOW"),            # int juga diterima
        (1, "HIGH"),
    ],
)
def test_batas_kategori(probability, expected):
    assert triage_node({"probability_rf": probability}) == {"risk_category": expected}


@pytest.mark.parametrize(
    "probability",
    [None, math.nan, math.inf, -math.inf, -0.01, 1.01, "0.5", True, False],
)
def test_probabilitas_tidak_valid_ditolak(probability):
    with pytest.raises(ValueError):
        triage_node({"probability_rf": probability})


def test_probabilitas_tidak_ada_ditolak():
    with pytest.raises(ValueError):
        triage_node({})


def test_review_tidak_diubah():
    state = {"risk_category": "REVIEW", "probability_rf": None}
    assert triage_node(state) == {}


def test_hanya_mengembalikan_risk_category():
    result = triage_node({"probability_rf": 0.7, "patient_id": "X", "report": "lama"})
    assert set(result) == {"risk_category"}
