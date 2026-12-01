
"""Node validasi data pasien sebelum preprocessing dan klasifikasi."""

import math
import re

from schema import FEATURES, BINARY_FEATURES, MAX_MISSING
from state import PatientState


# Batas kewajaran untuk simulasi akademik, bukan standar klinis.
NUMERIC_RANGES = {
    "age": (18, 110),
    "ejection_fraction": (10, 80),
    "serum_creatinine": (0.3, 10),
    "serum_sodium": (100, 160),
}

NUMERIC_PATTERN = re.compile(
    r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?"
)


def is_missing(value):
    """Memeriksa apakah nilai belum diisi."""
    return value is None or (
        isinstance(value, str) and not value.strip()
    )


def review_result(notes):
    """Menghasilkan State untuk data yang tidak valid."""
    return {
        "is_valid": False,
        "validation_notes": notes,
        "risk_category": "REVIEW",
        "probability_rf": None,
        "imputed_fields": [],
    }


def intake_node(state: PatientState) -> PatientState:
    """Memvalidasi 11 fitur pasien sebelum diteruskan ke cleaning."""

    raw_input = state.get("raw_input")
    missing_fields = []
    validation_errors = []

    if not isinstance(raw_input, dict):
        return review_result(
            ["raw_input harus berupa dictionary."]
        )

    for feature in FEATURES:
        value = raw_input.get(feature)

        # 1. Pemeriksaan nilai kosong.
        if is_missing(value):
            missing_fields.append(feature)
            continue

        # 2. Pemeriksaan tipe data.
        try:
            if isinstance(value, bool):
                raise ValueError

            if not isinstance(value, (int, float, str)):
                raise ValueError

            if isinstance(value, str):
                if not NUMERIC_PATTERN.fullmatch(value.strip()):
                    raise ValueError

            number = float(value)

        except (TypeError, ValueError, OverflowError):
            validation_errors.append(
                f"{feature}: harus berupa angka yang valid."
            )
            continue

        # 3. Menolak NaN dan Infinity.
        if not math.isfinite(number):
            validation_errors.append(
                f"{feature}: nilai harus finite."
            )
            continue

        # 4. Pemeriksaan fitur biner.
        if feature in BINARY_FEATURES:
            if number not in (0, 1):
                validation_errors.append(
                    f"{feature}: hanya boleh bernilai 0 atau 1."
                )
            continue

        # 5. Pemeriksaan batas numerik simulasi.
        if feature in NUMERIC_RANGES:
            minimum, maximum = NUMERIC_RANGES[feature]

            if not minimum <= number <= maximum:
                validation_errors.append(
                    f"{feature}: harus berada dalam "
                    f"rentang {minimum}-{maximum}."
                )

        # 6. Pemeriksaan nilai CPK dan trombosit.
        if feature == "creatinine_phosphokinase" and number < 0:
            validation_errors.append(
                f"{feature}: tidak boleh negatif."
            )

        if feature == "platelets" and number <= 0:
            validation_errors.append(
                f"{feature}: harus lebih dari 0."
            )

    # 7. Pemeriksaan jumlah fitur kosong.
    if len(missing_fields) > MAX_MISSING:
        validation_errors.append(
            f"Terdapat {len(missing_fields)} fitur kosong. "
            f"Maksimal {MAX_MISSING} fitur diperbolehkan."
        )

    # 8. Menentukan hasil validasi.
    if validation_errors:
        if missing_fields:
            validation_errors.append(
                "Fitur kosong: " + ", ".join(missing_fields)
            )

        return review_result(validation_errors)

    validation_notes = ["Data pasien lolos validasi."]

    if missing_fields:
        validation_notes.append(
            "Fitur yang memerlukan imputasi: "
            + ", ".join(missing_fields)
        )

    return {
        "is_valid": True,
        "validation_notes": validation_notes,
    }
