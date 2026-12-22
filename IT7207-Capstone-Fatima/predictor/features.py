"""Input schema, validation and preprocessing.

Training, evaluation and the client all use this file, so a reading is always
turned into model features in exactly the same way.
"""
import math

import pandas as pd

TARGET = "Machine failure"
TYPE_VALUES = ["L", "M", "H"]

# client field name -> (column in ai4i2020.csv, unit)
NUMERIC_FIELDS = {
    "air_temperature": ("Air temperature [K]", "Kelvin"),
    "process_temperature": ("Process temperature [K]", "Kelvin"),
    "rotational_speed": ("Rotational speed [rpm]", "rpm"),
    "torque": ("Torque [Nm]", "Nm"),
    "tool_wear": ("Tool wear [min]", "minutes"),
}
INPUT_FIELDS = ["type", *NUMERIC_FIELDS]
FEATURE_ORDER = ["type_L", "type_M", "type_H", *NUMERIC_FIELDS]
# Identifiers, and failure-mode flags that would give away the answer.
EXCLUDED = ["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"]


class ReadingError(ValueError):
    """The reading is not usable, so it must not be sent to the model."""


def csv_to_inputs(raw):
    """Keep only the six permitted inputs and give them client field names."""
    out = pd.DataFrame({"type": raw["Type"]})
    for field, (column, _) in NUMERIC_FIELDS.items():
        out[field] = raw[column]
    return out


def validate(reading):
    """Return a clean copy of one reading, or raise ReadingError."""
    if not isinstance(reading, dict):
        raise ReadingError("reading must be an object with named fields")
    missing = [f for f in INPUT_FIELDS if reading.get(f) is None]
    if missing:
        raise ReadingError(f"missing field(s): {', '.join(missing)}")
    extra = sorted(set(reading) - set(INPUT_FIELDS))
    if extra:
        raise ReadingError(f"unexpected field(s): {', '.join(extra)}")

    machine_type = str(reading["type"]).strip().upper()
    if machine_type not in TYPE_VALUES:
        raise ReadingError(f"type must be L, M or H, got {reading['type']!r}")

    clean = {"type": machine_type}
    for field in NUMERIC_FIELDS:
        value = reading[field]
        try:
            if isinstance(value, bool):
                raise TypeError
            number = float(value)
        except (TypeError, ValueError):
            raise ReadingError(f"{field} must be a number, got {value!r}") from None
        if not math.isfinite(number):
            raise ReadingError(f"{field} must be finite, got {value!r}")
        if number < 0:
            raise ReadingError(f"{field} cannot be negative, got {number}")
        clean[field] = number
    return clean


def fit_preprocessing(train_inputs):
    """Learn settings from the TRAINING inputs only.

    Trees do not need scaling. The only learned values are the training ranges,
    which the client uses to warn about readings unlike the training data.
    """
    return {
        "input_fields": INPUT_FIELDS,
        "feature_order": FEATURE_ORDER,
        "type_values": TYPE_VALUES,
        "units": {f: unit for f, (_, unit) in NUMERIC_FIELDS.items()},
        "training_ranges": {
            f: [float(train_inputs[f].min()), float(train_inputs[f].max())]
            for f in NUMERIC_FIELDS
        },
    }


def transform(inputs, settings):
    """Turn a table of clean inputs into features, in the saved order."""
    out = pd.DataFrame(index=inputs.index)
    for value in settings["type_values"]:
        out[f"type_{value}"] = (inputs["type"] == value).astype(int)
    for field in settings["units"]:
        out[field] = inputs[field].astype(float)
    return out[settings["feature_order"]]


def range_warnings(reading, settings):
    return [
        f"{f}={reading[f]:g} is outside the training range {lo:g} to {hi:g}"
        for f, (lo, hi) in settings["training_ranges"].items()
        if not lo <= reading[f] <= hi
    ]
