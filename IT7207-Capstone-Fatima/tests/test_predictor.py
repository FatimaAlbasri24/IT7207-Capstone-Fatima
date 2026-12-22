import io
import json
from pathlib import Path

import pandas as pd
import pytest

from predictor.client import Client, parse_scores
from predictor.features import (EXCLUDED, FEATURE_ORDER, ReadingError,
                                fit_preprocessing, transform, validate)

ROOT = Path(__file__).parent.parent
VALID = json.loads((ROOT / "examples/valid_cases.json").read_text())
INVALID = json.loads((ROOT / "examples/invalid_cases.json").read_text())
GOOD = {"type": "M", "air_temperature": 300, "process_temperature": 310,
        "rotational_speed": 1500, "torque": 40, "tool_wear": 100}


class FakeRuntime:
    """Stands in for AWS so the tests need no account."""
    def __init__(self, score=0.9):
        self.score, self.bodies = score, []

    def invoke_endpoint(self, Body, **_):
        self.bodies.append(Body)
        text = "\n".join([str(self.score)] * len(Body.splitlines()))
        return {"Body": io.BytesIO(text.encode())}


@pytest.fixture
def make_client(tmp_path):
    settings = fit_preprocessing(pd.DataFrame([GOOD]))
    (tmp_path / "metadata.json").write_text(json.dumps(
        {"preprocessing": settings, "threshold": 0.5, "model_version": "test"}))
    return lambda runtime: Client("fake", tmp_path, runtime=runtime)


@pytest.mark.parametrize("case", INVALID, ids=lambda c: c["name"])
def test_invalid_is_rejected_before_aws(case, make_client):
    runtime = FakeRuntime()
    with pytest.raises(ReadingError, match=case["expected"]):
        make_client(runtime).predict(case["reading"])
    assert runtime.bodies == []


@pytest.mark.parametrize("value", [float("inf"), float("nan"), True, -1])
def test_other_bad_numbers(value):
    with pytest.raises(ReadingError):
        validate({**GOOD, "torque": value})


@pytest.mark.parametrize("case", VALID, ids=lambda c: c["name"])
def test_valid_examples_pass(case):
    validate(case["reading"])


def test_leaky_columns_are_not_features():
    assert not set(EXCLUDED) & set(FEATURE_ORDER)


def test_field_order_does_not_change_request(make_client):
    runtime = FakeRuntime()
    client = make_client(runtime)
    client.predict(GOOD)
    client.predict(dict(reversed(GOOD.items())))
    assert runtime.bodies == ["0,1,0,300.0,310.0,1500.0,40.0,100.0"] * 2


@pytest.mark.parametrize("score,label", [(0.5, 1), (0.49, 0)])
def test_threshold(score, label, make_client):
    result = make_client(FakeRuntime(score)).predict(GOOD)
    assert (result["predicted_class"], result["model_version"]) == (label, "test")


def test_out_of_range_warns(make_client):
    assert make_client(FakeRuntime()).predict({**GOOD, "torque": 500})["warnings"]


def test_chunks_keep_every_row(make_client):
    runtime = FakeRuntime()
    scores = make_client(runtime).score_table(pd.DataFrame([GOOD] * 7), chunk=3)
    assert len(scores) == 7 and len(runtime.bodies) == 3


def test_parse_scores():
    assert parse_scores("0.1,0.2\n") == parse_scores("0.1\n0.2") == [0.1, 0.2]
