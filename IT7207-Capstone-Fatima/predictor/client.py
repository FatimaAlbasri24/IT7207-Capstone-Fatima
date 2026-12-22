"""Prediction client: raw readings in, predicted class and model version out.

    python -m predictor.client --endpoint NAME --input examples/valid_cases.json

Invalid readings are rejected here, before anything is sent to AWS.
"""
import argparse
import json
import re
from pathlib import Path

import boto3
import pandas as pd

from .features import ReadingError, range_warnings, transform, validate


def parse_scores(text):
    """The container may separate scores with commas or new lines."""
    return [float(s) for s in re.split(r"[,\s]+", text.strip()) if s]


class Client:
    def __init__(self, endpoint, package="model_package", region=None, runtime=None):
        self.endpoint = endpoint
        self.meta = json.loads((Path(package) / "metadata.json").read_text())
        self.settings = self.meta["preprocessing"]
        self.runtime = runtime or boto3.client("sagemaker-runtime", region_name=region)

    def score_table(self, inputs, chunk=500):
        """Score a table of clean inputs. Output order matches row order."""
        features = transform(inputs, self.settings)
        scores = []
        for start in range(0, len(features), chunk):
            part = features.iloc[start:start + chunk]
            response = self.runtime.invoke_endpoint(
                EndpointName=self.endpoint, ContentType="text/csv", Accept="text/csv",
                Body=part.to_csv(header=False, index=False).strip())
            got = parse_scores(response["Body"].read().decode())
            if len(got) != len(part):
                raise RuntimeError(f"sent {len(part)} rows, received {len(got)} scores")
            scores += got
        return scores

    def classify(self, score):
        return int(score >= self.meta["threshold"])

    def predict(self, reading):
        """Validate and score one raw reading. Raises ReadingError if invalid."""
        clean = validate(reading)
        score = self.score_table(pd.DataFrame([clean]))[0]
        label = self.classify(score)
        return {
            "predicted_class": label,
            "meaning": "failure" if label else "no failure",
            # A ranking score from the model, not a calibrated probability.
            "model_score": round(score, 6),
            "threshold": self.meta["threshold"],
            "model_version": self.meta["model_version"],
            "warnings": range_warnings(clean, self.settings),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--input", required=True, help="JSON file of test cases")
    parser.add_argument("--package", default="model_package")
    parser.add_argument("--region")
    args = parser.parse_args()

    client = Client(args.endpoint, args.package, args.region)
    for case in json.loads(Path(args.input).read_text()):
        try:
            result = client.predict(case["reading"])
        except ReadingError as error:
            result = {"rejected_by_client": str(error)}
        print(f"{case['name']}: {json.dumps(result)}")


if __name__ == "__main__":
    main()
