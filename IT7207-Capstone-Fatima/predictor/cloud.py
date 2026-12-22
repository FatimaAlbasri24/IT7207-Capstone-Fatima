"""SageMaker and S3 steps, using boto3 only.

boto3 is used instead of the SageMaker Python SDK because the SDK's interface
changed between v2 and v3, while these API calls work with either installed.
"""
import json
import os
import re
import tarfile
import time
from pathlib import Path

import boto3

# AWS's own public registry accounts for the built-in XGBoost image.
XGB_REGISTRY = {"us-east-1": "683313688378", "us-west-2": "246618743249"}


def load_config(path="config.json"):
    config = json.loads(Path(path).read_text())
    for key in ("region", "bucket", "role_arn"):
        config[key] = os.environ.get(f"CAPSTONE_{key.upper()}", config[key])
        if "YOUR_" in config[key]:
            raise ValueError(f"Set '{key}' in config.json first")
    return config


def redact(text):
    """Hide 12-digit account numbers so notebook output is safer to share."""
    return re.sub(r"\d{12}", "<ACCOUNT_ID>", str(text))


class Cloud:
    def __init__(self, config):
        self.config = config
        region = config["region"]
        self.sm = boto3.client("sagemaker", region_name=region)
        self.s3 = boto3.client("s3", region_name=region)
        self.image = config.get("xgboost_image_uri") or self._image(region)

    def _image(self, region):
        if region not in XGB_REGISTRY:
            raise ValueError(f"Set 'xgboost_image_uri' in config.json for {region}")
        tag = self.config["xgboost_version"]
        return (f"{XGB_REGISTRY[region]}.dkr.ecr.{region}.amazonaws.com/"
                f"sagemaker-xgboost:{tag}")

    # ---------- S3 ----------
    def uri(self, key):
        return f"s3://{self.config['bucket']}/{self.config['prefix']}/{key}"

    def upload(self, path, key):
        self.s3.upload_file(str(path), self.config["bucket"],
                            f"{self.config['prefix']}/{key}")
        return self.uri(key)

    def download(self, uri, path):
        bucket, key = uri.removeprefix("s3://").split("/", 1)
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.s3.download_file(bucket, key, str(path))
        return Path(path)

    def list_files(self):
        pages = self.s3.get_paginator("list_objects_v2").paginate(
            Bucket=self.config["bucket"], Prefix=self.config["prefix"] + "/")
        return [(o["Key"], o["Size"]) for p in pages for o in p.get("Contents", [])]

    # ---------- waiting ----------
    def _wait(self, describe, field, good, bad, poll=20):
        while True:
            info = describe()
            status = info[field]
            print(time.strftime("%H:%M:%S"), status)
            if status in good:
                return info
            if status in bad:
                raise RuntimeError(redact(info.get("FailureReason", status)))
            time.sleep(poll)

    # ---------- training ----------
    def train(self, name, train_uri, validation_uri, hyperparameters):
        def channel(channel_name, uri):
            return {"ChannelName": channel_name, "ContentType": "text/csv",
                    "DataSource": {"S3DataSource": {
                        "S3DataType": "S3Prefix", "S3Uri": uri,
                        "S3DataDistributionType": "FullyReplicated"}}}

        self.sm.create_training_job(
            TrainingJobName=name,
            RoleArn=self.config["role_arn"],
            AlgorithmSpecification={"TrainingImage": self.image,
                                    "TrainingInputMode": "File"},
            HyperParameters={k: str(v) for k, v in hyperparameters.items()},
            InputDataConfig=[channel("train", train_uri),
                             channel("validation", validation_uri)],
            OutputDataConfig={"S3OutputPath": self.uri("models")},
            ResourceConfig={"InstanceType": self.config["training_instance"],
                            "InstanceCount": 1, "VolumeSizeInGB": 5},
            StoppingCondition={"MaxRuntimeInSeconds": 900},
        )
        info = self._wait(lambda: self.sm.describe_training_job(TrainingJobName=name),
                          "TrainingJobStatus", {"Completed"}, {"Failed", "Stopped"})
        return {"job": name,
                "model_uri": info["ModelArtifacts"]["S3ModelArtifacts"],
                "training_seconds": info.get("TrainingTimeInSeconds"),
                "billable_seconds": info.get("BillableTimeInSeconds"),
                "instance": self.config["training_instance"]}

    # ---------- hosting ----------
    def create_model(self, name, model_uri):
        self.sm.create_model(
            ModelName=name, ExecutionRoleArn=self.config["role_arn"],
            PrimaryContainer={"Image": self.image, "ModelDataUrl": model_uri})

    def deploy(self, name, model_uri):
        """Create a model, endpoint config and endpoint that share one name."""
        self.create_model(name, model_uri)
        self.sm.create_endpoint_config(
            EndpointConfigName=name,
            ProductionVariants=[{
                "VariantName": "main", "ModelName": name,
                "InstanceType": self.config["inference_instance"],
                "InitialInstanceCount": 1}])
        self.sm.create_endpoint(EndpointName=name, EndpointConfigName=name)
        self._wait(lambda: self.sm.describe_endpoint(EndpointName=name),
                   "EndpointStatus", {"InService"}, {"Failed", "OutOfService"})
        return name

    def cleanup(self, name):
        """Delete the endpoint first, because it is the part that costs money."""
        for label, delete, arg in [
            ("endpoint", self.sm.delete_endpoint, "EndpointName"),
            ("endpoint config", self.sm.delete_endpoint_config, "EndpointConfigName"),
            ("model", self.sm.delete_model, "ModelName"),
        ]:
            try:
                delete(**{arg: name})
                print(f"deleted {label}: {name}")
            except Exception as error:  # keep going so one failure hides nothing
                print(f"COULD NOT delete {label} {name}: {redact(error)}")

    def active_endpoints(self):
        found = self.sm.list_endpoints(MaxResults=100)["Endpoints"]
        return [(e["EndpointName"], e["EndpointStatus"]) for e in found]

    # ---------- fallback if endpoints are blocked ----------
    def batch_transform(self, name, model_uri, input_uri):
        """Score a CSV of features. Returns the output S3 URI and duration."""
        self.create_model(name, model_uri)
        self.sm.create_transform_job(
            TransformJobName=name, ModelName=name,
            TransformInput={"DataSource": {"S3DataSource": {
                "S3DataType": "S3Prefix", "S3Uri": input_uri}},
                "ContentType": "text/csv", "SplitType": "Line"},
            TransformOutput={"S3OutputPath": self.uri(f"batch/{name}"),
                             "Accept": "text/csv", "AssembleWith": "Line"},
            TransformResources={"InstanceType": self.config["inference_instance"],
                                "InstanceCount": 1})
        info = self._wait(lambda: self.sm.describe_transform_job(TransformJobName=name),
                          "TransformJobStatus", {"Completed"}, {"Failed", "Stopped"})
        seconds = (info["TransformEndTime"] - info["TransformStartTime"]).total_seconds()
        return self.uri(f"batch/{name}/{Path(input_uri).name}.out"), seconds


def extract_model(archive, folder):
    """Unpack only the expected model file from a model.tar.gz."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive) as tar:
        (folder / "xgboost-model").write_bytes(tar.extractfile("xgboost-model").read())
    return folder / "xgboost-model"
