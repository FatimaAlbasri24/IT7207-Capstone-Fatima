# Equipment Failure Prediction with Amazon SageMaker

A prototype that helps a workshop technician check a machine. It takes six readings and predicts `1` (failure) or `0` (no failure). It classifies the current reading and does not predict failures days ahead.

**Inputs:** machine type (L, M or H), air temperature, process temperature, rotational speed, torque and tool wear.

**Model:** XGBoost, trained and hosted on SageMaker.

## Workflow

```mermaid
flowchart LR
    A[Dataset] --> B[Prepare and split] --> C[Train on SageMaker] --> D[Choose on validation data] --> E[Deploy endpoint]
    F[Six readings] --> G[Client checks input] --> E --> H[Predicted class]
```

## Results

The deployed model was tested on 1,500 unseen records, including 51 failures.

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Baseline (always "no failure") | 0.966 | 0 | 0 | 0 |
| Deployed model | 0.987 | 0.881 | 0.725 | 0.796 |

It found 37 failures, missed 14 and raised 5 false alarms.

![Confusion matrix](results/confusion_matrix.png)

## Project files

| Path | Contents |
|---|---|
| `notebooks/capstone.ipynb` | Full workflow with results |
| `predictor/` | Input checks, AWS steps and prediction client |
| `model_package/` | Saved model and settings |
| `results/` | Metrics, predictions and plots |
| `examples/`, `tests/` | Sample inputs and automated tests |
| `data_dictionary.md` | Description of each column |

## Setup

Run with Python 3.10.20, xgboost 1.7.6, pandas 2.3.3, numpy 1.26.4, scikit-learn 1.7.2, boto3 1.45.2 and matplotlib 3.10.9.

1. Install the packages: `pip install -r requirements.txt`
2. Download `ai4i2020.csv` from the dataset link below and put it in a folder named `data`.
3. Copy `config.example.json` to `config.json`, then add your AWS region, bucket and role. Do not upload `config.json`.
4. Run the tests (no AWS account needed): `python -m pytest`

## Train and deploy

Open `notebooks/capstone.ipynb` and run it from top to bottom. Sections 1-6 prepare the data and train the model. Sections 7-10 deploy and test it. Section 11 deletes the endpoint, recreates it from the saved model without retraining, and deletes it again.

## Make a prediction

With the endpoint running:

```
python -m predictor.client --endpoint ENDPOINT_NAME --region us-east-1 --input examples/valid_cases.json
```

Each result includes the predicted class, score and model version. The score is not a calibrated probability. Missing, non-numeric or unsupported values are rejected before anything is sent to AWS. To see this, use `examples/invalid_cases.json`.

## Clean up

Section 11 of the notebook deletes the endpoint. You can also run `cloud.cleanup("ENDPOINT_NAME")` in the notebook. Check in the SageMaker console that no endpoints are left, because a running endpoint uses budget. The data and model files stay in S3.

## Limitations

- The data is synthetic, so results on real machines may differ.
- The model missed 14 of 51 test failures, so it should support a technician's judgement, not replace it.
- Predictions only work while the endpoint is running.

## References

- Matzka, S. (2020). *AI4I 2020 Predictive Maintenance Dataset* [Data set]. UCI Machine Learning Repository. https://doi.org/10.24432/C5HS5C (CC BY 4.0)
  SHA-256 of `ai4i2020.csv`: `dc6630cd9b1f0f853922fad78a1b6436570d3f1ec863f1dd5c4340ac56bc8a8e`
- Chen, T., & Guestrin, C. (2016). XGBoost: A scalable tree boosting system. https://doi.org/10.1145/2939672.2939785
