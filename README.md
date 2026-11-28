
# Tea Leaf Plucking Productivity Prediction

### End-to-End MLOps Pipeline | MP179

![Python](https://img.shields.io/badge/Python-3.12-blue)
![MLflow](https://img.shields.io/badge/MLflow-Experiment_Tracking-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-REST_API-green)
![Docker](https://img.shields.io/badge/Docker-Containerized-blue)
![Kubernetes](https://img.shields.io/badge/Kubernetes-Deployment_Config-blue)
![CI](https://github.com/Amnakhan09/G159-MP179-Tea-Leaf-Plucking/actions/workflows/ci.yml/badge.svg)

## 1. Project Overview

This project develops an end-to-end Machine Learning
Operations (MLOps) pipeline for predicting tea leaf
plucking productivity in kilograms per worker.

The system integrates data preprocessing, data
versioning, experiment tracking, model registration,
API serving, containerization, automated testing,
data drift monitoring, and model retraining.

- **Group ID:** G159
- **Problem ID:** MP179
- **Course:** MLOps
- **University:** Bennett University
- **Target Variable:** kg_per_worker

## 2. Team Members

| Name | Enrollment Number |
|---|---|
| Khushi upadhyay | S24CSEU1642 |
| Amna khan | S24CSEU1623 |
| Krishna | S24CSEU2513 |


## 3. Project Objectives

- Identify and resolve data quality issues.
- Build a reproducible regression pipeline.
- Track model experiments using MLflow.
- Serve predictions through a FastAPI application.
- Containerize the application using Docker.
- Automate API testing using GitHub Actions.
- Prepare Kubernetes deployment configurations.
- Detect data drift and evaluate model performance.
- Retrain and promote an improved model.
- Generate predictions for the final holdout dataset.

## 4. MLOps Pipeline Architecture

```mermaid
flowchart TD
    A[Raw Dataset] --> B[Data Cleaning]
    B --> C[Processed Dataset]
    C --> D[Model Training]
    D --> E[MLflow Experiment Tracking]
    E --> F[Model Registry]
    F --> G[Champion Model]
    G --> H[FastAPI]
    H --> I[Docker Container]
    I --> J[Kubernetes Configuration]
    H --> K[Automated API Tests]
    K --> L[GitHub Actions CI]
    G --> M[Monitoring and Drift Detection]
    M --> N[Model Retraining]
    N --> O[Model Evaluation]
    O --> F
    G --> P[Holdout Predictions]
```

## 5. Technology Stack

| Technology | Purpose |
|---|---|
| Python | Application and ML development |
| Pandas | Data processing |
| Scikit-learn | Regression and preprocessing |
| DVC | Data version control |
| MLflow | Experiment tracking and model registry |
| FastAPI | REST API development |
| Pydantic | Input validation |
| Pytest | Automated testing |
| Docker | Application containerization |
| Kubernetes | Deployment configuration |
| GitHub Actions | Continuous integration |
| Joblib | Model serialization |

## 6. Input Features

| Feature | Description |
|---|---|
| worker_exp_yr | Worker experience in years |
| rain_mm_week | Weekly rainfall in millimeters |
| slope_deg | Plantation slope in degrees |
| temp_c | Temperature in Celsius |
| bush_age_yr | Tea bush age in years |
| hours_worked | Working hours |
| flush | Tea harvesting season |
| section | Plantation section |

**Prediction target:** Tea leaf productivity
in kilograms per worker.

## 7. Data Preprocessing

The preprocessing pipeline addresses the following
identified data quality issues:

- Rainfall unit inconsistency in Lower Garden.
- Invalid sentinel values in slope measurements.
- Stuck readings in tea bush age.
- Inconsistent spelling of harvesting seasons.
- Numerical and categorical missing-value handling.
- Categorical feature encoding.

The trained model pipeline incorporates the required
feature transformations for inference.

## 8. Model Performance

The initial champion model was trained using
Linear Regression. Subsequent monitoring and
retraining were performed using later data.

### Retraining Evaluation

| Metric | Value |
|---|---:|
| Version 1 MAE | 5.3454 |
| Version 2 MAE | 3.4800 |
| Relative MAE Improvement | 34.90% |
| Required Improvement | 12% |
| Retraining Decision | Promote |
| Recorded Champion Version | V2 |

Version 2 achieved a substantial reduction in
Mean Absolute Error on the retraining check set,
exceeding the required promotion threshold.

### Model Registry

- **Registered Model:** MP179TeaProductivity
- **Experiment:** MP179-Tea-Leaf-Productivity
- **Champion Alias:** champion
- **Recorded Champion Version:** 2

## 9. Data Drift Monitoring

Population Stability Index (PSI) was used to
measure changes in numerical feature distributions.

| Feature | PSI |
|---|---:|
| worker_exp_yr | 0.0395 |
| rain_mm_week | 0.0145 |
| slope_deg | 0.0319 |
| temp_c | 0.0406 |
| bush_age_yr | 0.0209 |
| hours_worked | 6.6122 |

**Most drifted feature:** hours_worked

### Section-wise Model Performance

| Plantation Section | MAE |
|---|---:|
| Upper Garden | 16.2264 |
| Lower Garden | 2.9200 |
| River Side | 2.5319 |

**Worst served group:** Upper Garden

Detailed results are available in
`reports/findings.yaml`.

## 10. Repository Structure

```text
G159-MP179-Tea-Leaf-Plucking/
|
|-- .dvc/
|-- .github/
|   `-- workflows/
|       |-- ci.yml
|       `-- docker-test.yml
|-- app/
|   `-- main.py
|-- data/
|   |-- raw/
|   `-- processed/
|-- k8s/
|   |-- deployment.yaml
|   `-- service.yaml
|-- models/
|   |-- model.joblib
|   `-- model_v1.joblib
|-- predictions/
|   `-- holdout_predictions.csv
|-- reports/
|   |-- findings.yaml
|   `-- model_handoff.md
|-- src/
|   `-- mp179/
|-- tests/
|   `-- test_api.py
|-- .dockerignore
|-- .gitignore
|-- Dockerfile
|-- params.yaml
|-- requirements.txt
`-- README.md
```

## 11. Installation and Setup

Clone the repository:

```bash
git clone https://github.com/Amnakhan09/G159-MP179-Tea-Leaf-Plucking.git
cd G159-MP179-Tea-Leaf-Plucking
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the FastAPI application:

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Swagger API documentation:

http://localhost:8000/docs

## 12. API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | /health | Application health check |
| POST | /predict | Predict tea leaf productivity |

### Health Check

```json
{
  "status": "ok"
}
```

### Sample Prediction Request

```json
{
  "worker_exp_yr": 5,
  "rain_mm_week": 120,
  "slope_deg": 20,
  "temp_c": 25,
  "bush_age_yr": 15,
  "hours_worked": 8,
  "flush": "first",
  "section": "Lower Garden"
}
```

### Actual Tested Prediction Response

```json
{
  "prediction": 37.707563627618335
}
```

### Input Validation

The API rejects invalid inputs, including:

- Negative rainfall values.
- Working hours greater than 20.
- Invalid request schemas.

Validation failures return HTTP 422.

## 13. Docker Containerization

Build the Docker image:

```bash
docker build -t mp179-api:1.0 .
```

Run the container:

```bash
docker run -d --name mp179-container -p 8000:8000 mp179-api:1.0
```

Test the health endpoint:

```bash
curl http://localhost:8000/health
```

View application logs:

```bash
docker logs mp179-container
```

Remove the container:

```bash
docker rm -f mp179-container
```

Docker image building, container startup, health
checks, and prediction requests were successfully
tested using GitHub Actions.

## 14. Kubernetes Configuration

The repository includes Kubernetes manifests for
application deployment and service configuration.

| Configuration | Value |
|---|---|
| Deployment Name | mp179-api |
| Service Name | mp179-svc |
| Replicas | 2 |
| Docker Image | mp179-api:1.0 |
| Container Port | 8000 |
| Service Port | 80 |
| Service Type | ClusterIP |
| Readiness Probe | /health |
| Liveness Probe | /health |

Deployment commands for a configured Kubernetes
cluster with access to the Docker image:

```bash
kubectl apply -f k8s/deployment.yaml
kubectl apply -f k8s/service.yaml
```

Kubernetes manifests are provided. Live cluster
deployment has not been verified.

## 15. Automated Testing and CI

Run the API tests locally:

```bash
python -m pytest tests/ -v
```

The automated tests cover:

- Health endpoint availability.
- Successful prediction requests.
- Invalid working hours.
- Negative rainfall validation.

GitHub Actions automatically runs API tests
on repository pushes.

A separate manually triggered workflow verifies
Docker image building and container functionality.

### Verified Docker Workflow Results

| Test | Status |
|---|---|
| Docker image build | Passed |
| Container startup | Passed |
| Health endpoint | HTTP 200 OK |
| Prediction endpoint | HTTP 200 OK |
| Container logs retrieval | Passed |
| Container cleanup | Passed |

## 16. Structured JSON Logging

The application generates structured prediction
logs through the Python logging module.

Actual verified log:

```json
{
  "event": "prediction",
  "prediction": 37.707563627618335,
  "status": "success"
}
```

Logs are available through container output,
supporting application monitoring and debugging.

## 17. Final Holdout Predictions

The final holdout predictions are stored in:

`predictions/holdout_predictions.csv`

The file contains 250 prediction records with
the following columns:

- record_id
- prediction

## 18. Project Outcome

The project demonstrates an integrated MLOps
workflow covering data preparation, model training,
experiment tracking, model serving, containerization,
automated testing, monitoring, and retraining.

The recorded champion model achieved a 34.90%
reduction in MAE compared with Version 1 on the
retraining check set.

The containerized prediction API was successfully
tested, including health checks, prediction requests,
and structured JSON logging.

---

**Developed by Group G159**

Bennett University | MLOps | MP179
