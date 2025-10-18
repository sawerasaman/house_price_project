# Final Report — House Price Prediction (MLOps)

## 1. Abstract
Short description of the problem, dataset, and objective.

## 2. Problem Statement
Predict median house value (regression) using tabular features from the California housing dataset.

## 3. Dataset
Data included in `data/house_sample.csv` (300 synthetic samples made for offline demo).

## 4. Model & Architecture Choice
RandomForestRegressor chosen for CPU-friendly training and robust baseline performance.

## 5. Experiment Tracking
We use W&B to log metrics, hyperparameters, and artifacts (models).

## 6. Version Control
Code in GitHub, datasets included with pointer to full dataset source if needed.

## 7. CI/CD & Orchestration
GitHub Actions workflows included as templates to trigger training and deployment.

## 8. Serving & Frontend
FastAPI backend serves `/predict` and `/health`. Streamlit frontend calls the API.

## 9. Deployment
Dockerfiles included. Recommend deploying to Google Cloud Run or similar.

## 10. Reproducibility & Security
requirements.txt files and Dockerfiles provide reproducibility. Keep secrets out of images.

## 11. Trade-offs & Future Work
Discuss model complexity, dataset limitations, and scaling choices.
