# House Price Prediction — MLOps Project (Python 3.10)

This project contains an end-to-end pipeline for a house price regression model, including training, experiment tracking (W&B), a FastAPI inference service, a Streamlit frontend, Dockerfiles, and GitHub Actions workflows.

## Quick start (local)

1. Create and activate a Python 3.10 virtual environment:
   ```bash
   python -m venv venv
   venv\Scripts\activate    # Windows
   source venv/bin/activate   # macOS / Linux
   ```
2. Install ML dependencies and train the model:
   ```bash
   pip install -r ml/requirements.txt
   pip install wandb
   python ml/train.py --data-path data/house_sample.csv
   ```
3. Run the backend API (requires house_model.pkl created by train.py):
   ```bash
   pip install -r app/requirements.txt
   uvicorn app.app:app --reload --port 8000
   ```
4. Run the Streamlit frontend:
   ```bash
   pip install -r frontend/requirements.txt
   streamlit run frontend/app.py
   ```

## Notes
- The ZIP includes a ready-to-use `data/house_sample.csv` so you can run the project offline.
- For experiment tracking, set `WANDB_API_KEY` in your environment and create a W&B account.
- Dockerfiles are prepared for Python 3.10 base images.
