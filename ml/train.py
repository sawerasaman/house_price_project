import os
import argparse
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
import joblib
import wandb

def load_data(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found at {path}. Put the dataset in data/house_sample.csv or change --data-path.")
    df = pd.read_csv(path)
    features = ['MedInc', 'HouseAge', 'AveRooms', 'AveOccup', 'Latitude', 'Longitude']
    X = df[features]
    y = df['MedHouseVal']
    return X, y

def main(args):
    wandb.init(project=args.wandb_project, job_type="train")
    wandb.config.update(vars(args))

    X, y = load_data(args.data_path)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=args.random_state)

    model = RandomForestRegressor(n_estimators=args.n_estimators, random_state=args.random_state, n_jobs=-1)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)

    wandb.log({"rmse": rmse, "r2": r2})
    joblib.dump(model, 'house_model.pkl')

    artifact = wandb.Artifact('house-price-model', type='model')
    artifact.add_file('house_model.pkl')
    wandb.log_artifact(artifact)

    print(f"✅ Training complete: RMSE={rmse:.3f}, R2={r2:.3f}")
    wandb.finish()

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data-path', type=str, default='data/house_sample.csv')
    parser.add_argument('--n-estimators', type=int, default=100)
    parser.add_argument('--random-state', type=int, default=42)
    parser.add_argument('--wandb-project', type=str, default='house-price-mlops')
    args = parser.parse_args()
    main(args)
