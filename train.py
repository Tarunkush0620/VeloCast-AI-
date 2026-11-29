import os
import json
import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def prepare_data(csv_path):
    print(f"Loading dataset from: {csv_path}")
    df = pd.read_csv(csv_path)

    # Convert normalized features to intuitive physical units:
    # temp: normalized by 41 -> degrees Celsius
    df['temp_c'] = df['temp'] * 41.0
    # atemp: normalized by 50 -> feeling temp degrees Celsius
    df['atemp_c'] = df['atemp'] * 50.0
    # hum: normalized by 100 -> percentage 0-100
    df['hum_pct'] = df['hum'] * 100.0
    # windspeed: normalized by 67 -> km/h
    df['wind_kph'] = df['windspeed'] * 67.0

    # Engineer cyclical & interaction features
    df['hr_sin'] = np.sin(2 * np.pi * df['hr'] / 24.0)
    df['hr_cos'] = np.cos(2 * np.pi * df['hr'] / 24.0)
    df['is_rush'] = ((df['hr'].isin([7, 8, 9, 17, 18, 19])) & (df['workingday'] == 1)).astype(int)

    features = [
        'yr', 'hr', 'temp_c', 'hum_pct', 'wind_kph', 'atemp_c',
        'weathersit', 'season', 'workingday', 'holiday', 'weekday', 'mnth',
        'hr_sin', 'hr_cos', 'is_rush'
    ]
    X = df[features]
    y = df['cnt']

    return X, y, df

def train_and_evaluate():
    candidate_paths = [
        os.path.join('Datasets', 'bike-sharing-uci', 'hour.csv'),
        os.path.join('datasets', 'bike-sharing-uci', 'hour.csv'),
        os.path.join('Datasets', 'bike+sharing+dataset', 'hour.csv')
    ]
    data_path = next((p for p in candidate_paths if os.path.exists(p)), None)
    if not data_path:
        raise FileNotFoundError(f"Dataset not found in candidate locations: {candidate_paths}")

    X, y, df = prepare_data(data_path)

    # Compute empirical 24-hour averages for sparkline & reference
    hourly_avg = df.groupby('hr')['cnt'].mean().round(1).tolist()
    overall_avg = int(round(df['cnt'].mean()))
    peak_record = int(df['cnt'].max())

    # 80/20 train/test split with fixed seed for reproducible evaluation
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    cat_cols = ['hr', 'weathersit', 'season', 'weekday']
    num_cols = [c for c in X.columns if c not in cat_cols]

    preprocessor = ColumnTransformer(
        transformers=[
            ('cat', OneHotEncoder(drop='first', sparse_output=False, handle_unknown='ignore'), cat_cols),
            ('num', 'passthrough', num_cols)
        ]
    )

    models_config = {
        'Linear Regression': Pipeline([
            ('prep', preprocessor),
            ('reg', Ridge(alpha=5.0))
        ]),
        'Decision Tree': DecisionTreeRegressor(
            max_depth=14,
            min_samples_split=8,
            random_state=42
        ),
        'Random Forest': RandomForestRegressor(
            n_estimators=120,
            max_depth=18,
            min_samples_leaf=2,
            random_state=42,
            n_jobs=-1
        ),
        'Gradient Boosting': GradientBoostingRegressor(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.08,
            random_state=42
        ),
        'XGBoost': XGBRegressor(
            n_estimators=250,
            max_depth=7,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            random_state=42,
            n_jobs=-1
        )
    }

    os.makedirs('models', exist_ok=True)
    evaluation_results = []
    trained_models = {}

    print("\n--- Training and Evaluating Models ---")
    for name, model in models_config.items():
        print(f"Training {name}...")
        model.fit(X_train, y_train)

        preds = np.clip(model.predict(X_test), 0, None)
        mae = float(round(mean_absolute_error(y_test, preds), 2))
        rmse = float(round(np.sqrt(mean_squared_error(y_test, preds)), 2))
        r2 = float(round(r2_score(y_test, preds), 3))

        model_slug = name.lower().replace(" ", "_")
        model_filename = f"models/{model_slug}.joblib"
        joblib.dump(model, model_filename, compress=3)

        evaluation_results.append({
            'name': name,
            'slug': model_slug,
            'mae': mae,
            'rmse': rmse,
            'r2': r2,
            'file': model_filename
        })
        print(f"  -> MAE: {mae:.2f} | RMSE: {rmse:.2f} | R²: {r2:.3f}")

    # Identify the best model by R2
    best_model = max(evaluation_results, key=lambda m: m['r2'])
    for m in evaluation_results:
        m['is_best'] = (m['name'] == best_model['name'])

    metadata = {
        'models': evaluation_results,
        'best_model': best_model['name'],
        'best_model_slug': best_model['slug'],
        'metrics_summary': {
            'total_samples': len(df),
            'train_samples': len(X_train),
            'test_samples': len(X_test),
            'overall_avg': overall_avg,
            'peak_record': peak_record,
            'hourly_avg': hourly_avg
        },
        'feature_names': list(X.columns)
    }

    with open('models/metadata.json', 'w') as f:
        json.dump(metadata, f, indent=2)

    print("\nTraining complete! Artifacts saved:")
    print("  - Metadata: models/metadata.json")
    print(f"  - Champion Model: {best_model['name']} (R²: {best_model['r2']}, MAE: {best_model['mae']})")

if __name__ == '__main__':
    train_and_evaluate()
