# VeloCast AI — Predict the Ride. Power the City. 🚲⚡

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Flask-API-lightgrey.svg)](https://flask.palletsprojects.com/)
[![XGBoost](https://img.shields.io/badge/Model-XGBoost%20(R%C2%B2%200.956)-green.svg)](https://xgboost.readthedocs.io/)
[![License](https://img.shields.io/badge/License-MIT-orange.svg)]()

> Real-time urban bike-share demand forecasting web application powered by Machine Learning models trained on historical Capital Bikeshare data.

---

## 🌟 Features

- **Interactive Scroll Journey:** Animated SVG cyclist with daylight cycles (dawn, midday, dusk, night) and dynamic weather transitions tied to scroll depth.
- **Floating Live Demand HUD:** Real-time demand counter with glowing neon status indicators (**Low Demand**, **Moderate Demand**, **High Demand**) and 24-hour demand sparkline.
- **Prediction Studio:** Real-time forecasting dashboard with responsive 2-column touch controls:
  - Time of day (0–23h)
  - Temperature (-5°C to 40°C)
  - Humidity (10% to 100%)
  - Wind speed (0 to 50 km/h)
  - Weather severity (Clear, Cloudy, Rain, Storm)
  - Season (Spring, Summer, Fall, Winter)
  - Day type (Working day, Weekend, Holiday)
  - Multi-model selection engine (XGBoost, Gradient Boosting, Random Forest, Decision Tree, Linear Regression).
- **Cross-Model Comparison Breakdown:** Instant side-by-side inference predictions from all 5 models.
- **Dynamic Model Evaluation Table:** Live benchmarks evaluated on held-out test data from 17,379 records.
- **Mobile-Optimized Experience:** Fully responsive layout with touch-friendly sliders, bottom-docked status HUD, and prominent top forecast summary.

---

## 📊 Model Evaluation Benchmark (80/20 Test Split)

| Model | MAE (bikes) | RMSE (bikes) | $R^2$ Score | Status |
| :--- | :---: | :---: | :---: | :--- |
| **XGBoost** | **22.48** | **37.35** | **0.956** | 🏆 **Champion Model** |
| **Gradient Boosting** | 23.85 | 38.57 | 0.953 | Runner-Up |
| **Random Forest** | 24.33 | 40.26 | 0.949 | Strong Ensemble |
| **Decision Tree** | 30.65 | 51.60 | 0.916 | Baseline Tree |
| **Linear Regression** | 59.98 | 83.51 | 0.780 | Regularized Ridge |

---

## 📁 Project Structure

```text
VeloCast AI/
├── api/
│   └── index.py                   # Vercel Serverless Function entry point
├── Datasets/
│   ├── bike-sharing-uci/          # UCI 17,379-hour historical dataset
│   └── bike-sharing-kaggle/       # Kaggle competition train/test split
├── models/
│   ├── metadata.json              # Trained model metrics & dataset stats
│   ├── xgboost.joblib             # Champion model artifact
│   ├── gradient_boosting.joblib   # Gradient Boosting model
│   ├── random_forest.joblib       # Random Forest model
│   ├── decision_tree.joblib       # Decision Tree model
│   └── linear_regression.joblib   # Linear Regression model
├── index.html                     # Responsive single-page web app
├── server.py                      # Flask API backend & static file server
├── train.py                       # ML model training & evaluation pipeline
├── vercel.json                    # Vercel deployment & API rewrite configuration
├── requirements.txt               # Python package dependencies
└── README.md                      # Project documentation
```

---

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/Tarunkush0620/VeloCast-AI-.git
cd VeloCast-AI-
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. (Optional) Re-train the models
```bash
python train.py
```

### 4. Run the web application
```bash
python server.py
```
Open **[http://localhost:8000](http://localhost:8000)** in your browser.

---

## ⚡ Deploy to Vercel

The repository is pre-configured with `vercel.json` and `api/index.py` for direct deployment on Vercel:

1. Push your code to GitHub: `https://github.com/Tarunkush0620/VeloCast-AI-.git`
2. Go to **[vercel.com/new](https://vercel.com/new)** and import your GitHub repository.
3. Keep default settings (Framework Preset: **Other**, Root Directory: `./`).
4. Click **Deploy**. Vercel will automatically serve `index.html` on the Edge Network and route `/api/*` to the Python serverless function!

---

## 🛠️ API Reference

- `GET /api/models` — Returns benchmark metrics and model evaluation summary.
- `GET /api/stats` — Returns 24-hour empirical demand profile and dataset statistics.
- `POST /api/predict` — Runs real-time inference across models based on input parameters.

---

## 📜 License
This project is open-source under the MIT License.
