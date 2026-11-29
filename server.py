import os
import json
import numpy as np
import pandas as pd
import joblib
from flask import Flask, request, jsonify, send_from_directory

app = Flask(__name__, static_folder='.', static_url_path='')

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# Load metadata and pre-trained models
METADATA_PATH = os.path.join(BASE_DIR, 'models', 'metadata.json')
if not os.path.exists(METADATA_PATH):
    raise RuntimeError("Models not trained yet! Please run train.py first.")

with open(METADATA_PATH, 'r') as f:
    METADATA = json.load(f)

MODELS = {}
for m in METADATA['models']:
    slug = m['slug']
    path = os.path.join(BASE_DIR, m['file'])
    try:
        print(f"Loading model {m['name']} from {path}...")
        MODELS[slug] = joblib.load(path)
        MODELS[m['name']] = MODELS[slug]
    except Exception as e:
        print(f"Warning: Could not load model {m['name']} from {path}: {e}")

BEST_MODEL_NAME = METADATA['best_model']
OVERALL_AVG = METADATA['metrics_summary']['overall_avg']

@app.after_request
def add_cors_headers(response):
    response.headers['Access-Control-Allow-Origin'] = '*'
    response.headers['Access-Control-Allow-Headers'] = 'Content-Type,Authorization'
    response.headers['Access-Control-Allow-Methods'] = 'GET,POST,OPTIONS'
    return response

@app.route('/')
def index():
    return send_from_directory(BASE_DIR, 'index.html')

@app.route('/api/health', methods=['GET'])
def health():
    return jsonify({
        'status': 'healthy',
        'backend': 'VeloCast AI ML Engine',
        'loaded_models': list(METADATA['models']),
        'best_model': BEST_MODEL_NAME
    })

@app.route('/api/models', methods=['GET'])
def get_models():
    return jsonify({
        'models': METADATA['models'],
        'best_model': BEST_MODEL_NAME,
        'summary': METADATA['metrics_summary']
    })

@app.route('/api/stats', methods=['GET'])
def get_stats():
    return jsonify(METADATA['metrics_summary'])

def parse_input_payload(data):
    # Hour
    raw_h = data.get('hour', data.get('h', 8))
    hr = int(float(raw_h)) % 24

    # Temperature
    raw_t = data.get('temp', data.get('t', 22.0))
    temp_c = float(raw_t)

    # Humidity
    raw_u = data.get('humidity', data.get('u', 55.0))
    hum_pct = float(raw_u)

    # Wind speed
    raw_w = data.get('windspeed', data.get('w', 12.0))
    wind_kph = float(raw_w)

    # Apparent feeling temperature estimation
    atemp_c = temp_c + 0.33 * (hum_pct / 100.0 * 6.1) - 0.70 * (wind_kph / 3.6)
    atemp_c = float(np.clip(atemp_c, -10.0, 50.0))

    # Weather condition
    # 1: Clear, 2: Cloudy/Mist, 3: Rain/Light snow, 4: Heavy rain
    raw_c = data.get('weather', data.get('c', 1))
    if isinstance(raw_c, str):
        c_map = {'clear': 1, 'cloudy': 2, 'rain': 3, 'heavy rain': 4}
        weathersit = c_map.get(raw_c.strip().lower(), 1)
    else:
        val = float(raw_c)
        if val in [1, 2, 3, 4]:
            weathersit = int(val)
        elif val >= 0.9:
            weathersit = 1
        elif val >= 0.7:
            weathersit = 2
        elif val >= 0.5:
            weathersit = 3
        else:
            weathersit = 4

    # Season
    # 1: Spring, 2: Summer, 3: Fall, 4: Winter
    raw_se = data.get('season', data.get('se', 2))
    if isinstance(raw_se, str):
        s_map = {'spring': 1, 'summer': 2, 'autumn': 3, 'fall': 3, 'winter': 4}
        season = s_map.get(raw_se.strip().lower(), 2)
    else:
        val = float(raw_se)
        if val in [1, 2, 3, 4]:
            season = int(val)
        elif val > 1.1:
            season = 2  # Summer
        elif val > 1.02:
            season = 3  # Autumn
        elif val >= 0.95:
            season = 1  # Spring
        else:
            season = 4  # Winter

    # Month mapped from season
    season_to_month = {1: 4, 2: 7, 3: 10, 4: 1}
    mnth = season_to_month.get(season, 7)

    # Day type
    # workingday (1 or 0), holiday (1 or 0), weekday (0-6)
    raw_wd = data.get('day_type', data.get('wd', 'workingday'))
    if isinstance(raw_wd, str):
        raw_wd_lower = raw_wd.strip().lower()
        if 'work' in raw_wd_lower or raw_wd_lower == '1':
            workingday = 1
            holiday = 0
            weekday = 3  # Wednesday
        elif 'holi' in raw_wd_lower or '0.6' in raw_wd_lower:
            workingday = 0
            holiday = 1
            weekday = 1  # Monday holiday
        else:
            workingday = 0
            holiday = 0
            weekday = 6  # Saturday
    else:
        val = float(raw_wd)
        if val == 1.0:
            workingday = 1
            holiday = 0
            weekday = 3
        elif val <= 0.65:
            workingday = 0
            holiday = 1
            weekday = 1
        else:
            workingday = 0
            holiday = 0
            weekday = 6

    # Features:
    # 'yr', 'hr', 'temp_c', 'hum_pct', 'wind_kph', 'atemp_c',
    # 'weathersit', 'season', 'workingday', 'holiday', 'weekday', 'mnth',
    # 'hr_sin', 'hr_cos', 'is_rush'
    hr_sin = float(np.sin(2 * np.pi * hr / 24.0))
    hr_cos = float(np.cos(2 * np.pi * hr / 24.0))
    is_rush = 1 if (hr in [7, 8, 9, 17, 18, 19] and workingday == 1) else 0

    row = {
        'yr': 1,
        'hr': hr,
        'temp_c': temp_c,
        'hum_pct': hum_pct,
        'wind_kph': wind_kph,
        'atemp_c': atemp_c,
        'weathersit': weathersit,
        'season': season,
        'workingday': workingday,
        'holiday': holiday,
        'weekday': weekday,
        'mnth': mnth,
        'hr_sin': hr_sin,
        'hr_cos': hr_cos,
        'is_rush': is_rush
    }
    return row

@app.route('/api/predict', methods=['POST', 'OPTIONS'])
def predict():
    if request.method == 'OPTIONS':
        return ('', 204)

    payload = request.get_json(force=True, silent=True) or {}
    feature_row = parse_input_payload(payload)
    df_features = pd.DataFrame([feature_row])

    # Select model
    req_model = payload.get('model', BEST_MODEL_NAME)
    active_model = MODELS.get(req_model) or MODELS.get(req_model.lower().replace(' ', '_')) or (MODELS.get(BEST_MODEL_NAME) if BEST_MODEL_NAME in MODELS else (next(iter(MODELS.values())) if MODELS else None))

    # Predict using selected model
    if active_model is not None:
        pred_val = float(np.clip(active_model.predict(df_features)[0], 0, None))
        predicted_rentals = int(round(pred_val))
    else:
        hourly_list = METADATA['metrics_summary']['hourly_avg']
        hr = feature_row['hr']
        comfort = 1 - abs(feature_row['temp_c'] - 23) / 45
        w_mult = {1: 1.0, 2: 0.85, 3: 0.55, 4: 0.25}.get(feature_row['weathersit'], 1.0)
        predicted_rentals = max(0, int(round(hourly_list[hr] * 1.1 * w_mult * max(0.2, comfort))))

    # Also compute comparison across all 5 models
    all_preds = {}
    for m in METADATA['models']:
        name = m['name']
        m_obj = MODELS.get(m['slug']) or MODELS.get(name)
        if m_obj is not None:
            p = float(np.clip(m_obj.predict(df_features)[0], 0, None))
            all_preds[name] = int(round(p))
        else:
            all_preds[name] = predicted_rentals

    ratio = predicted_rentals / max(1, OVERALL_AVG)
    if ratio > 1.35:
        tier = "HIGH DEMAND"
        tier_bg = "rgba(255,176,103,.16)"
        tier_color = "#FFB067"
        description = "Expected demand is well above average. Pre-position extra bikes at commuter hubs and transit stations."
    elif ratio > 0.70:
        tier = "MODERATE DEMAND"
        tier_bg = "rgba(94,234,212,.14)"
        tier_color = "#5EEAD4"
        description = "Expected demand is close to normal. Standard fleet rebalancing and dock availability should hold."
    else:
        tier = "LOW DEMAND"
        tier_bg = "rgba(139,92,246,.18)"
        tier_color = "#C4B5FD"
        description = "Expected demand is below average. Ideal window for fleet maintenance, battery swaps, and redistributions."

    gauge_pct = round(min(100.0, max(2.0, (predicted_rentals / 640.0) * 100.0)), 1)

    return jsonify({
        'prediction': predicted_rentals,
        'model_used': req_model if req_model in MODELS else BEST_MODEL_NAME,
        'model_r2': next((m['r2'] for m in METADATA['models'] if m['name'] == req_model), 0.956),
        'tier': tier,
        'tier_bg': tier_bg,
        'tier_color': tier_color,
        'description': description,
        'gauge_pct': gauge_pct,
        'avg': OVERALL_AVG,
        'peak': METADATA['metrics_summary']['peak_record'],
        'all_models': all_preds,
        'features_used': feature_row
    })

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 8000))
    print(f"Starting VeloCast AI Backend on port {port}...")
    app.run(host='0.0.0.0', port=port, debug=False)
