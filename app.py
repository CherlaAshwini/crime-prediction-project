import warnings
warnings.filterwarnings("ignore")
from flask import Flask, render_template, jsonify, request
from preprocessing.clean_data import load_and_clean_data
from prediction.predict import predict_risk
from graph.build_graph import build_crime_graph, get_graph_hotspots
import datetime

app = Flask(__name__)

# Load dataset
try:
    df = load_and_clean_data("data/crime_data.csv")
    #print(df)
except Exception as e:
    print("Error loading dataset:", e)
    df = None

# Build graph network
crime_graph = build_crime_graph(df)

# Precompute statistics
location_counts = df.groupby('location').size()
peak_hour_value = int(df['hour'].dropna().mode()[0])

@app.route('/')
def dashboard():
    return render_template("dashboard.html")


# SYSTEM HEALTH
@app.route('/health')
def health():
    return jsonify({"status": "Crime Prediction API running"})


# MODEL INFORMATION
@app.route('/model_info')
def model_info():
    return jsonify({
        "model": "Random Forest",
        "features": ["hour", "day"],
        "dataset": "Chicago Crime Dataset"
    })


# KPI METRICS
@app.route('/kpi_metrics')
def kpi_metrics():

    total_crimes = len(df)

    high_threshold = location_counts.quantile(0.75)

    high_risk_areas = (location_counts >= high_threshold).sum()

    peak_hour = int(peak_hour_value)

    return jsonify({
        "total_crimes": int(total_crimes),
        "high_risk_areas": int(high_risk_areas),
        "peak_hour": str(peak_hour).zfill(2) + ":00"
    })


# CRIME ALERT
@app.route('/crime_alert')
def crime_alert():

    if location_counts.max() > 20:
        alert = "🚨 ALERT: High crime activity detected in some areas."
    else:
        alert = "✅ Crime levels stable."

    return jsonify({"alert": alert})


# HOTSPOTS FOR MAP
@app.route('/hotspots')
def hotspots():

    results = []

    location_data = df.groupby(
        ['location', 'latitude', 'longitude']
    ).size().reset_index(name='crime_count')

    location_data = location_data.sort_values(
        by='crime_count',
        ascending=False
    ).head(80)

    high_threshold = location_data['crime_count'].quantile(0.75)
    medium_threshold = location_data['crime_count'].quantile(0.45)

    for _, row in location_data.iterrows():

        count = row['crime_count']

        if count >= high_threshold:
            color = "red"
            radius = 700

        elif count >= medium_threshold:
            color = "yellow"
            radius = 450

        else:
            continue

        results.append({
            "lat": float(row['latitude']),
            "lon": float(row['longitude']),
            "color": color,
            "count": int(count),
            "radius": radius
        })

    return jsonify(results)


# GRAPH ML HOTSPOTS
@app.route('/graph_hotspots')
def graph_hotspots():

    hotspots = get_graph_hotspots(crime_graph)

    return jsonify(hotspots)


# FUTURE CRIME PREDICTION
@app.route('/predict_future')
def predict_future():

    now = datetime.datetime.now()

    next_hour = (now.hour + 1) % 24
    day = now.weekday()

    risk, score = predict_risk(next_hour, day)

    return jsonify({
        "risk": risk,
        "confidence": score
    })


# LOCATION RISK
@app.route('/predict_location', methods=['POST'])
def predict_location():

    data = request.get_json()

    if not data:
        return jsonify({"error": "Invalid request"}), 400

    lat = float(data['lat'])
    lon = float(data['lon'])

    temp_df = df.copy()

    temp_df['distance'] = (
        (temp_df['latitude'] - lat) ** 2 +
        (temp_df['longitude'] - lon) ** 2
    ) ** 0.5

    nearby = temp_df[temp_df['distance'] < 0.01]

    crime_count = len(nearby)

    if crime_count >= 30:
        risk = "High"
    elif crime_count >= 10:
        risk = "Medium"
    else:
        risk = "Low"

    return jsonify({
        "risk": risk,
        "nearby_crimes": crime_count
    })


# CRIME STATISTICS
@app.route('/crime_stats')
def crime_stats():

    crime_counts = df['crime_type'].value_counts().head(10)

    return jsonify({
        "labels": crime_counts.index.tolist(),
        "values": crime_counts.values.tolist()
    })


# TOP CRIMES
@app.route('/top_crimes')
def top_crimes():

    top = df['crime_type'].value_counts().head(5)

    return jsonify({
        "labels": top.index.tolist(),
        "values": top.values.tolist()
    })


# CRIME TREND BY HOUR
@app.route('/crime_trend')
def crime_trend():

    trend = df.groupby('hour').size().reset_index(name='count')

    return jsonify({
        "labels": trend['hour'].tolist(),
        "values": trend['count'].tolist()
    })


# CRIME BY DAY
@app.route('/crime_by_day')
def crime_by_day():

    day_names = [
        "Monday", "Tuesday", "Wednesday",
        "Thursday", "Friday", "Saturday", "Sunday"
    ]

    trend = df.groupby('day').size().reset_index(name='count')

    labels = [day_names[int(d)] for d in trend['day']]

    return jsonify({
        "labels": labels,
        "values": trend['count'].tolist()
    })


# SMART PATROL SYSTEM
@app.route('/patrol_zones')
def patrol_zones():

    high_risk = location_counts[
        location_counts > location_counts.quantile(0.75)
    ]

    zones = len(high_risk)

    return jsonify({
        "zones": int(zones)
    })


# LIVE CRIME STREAM
@app.route('/live_crimes')
def live_crimes():

    sample_size = min(10, len(df))
    sample = df.sample(sample_size)

    crimes = []

    for _, row in sample.iterrows():

        crimes.append({
            "type": row['crime_type'],
            "lat": float(row['latitude']),
            "lon": float(row['longitude']),
            "hour": int(row['hour'])
        })

    return jsonify(crimes)


# 24-HOUR FORECAST
@app.route('/forecast_24h')
def forecast_24h():

    now = datetime.datetime.now()
    current_day = now.weekday()

    hours = []
    risks = []

    for i in range(24):

        hour = (now.hour + i) % 24

        risk, score = predict_risk(hour, current_day)

        hours.append(str(hour) + ":00")
        risks.append(score)

    return jsonify({
        "labels": hours,
        "values": risks
    })



if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)