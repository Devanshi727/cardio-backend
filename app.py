from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import numpy as np

app = Flask(__name__)
CORS(app)

# ===============================
# LOAD MODEL & SCALER
# ===============================
model = joblib.load("cardio_model.pkl")
scaler = joblib.load("scaler.pkl")


# ===============================
# WHO-BASED MAPPING FUNCTIONS
# ===============================

def map_glucose(glucose_mg):
    if glucose_mg < 110:
        return 0, 0
    elif 110 <= glucose_mg < 126:
        return 1, 0
    else:
        return 0, 1


def map_cholesterol(chol_mg):
    if chol_mg < 200:
        return 0, 0
    elif 200 <= chol_mg < 240:
        return 1, 0
    else:
        return 0, 1


def map_bp(ap_hi, ap_lo):
    systolic_pressure_1 = 1 if ap_hi >= 140 else 0
    dyatolic_pressure_1 = 1 if ap_lo >= 90 else 0
    return systolic_pressure_1, dyatolic_pressure_1


def map_bmi_groups(height_cm, weight_kg):
    bmi = weight_kg / ((height_cm / 100) ** 2)

    bmi_group_1 = 1 if bmi < 18.5 else 0
    bmi_group_2 = 1 if 18.5 <= bmi < 25 else 0
    bmi_group_3 = 1 if 25 <= bmi < 30 else 0
    bmi_group_4 = 1 if bmi >= 30 else 0

    return bmi, (bmi_group_1, bmi_group_2, bmi_group_3, bmi_group_4)


# ===============================
# HEALTH CHECK (OPTIONAL)
# ===============================
@app.route("/", methods=["GET"])
def health_check():
    return jsonify({"status": "API is running"})


# ===============================
# PREDICTION API
# ===============================
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        age_year = int(data["age_year"])
        gender = int(data["gender"])
        height = float(data["height"])
        weight = float(data["weight"])
        ap_hi = float(data["ap_hi"])
        ap_lo = float(data["ap_lo"])
        smoke = int(data["smoke"])
        alco = int(data["alco"])
        active = int(data["active"])
        glucose_mg = float(data["glucose"])
        cholesterol_mg = float(data["cholesterol"])

        if ap_hi <= ap_lo:
            return jsonify({"error": "Systolic BP must be greater than Diastolic BP"}), 400

        cholesterol_2, cholesterol_3 = map_cholesterol(cholesterol_mg)
        gluc_2, gluc_3 = map_glucose(glucose_mg)
        systolic_pressure_1, dyatolic_pressure_1 = map_bp(ap_hi, ap_lo)

        bmi, (bmi_group_1, bmi_group_2, bmi_group_3, bmi_group_4) = map_bmi_groups(height, weight)

        if bmi < 10 or bmi > 60:
            return jsonify({"error": "Invalid BMI value"}), 400

        x = np.array([[ 
            age_year, gender, height, weight,
            ap_hi, ap_lo, smoke, alco, active,
            bmi,
            cholesterol_2, cholesterol_3,
            gluc_2, gluc_3,
            systolic_pressure_1, dyatolic_pressure_1,
            bmi_group_1, bmi_group_2, bmi_group_3, bmi_group_4
        ]])

        x_scaled = scaler.transform(x)
        probability = model.predict_proba(x_scaled)[0][1]

        if probability >= 0.7:
            risk = "High Risk"
        elif probability >= 0.45:
            risk = "Moderate Risk"
        else:
            risk = "Low Risk"

        return jsonify({
            "risk": risk,
            "probability": round(float(probability), 3)
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    app.run()
