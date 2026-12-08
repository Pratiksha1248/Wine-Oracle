from flask import Flask, render_template, request
import pickle
import pandas as pd
import numpy as np

app = Flask(__name__)

# 🔥 Load model + scaler
model = pickle.load(open('wine_model.pkl', 'rb'))
scaler = pickle.load(open('scaler.pkl', 'rb'))

# Feature order (MUST match training)
columns = [
    "fixed acidity","volatile acidity","citric acid","residual sugar",
    "chlorides","free sulfur dioxide","total sulfur dioxide",
    "density","pH","sulphates","alcohol"
]

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:

        # 📥 INPUT
        features = [
            float(request.form['f1']),
            float(request.form['f2']),
            float(request.form['f3']),
            float(request.form['f4']),
            float(request.form['f5']),
            float(request.form['f6']),
            float(request.form['f7']),
            float(request.form['f8']),
            float(request.form['f9']),
            float(request.form['f10']),
            float(request.form['f11'])
        ]

        # 📊 DataFrame + scaling
        final_features = pd.DataFrame([features], columns=columns)
        final_features_scaled = scaler.transform(final_features)

        # 🎯 MODEL PREDICTION
        pred = model.predict(final_features_scaled)[0]
        proba = model.predict_proba(final_features_scaled)[0]
        confidence = round(max(proba) * 100, 2)

        # --------------------------
        # 🏷️ BASIC QUALITY LABEL
        # --------------------------
        if pred == 0:
            quality = "☠️ LOW QUALITY WINE"
            detail = "Poor structural balance with flaws in acidity and composition."
            profile = "Weak body, unstable composition."
            market = "Needs refinement."
        else:
            quality = "🍷 GOOD QUALITY WINE"
            detail = "Well-balanced composition with good stability."
            profile = "Smooth and stable."
            market = "Mid to premium market."


        contributions = {
            "Alcohol": round(features[10] * 0.1, 2),
            "Acidity": round(-features[1] * 0.2, 2),
            "Sulphates": round(features[9] * 0.15, 2)
        }

        # --------------------------
        # RETURN
        # --------------------------
        return render_template(
            'result.html',
            quality=quality,
            detail=detail,
            profile=profile,
            
            confidence=confidence,
        
            contributions=contributions,
            features=features
        )

    except Exception as e:
        return str(e)


if __name__ == "__main__":
    app.run(debug=True)