from flask import Flask, render_template, request
import pickle
import pandas as pd
import os  # for PORT and ENV detection

app = Flask(__name__)

# ----------------------------
# Load model and scaler ONCE
# ----------------------------
with open("model/breast_cancer_model.pkl", "rb") as file:
    model, scaler = pickle.load(file)

FEATURES = [
    "mean radius",
    "mean texture",
    "mean perimeter",
    "mean area",
    "mean smoothness"
]

# ----------------------------
# Home route
# ----------------------------
@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None

    if request.method == "POST":
        # Collect input from form
        values = [
            float(request.form["radius"]),
            float(request.form["texture"]),
            float(request.form["perimeter"]),
            float(request.form["area"]),
            float(request.form["smoothness"]),
        ]

        # Prepare DataFrame and scale
        input_df = pd.DataFrame([values], columns=FEATURES)
        input_scaled = scaler.transform(input_df)

        # Predict
        result = model.predict(input_scaled)[0]
        prediction = "Benign" if result == 1 else "Malignant"

    return render_template("index.html", prediction=prediction)

# ----------------------------
# Main entry point for local testing
# Render uses Gunicorn in production
# ----------------------------
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))  # default for local dev
    env = os.environ.get("ENV", "production")
    debug_mode = env == "development"
    app.run(host="0.0.0.0", port=port, debug=debug_mode)
