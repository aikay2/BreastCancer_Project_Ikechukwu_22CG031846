from flask import Flask, render_template, request
import pickle
import pandas as pd

app = Flask(__name__)

with open("model/breast_cancer_model.pkl", "rb") as file:
    model, scaler = pickle.load(file)

FEATURES = [
    "mean radius",
    "mean texture",
    "mean perimeter",
    "mean area",
    "mean smoothness"
]

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None

    if request.method == "POST":
        values = [
            float(request.form["radius"]),
            float(request.form["texture"]),
            float(request.form["perimeter"]),
            float(request.form["area"]),
            float(request.form["smoothness"]),
        ]

        input_df = pd.DataFrame([values], columns=FEATURES)
        input_scaled = scaler.transform(input_df)

        result = model.predict(input_scaled)[0]
        prediction = "Benign" if result == 1 else "Malignant"

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
