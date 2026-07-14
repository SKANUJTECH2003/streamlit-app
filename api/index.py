from pathlib import Path
from flask import Flask, request, render_template_string
import joblib
import pandas as pd

app = Flask(__name__)

MODEL_PATH = Path(__file__).resolve().parents[1] / "model.pkl"
model = joblib.load(MODEL_PATH)

FEATURES = [
    "sepal_length",
    "sepal_width",
    "petal_length",
    "petal_width",
]

HTML = """
<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Iris Flower Prediction</title>
  <style>
    body { font-family: Arial, sans-serif; max-width: 700px; margin: 40px auto; padding: 20px; }
    .card { border: 1px solid #ddd; border-radius: 12px; padding: 24px; box-shadow: 0 4px 12px rgba(0,0,0,0.08); }
    h1 { margin-top: 0; }
    form { display: grid; gap: 12px; }
    label { font-weight: 600; }
    input { padding: 10px; border: 1px solid #ccc; border-radius: 8px; }
    button { padding: 10px 16px; border: 0; border-radius: 8px; background: #2563eb; color: white; cursor: pointer; }
    .result { margin-top: 16px; padding: 12px; background: #ecfdf3; border: 1px solid #34d399; border-radius: 8px; }
  </style>
</head>
<body>
  <div class="card">
    <h1>Iris Flower Prediction</h1>
    <p>Enter the flower measurements to predict the species.</p>
    <form method="post">
      <label>Sepal Length</label>
      <input type="number" name="sepal_length" step="0.1" value="5.1" required>
      <label>Sepal Width</label>
      <input type="number" name="sepal_width" step="0.1" value="3.5" required>
      <label>Petal Length</label>
      <input type="number" name="petal_length" step="0.1" value="1.4" required>
      <label>Petal Width</label>
      <input type="number" name="petal_width" step="0.1" value="0.2" required>
      <button type="submit">Predict</button>
    </form>
    {% if prediction %}
      <div class="result">Prediction: <strong>{{ prediction }}</strong></div>
    {% endif %}
  </div>
</body>
</html>
"""

@app.route("/", methods=["GET", "POST"])
def index():
    prediction = None
    if request.method == "POST":
        values = []
        for feature in FEATURES:
            values.append(float(request.form.get(feature, 0)))

        data = pd.DataFrame([values], columns=FEATURES)
        prediction = model.predict(data)[0]

    return render_template_string(HTML, prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)
