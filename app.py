from flask import Flask, render_template, request, jsonify
import tensorflow as tf
import numpy as np

app = Flask(__name__)
MODEL_PATH = "digit_model.keras"
model = None

def load_model():
    global model
    try:
        model = tf.keras.models.load_model(MODEL_PATH)
    except OSError:
        model = None

load_model()

@app.route("/")
def home():
    return render_template("index.html", model_ready=model is not None)

@app.route("/predict", methods=["POST"])
def predict():
    if model is None:
        return jsonify({"error": "Model not found. Run train_model.py first."}), 503

    payload = request.get_json(silent=True) or {}
    pixels = payload.get("pixels")

    if not isinstance(pixels, list) or len(pixels) != 784:
        return jsonify({"error": "Expected exactly 784 pixel values."}), 400

    try:
        image = np.asarray(pixels, dtype=np.float32)
    except (TypeError, ValueError):
        return jsonify({"error": "Invalid pixel data."}), 400

    if not np.isfinite(image).all():
        return jsonify({"error": "Pixel data must be finite."}), 400

    image = np.clip(image, 0.0, 1.0).reshape(1, 28, 28)

    # Support both MLP input (28, 28) and CNN input (28, 28, 1).
    if len(model.input_shape) == 4:
        image = image[..., np.newaxis]

    probabilities = model.predict(image, verbose=0)[0]
    digit = int(np.argmax(probabilities))

    return jsonify({
        "digit": digit,
        "probabilities": [round(float(p) * 100, 2) for p in probabilities]
    })

if __name__ == "__main__":
    app.run(debug=True)
