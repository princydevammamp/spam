import os
import json
import pickle
from pathlib import Path

import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
from flask import Flask, jsonify, render_template, request

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
MAX_LEN = 100
app = Flask(__name__)

_loaded = {}

def load_artifacts(model_name):
    if model_name in _loaded:
        return _loaded[model_name]
    model_path = MODEL_DIR / f"{model_name}.keras"
    if not model_path.exists():
        raise FileNotFoundError(f"{model_name} model is not trained yet. Run python train.py first.")
    model = tf.keras.models.load_model(model_path, compile=False, custom_objects={"KerasLayer": hub.KerasLayer})
    tokenizer = None
    if model_name in ("dense_embedding", "bilstm"):
        tok_path = MODEL_DIR / "tokenizer.pkl"
        if not tok_path.exists():
            raise FileNotFoundError("Tokenizer not found. Run python train.py first.")
        with open(tok_path, "rb") as f:
            tokenizer = pickle.load(f)
    _loaded[model_name] = (model, tokenizer)
    return _loaded[model_name]

def predict_message(message, model_name):
    model, tokenizer = load_artifacts(model_name)
    if model_name == "use":
        values = np.asarray([message], dtype=object)
    else:
        sequence = tokenizer.texts_to_sequences([message])
        values = tf.keras.preprocessing.sequence.pad_sequences(
            sequence, maxlen=MAX_LEN, padding="post", truncating="post"
        )
    probability = float(np.asarray(model.predict(values, verbose=0)).reshape(-1)[0])
    label = "SPAM" if probability >= 0.5 else "HAM"
    confidence = probability if label == "SPAM" else 1.0 - probability
    return {"label": label, "confidence": round(confidence * 100, 2),
            "spam_probability": round(probability * 100, 2), "model": model_name}

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/api/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or {}
    message = str(payload.get("message", "")).strip()
    model_name = str(payload.get("model", "bilstm"))
    if not message:
        return jsonify({"error": "Please enter an SMS message."}), 400
    if len(message) > 5000:
        return jsonify({"error": "Message is too long (maximum 5,000 characters)."}), 400
    if model_name not in {"dense_embedding", "bilstm", "use"}:
        return jsonify({"error": "Choose a valid model."}), 400
    try:
        return jsonify(predict_message(message, model_name))
    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 503
    except Exception as exc:
        app.logger.exception("Prediction failed")
        return jsonify({"error": "Prediction failed. Check that the model artifacts are valid."}), 500

@app.route("/api/models")
def models():
    results = {}
    metrics_path = MODEL_DIR / "metrics.json"
    if metrics_path.exists():
        with open(metrics_path, encoding="utf-8") as f:
            results = json.load(f)
    return jsonify(results)

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=True)
