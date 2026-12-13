
import json
import os
from pathlib import Path

from flask import Flask, jsonify, request
from PIL import Image, UnidentifiedImageError

from model import load_model


app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent

METRICS_PATH = Path(
    os.getenv("METRICS_PATH", str(BASE_DIR / "metrics.json"))
)


def read_metrics():

    if not METRICS_PATH.exists():
        raise FileNotFoundError(
            f"Metrics file not found: {METRICS_PATH}"
        )

    with open(METRICS_PATH, "r") as file:
        return json.load(file)


@app.route("/", methods=["GET"])
def home():

    return jsonify({
        "application": "Food101 Image Classification API",
        "student_id": "FA23-BCS-144",
        "status": "running",
        "endpoints": [
            "/accuracy",
            "/predict"
        ]
    })


@app.route("/health", methods=["GET"])
def health():

    return jsonify({
        "status": "healthy"
    })


@app.route("/accuracy", methods=["GET"])
def accuracy():

    try:
        metrics = read_metrics()

        return jsonify({
            "accuracy": metrics["accuracy"],
            "model_version": metrics["model_version"],
            "trained_on_batch": metrics["trained_on_batch"],
            "gpus": metrics["gpus"],
            "train_minutes": metrics["train_minutes"],
            "student_id": metrics["student_id"]
        }), 200

    except (FileNotFoundError, KeyError, json.JSONDecodeError) as error:

        return jsonify({
            "error": str(error)
        }), 500


@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:

        return jsonify({
            "error": "Please upload an image using the 'image' field."
        }), 400

    uploaded_file = request.files["image"]

    if not uploaded_file.filename:

        return jsonify({
            "error": "No image selected."
        }), 400

    try:

        image = Image.open(uploaded_file.stream).convert("RGB")

        classifier = load_model()

        result = classifier.predict(image)

        return jsonify(result), 200

    except (UnidentifiedImageError, OSError):

        return jsonify({
            "error": "The uploaded file is not a valid image."
        }), 400

    except Exception as error:

        app.logger.exception("Prediction failed")

        return jsonify({
            "error": "Prediction failed.",
            "details": str(error)
        }), 500


if __name__ == "__main__":

    app.run(
        host="0.0.0.0",
        port=int(os.getenv("PORT", 5000)),
        debug=False
    )
