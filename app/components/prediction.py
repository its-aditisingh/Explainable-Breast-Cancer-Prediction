
import joblib
import json

from pathlib import Path

import pandas as pd

import sys
import sklearn
import joblib
import numpy
import scipy

print("\n========== DEPLOYMENT ENVIRONMENT ==========")
print("Python:", sys.version)
print("Scikit-learn:", sklearn.__version__)
print("Joblib:", joblib.__version__)
print("NumPy:", numpy.__version__)
print("SciPy:", scipy.__version__)
print("============================================\n")
BASE_DIR = Path(__file__).resolve().parents[2]
MODEL_DIR = BASE_DIR / "models"


MODEL_FILES = {
    "Logistic Regression": "logistic_regression.pkl",
    "SVM": "svm_model.pkl",
    "HistGradientBoosting": "hist_gradient_boosting.pkl"
}


def load_metadata():

    metadata_path = MODEL_DIR / "model_metadata.json"

    with open(metadata_path, "r") as file:
        return json.load(file)



def load_models():
    loaded_models = {}

    for model_name, filename in MODEL_FILES.items():
        model_file = MODEL_DIR / filename

        if not model_file.exists():
            raise FileNotFoundError(
                f"Model file not found: {model_file}"
            )

        try:
            print(f"Loading model: {model_name}")
            loaded_models[model_name] = joblib.load(model_file)
            print(f"Successfully loaded: {model_name}")

        except Exception as e:
            raise RuntimeError(
                f"FAILED MODEL: {model_name}\n"
                f"FILE: {filename}\n"
                f"ERROR: {type(e).__name__}: {e}"
            ) from e

    return loaded_models



def predict_all_models(input_data, models, metadata):

    feature_names = metadata["feature_names"]

    input_df = pd.DataFrame(
        [input_data],
        columns=feature_names
    )

    results = []

    for model_name, model in models.items():

        probabilities = model.predict_proba(input_df)[0]

        malignant_probability = float(probabilities[1])

        threshold = metadata["prediction_thresholds"].get(
            model_name, 0.50
        )

        prediction = int(
            malignant_probability >= threshold
        )

        results.append({
            "Model": model_name,
            "Prediction": (
                "Malignant" if prediction == 1 else "Benign"
            ),
            "Benign Probability": float(probabilities[0]),
            "Malignant Probability": malignant_probability,
            "Threshold": threshold
        })

    return pd.DataFrame(results)
