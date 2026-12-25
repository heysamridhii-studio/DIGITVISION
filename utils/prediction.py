"""
prediction.py
-------------
Loads the trained ANN (only once) and runs predictions.
The model file is NOT retrained or modified.
"""

from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf

MODEL_PATH = Path(__file__).resolve().parent.parent / "ann_model.keras"


@st.cache_resource(show_spinner="Loading ANN model...")
def load_model():
    """Load ann_model.keras once and keep it in memory (Streamlit cache)."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH}")
    return tf.keras.models.load_model(MODEL_PATH, compile=False)


def predict_digits(model, images):
    """Predict a list of 28x28 arrays (values 0-1) in a single model call.

    Returns a list of dictionaries:
        digit          - predicted class (0-9)
        confidence     - model probability of that class, in percent
        probabilities  - array with the 10 class probabilities
    """
    batch = np.array(images, dtype="float32").reshape(-1, 28, 28)
    probabilities = model(batch, training=False).numpy()   # softmax output of the ANN

    results = []
    for row in probabilities:
        digit = int(np.argmax(row))
        results.append({
            "digit": digit,
            "confidence": float(row[digit]) * 100.0,
            "probabilities": row,
        })
    return results


def predict_digit(model, image):
    """Predict one 28x28 array (values 0-1)."""
    return predict_digits(model, [image])[0]
