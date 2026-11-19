
# ==================================================
# CYBER SECURITY THREAT DETECTION USING AIS
# MODEL PERFORMANCE COMPARISON
# Random Forest vs AIS vs Hybrid Model
# ==================================================

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score
)


# ==================================================
# 1. PROJECT PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_DIR = BASE_DIR / "output"
MODEL_DIR = BASE_DIR / "models"

OUTPUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)


# ==================================================
# 2. LOAD TEST DATA AND MODELS
# ==================================================

def load_data_and_models():

    X_test = np.load(OUTPUT_DIR / "X_test.npy")
    y_test = np.load(OUTPUT_DIR / "y_test.npy")

    random_forest = joblib.load(
        MODEL_DIR / "random_forest_model.pkl"
    )

    ais_scaler = joblib.load(
        MODEL_DIR / "ais_scaler.pkl"
    )

    detectors = np.load(
        MODEL_DIR / "ais_detectors.npy"
    )

    detection_radius = joblib.load(
        MODEL_DIR / "ais_detection_radius.pkl"
    )

    label_encoder = joblib.load(
        MODEL_DIR / "label_encoder.pkl"
    )

    classes = list(label_encoder.classes_)

    if "BENIGN" not in classes:
        raise ValueError("BENIGN class not found!")

    benign_index = classes.index("BENIGN")

    print("Data and Models Loaded Successfully!")
    print("Testing Data:", X_test.shape)

    return (
        X_test,
        y_test,
        random_forest,
        ais_scaler,
        detectors,
        detection_radius,
        benign_index
    )


# ==================================================
# 3. RANDOM FOREST PREDICTIONS
# ==================================================

def get_random_forest_predictions(
    model,
    X_test,
    benign_index
):

    print("\nGenerating Random Forest Predictions...")

    predictions = model.predict(X_test)

    binary_predictions = (
        predictions != benign_index
    ).astype(int)

    return binary_predictions


# ==================================================
# 4. AIS PREDICTIONS
# ==================================================

def get_ais_predictions(
    X_test,
    scaler,
    detectors,
    detection_radius,
    batch_size=10000
):

    print("\nGenerating AIS Predictions...")

    detector_model = NearestNeighbors(
        n_neighbors=1,
        algorithm="brute",
        n_jobs=-1
    )

    detector_model.fit(detectors)

    predictions = []

    for start in range(0, len(X_test), batch_size):

        end = min(start + batch_size, len(X_test))

        batch = X_test[start:end]

        batch_scaled = scaler.transform(batch)

        distances, _ = detector_model.kneighbors(
            batch_scaled,
            return_distance=True
        )

        batch_predictions = (
            distances.ravel() <= detection_radius
        ).astype(int)

        predictions.extend(batch_predictions)

    return np.array(predictions, dtype=int)


# ==================================================
# 5. HYBRID PREDICTIONS
# ==================================================

def get_hybrid_predictions(
    ml_predictions,
    ais_predictions
):

    print("\nGenerating Hybrid Predictions...")

    predictions = np.logical_or(
        ml_predictions,
        ais_predictions
    ).astype(int)

    return predictions


# ==================================================
# 6. CALCULATE PERFORMANCE METRICS
# ==================================================

def calculate_metrics(
    y_actual,
    predictions,
    model_name
):

    return {
        "Model": model_name,

        "Accuracy": accuracy_score(
            y_actual, predictions
        ),

        "Precision": precision_score(
            y_actual, predictions,
            zero_division=0
        ),

        "Recall": recall_score(
            y_actual, predictions,
            zero_division=0
        ),

        "F1 Score": f1_score(
            y_actual, predictions,
            zero_division=0
        )
    }


# ==================================================
# 7. COMPARE ALL MODELS
# ==================================================

def compare_models(
    y_actual,
    ml_predictions,
    ais_predictions,
    hybrid_predictions
):

    print("\nCalculating Model Performance...")

    results = []

    results.append(
        calculate_metrics(
            y_actual,
            ml_predictions,
            "Random Forest"
        )
    )

    results.append(
        calculate_metrics(
            y_actual,
            ais_predictions,
            "AIS"
        )
    )

    results.append(
        calculate_metrics(
            y_actual,
            hybrid_predictions,
            "Hybrid Model"
        )
    )

    comparison_df = pd.DataFrame(results)

    comparison_df.to_csv(
        OUTPUT_DIR / "model_comparison.csv",
        index=False
    )

    print("\n========== MODEL COMPARISON ==========")

    print(
        comparison_df.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    print("\nModel Comparison Report Saved!")

    return comparison_df


# ==================================================
# 8. GENERATE COMPARISON GRAPH
# ==================================================

def plot_model_comparison(comparison_df):

    print("\nGenerating Performance Comparison Graph...")

    metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score"
    ]

    plot_df = comparison_df.set_index("Model")[metrics]

    ax = plot_df.plot(
        kind="bar",
        figsize=(11, 6),
        width=0.75
    )

    ax.set_title(
        "Performance Comparison of Cyber Threat Detection Models"
    )

    ax.set_xlabel("Models")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.1)

    ax.legend(
        title="Performance Metrics"
    )

    ax.grid(
        axis="y",
        linestyle="--",
        alpha=0.4
    )

    plt.xticks(rotation=0)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "model_comparison.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("Comparison Graph Saved Successfully!")


# ==================================================
# 9. COMPLETE COMPARISON PIPELINE
# ==================================================

def run_comparison():

    print("\nMODEL COMPARISON STARTED!")

    # Load data and models

    (
        X_test,
        y_test,
        random_forest,
        ais_scaler,
        detectors,
        detection_radius,
        benign_index
    ) = load_data_and_models()

    # Convert actual labels into binary format

    y_actual = (
        y_test != benign_index
    ).astype(int)

    # Random Forest

    ml_predictions = get_random_forest_predictions(
        random_forest,
        X_test,
        benign_index
    )

    # AIS

    ais_predictions = get_ais_predictions(
        X_test,
        ais_scaler,
        detectors,
        detection_radius
    )

    # Hybrid

    hybrid_predictions = get_hybrid_predictions(
        ml_predictions,
        ais_predictions
    )

    # Compare performance

    comparison_df = compare_models(
        y_actual,
        ml_predictions,
        ais_predictions,
        hybrid_predictions
    )

    # Generate graph

    plot_model_comparison(comparison_df)

    print("\n========== COMPARISON COMPLETED ==========")


# ==================================================
# 10. MAIN EXECUTION
# ==================================================

if __name__ == "__main__":

    run_comparison()
