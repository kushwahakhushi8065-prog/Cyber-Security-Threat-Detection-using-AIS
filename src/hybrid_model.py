
# ============================================
# CYBER SECURITY THREAT DETECTION USING AIS
# HYBRID MODEL: RANDOM FOREST + AIS
# ============================================

import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix
)


# ============================================
# 1. PROJECT PATHS
# ============================================

BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_DIR = BASE_DIR / "output"
MODEL_DIR = BASE_DIR / "models"

OUTPUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)


# ============================================
# 2. LOAD EXISTING MODELS AND DATA
# ============================================

def load_hybrid_data():

    X_test = np.load(OUTPUT_DIR / "X_test.npy")
    y_test = np.load(OUTPUT_DIR / "y_test.npy")

    random_forest = joblib.load(
        MODEL_DIR / "random_forest_model.pkl"
    )

    label_encoder = joblib.load(
        MODEL_DIR / "label_encoder.pkl"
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

    classes = list(label_encoder.classes_)

    if "BENIGN" not in classes:
        raise ValueError("BENIGN class not found!")

    benign_index = classes.index("BENIGN")

    print("Hybrid Data Loaded Successfully!")
    print("Testing Data:", X_test.shape)
    print("Number of Features:", X_test.shape[1])
    print("Number of AIS Detectors:", len(detectors))
    print("Detection Radius:", detection_radius)

    return (
        X_test,
        y_test,
        random_forest,
        label_encoder,
        ais_scaler,
        detectors,
        detection_radius,
        benign_index
    )


# ============================================
# 3. BUILD AIS DETECTOR MODEL
# ============================================

def build_ais_model(detectors):

    detector_model = NearestNeighbors(
        n_neighbors=1,
        algorithm="brute",
        n_jobs=-1
    )

    detector_model.fit(detectors)

    print("\nAIS Detector Model Loaded Successfully!")

    return detector_model


# ============================================
# 4. RANDOM FOREST PREDICTION
# ============================================

def get_ml_predictions(
    random_forest,
    X_test,
    benign_index
):

    print("\nGenerating Random Forest Predictions...")

    ml_predictions = random_forest.predict(X_test)

    # BENIGN = 0
    # Other classes = MALICIOUS (1)

    ml_binary = (
        ml_predictions != benign_index
    ).astype(int)

    print("Random Forest Predictions Completed!")

    return ml_predictions, ml_binary


# ============================================
# 5. AIS ANOMALY DETECTION
# ============================================

def get_ais_predictions(
    detector_model,
    ais_scaler,
    X_test,
    detection_radius,
    batch_size=10000
):

    print("\nGenerating AIS Predictions...")

    predictions = []

    for start in range(0, len(X_test), batch_size):

        end = min(start + batch_size, len(X_test))

        batch = X_test[start:end]

        # Normalize test data
        batch_scaled = ais_scaler.transform(batch)

        # Find nearest AIS detector
        distances, _ = detector_model.kneighbors(
            batch_scaled,
            return_distance=True
        )

        # Detector matching = Malicious
        batch_predictions = (
            distances.ravel() <= detection_radius
        ).astype(int)

        predictions.extend(batch_predictions)

    ais_predictions = np.array(
        predictions,
        dtype=int
    )

    print("AIS Predictions Completed!")

    return ais_predictions


# ============================================
# 6. HYBRID DECISION MAKING
# ============================================

def combine_predictions(
    ml_predictions,
    ais_predictions
):

    print("\nCombining ML and AIS Predictions...")

    # Security-focused OR decision rule
    # Either model detects malicious traffic
    # Final prediction = MALICIOUS (1)

    hybrid_predictions = np.logical_or(
        ml_predictions,
        ais_predictions
    ).astype(int)

    print("Hybrid Predictions Generated!")

    return hybrid_predictions


# ============================================
# 7. EVALUATE HYBRID MODEL
# ============================================

def evaluate_hybrid_model(
    y_test,
    hybrid_predictions,
    benign_index
):

    y_actual = (
        y_test != benign_index
    ).astype(int)

    accuracy = accuracy_score(
        y_actual,
        hybrid_predictions
    )

    precision = precision_score(
        y_actual,
        hybrid_predictions,
        zero_division=0
    )

    recall = recall_score(
        y_actual,
        hybrid_predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_actual,
        hybrid_predictions,
        zero_division=0
    )

    print("\n========== HYBRID MODEL PERFORMANCE ==========")

    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")

    # Classification Report
    report = classification_report(
        y_actual,
        hybrid_predictions,
        labels=[0, 1],
        target_names=["BENIGN", "MALICIOUS"],
        output_dict=True,
        zero_division=0
    )

    print("\nClassification Report:")

    print(
        classification_report(
            y_actual,
            hybrid_predictions,
            labels=[0, 1],
            target_names=["BENIGN", "MALICIOUS"],
            zero_division=0
        )
    )

    report_df = pd.DataFrame(report).transpose()

    report_df.to_csv(
        OUTPUT_DIR / "hybrid_classification_report.csv"
    )

    # Confusion Matrix
    cm = confusion_matrix(
        y_actual,
        hybrid_predictions,
        labels=[0, 1]
    )

    print("Confusion Matrix:")
    print(cm)

    cm_df = pd.DataFrame(
        cm,
        index=["Actual BENIGN", "Actual MALICIOUS"],
        columns=["Predicted BENIGN", "Predicted MALICIOUS"]
    )

    cm_df.to_csv(
        OUTPUT_DIR / "hybrid_confusion_matrix.csv"
    )

    # Save predictions
    np.save(
        OUTPUT_DIR / "hybrid_predictions.npy",
        hybrid_predictions
    )

    np.save(
        OUTPUT_DIR / "hybrid_actual.npy",
        y_actual
    )

    print("\nHybrid Evaluation Results Saved Successfully!")


# ============================================
# 8. SAVE HYBRID MODEL
# ============================================

def save_hybrid_model(
    random_forest,
    ais_scaler,
    detectors,
    detection_radius
):

    hybrid_model = {
        "random_forest": random_forest,
        "ais_scaler": ais_scaler,
        "ais_detectors": detectors,
        "detection_radius": detection_radius,
        "decision_rule": "OR"
    }

    model_path = MODEL_DIR / "hybrid_model.pkl"

    joblib.dump(
        hybrid_model,
        model_path
    )

    print("\nHybrid Model Saved Successfully!")
    print("Location:", model_path)


# ============================================
# 9. COMPLETE HYBRID PIPELINE
# ============================================

def run_hybrid_pipeline():

    print("\nHYBRID MODEL EXECUTION STARTED!")

    # Step 1: Load existing models and data

    (
        X_test,
        y_test,
        random_forest,
        label_encoder,
        ais_scaler,
        detectors,
        detection_radius,
        benign_index
    ) = load_hybrid_data()

    # Step 2: Build AIS detector model

    detector_model = build_ais_model(detectors)

    # Step 3: Random Forest predictions

    ml_predictions, ml_binary = get_ml_predictions(
        random_forest,
        X_test,
        benign_index
    )

    # Step 4: AIS predictions

    ais_predictions = get_ais_predictions(
        detector_model,
        ais_scaler,
        X_test,
        detection_radius
    )

    # Step 5: Combine both predictions

    hybrid_predictions = combine_predictions(
        ml_binary,
        ais_predictions
    )

    # Step 6: Evaluate hybrid model

    evaluate_hybrid_model(
        y_test,
        hybrid_predictions,
        benign_index
    )

    # Step 7: Save hybrid model

    save_hybrid_model(
        random_forest,
        ais_scaler,
        detectors,
        detection_radius
    )

    print("\n========== HYBRID PIPELINE COMPLETED ==========")


# ============================================
# 10. MAIN EXECUTION
# ============================================

if __name__ == "__main__":

    run_hybrid_pipeline()
