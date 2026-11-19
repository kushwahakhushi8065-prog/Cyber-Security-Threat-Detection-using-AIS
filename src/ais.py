
import numpy as np
import pandas as pd
import joblib

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.neighbors import NearestNeighbors

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)


# ============================================
# 1. PROJECT PATHS AND CONFIGURATION
# ============================================

BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_DIR = BASE_DIR / "output"
MODEL_DIR = BASE_DIR / "models"

OUTPUT_DIR.mkdir(exist_ok=True)
MODEL_DIR.mkdir(exist_ok=True)

DETECTOR_COUNT = 500
NORMAL_SAMPLE_SIZE = 5000
SELF_RADIUS = 2.0
MAX_CANDIDATES = 20000
BATCH_SIZE = 10000
RANDOM_STATE = 42


# ============================================
# 2. LOAD PREPROCESSED DATA
# ============================================

def load_data():

    X_train = np.load(OUTPUT_DIR / "X_train.npy")
    X_test = np.load(OUTPUT_DIR / "X_test.npy")

    y_train = np.load(OUTPUT_DIR / "y_train.npy")
    y_test = np.load(OUTPUT_DIR / "y_test.npy")

    label_encoder = joblib.load(
        MODEL_DIR / "label_encoder.pkl"
    )

    classes = list(label_encoder.classes_)

    if "BENIGN" not in classes:
        raise ValueError("BENIGN class not found!")

    benign_index = classes.index("BENIGN")

    if X_train.shape[1] != X_test.shape[1]:
        raise ValueError("Training and testing features do not match!")

    if len(X_train) != len(y_train):
        raise ValueError("Training data and labels have different lengths!")

    if len(X_test) != len(y_test):
        raise ValueError("Testing data and labels have different lengths!")

    print("\nAIS DATA LOADED SUCCESSFULLY")

    print("Training Data:", X_train.shape)
    print("Testing Data:", X_test.shape)
    print("Number of Classes:", len(classes))
    print("BENIGN Class Index:", benign_index)

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        benign_index
    )


# ============================================
# 3. SPLIT TRAINING DATA
# ============================================

def split_training_data(X_train, y_train):

    X_fit, X_val, y_fit, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.15,
        random_state=RANDOM_STATE,
        stratify=y_train
    )

    print("\nTRAINING AND VALIDATION SPLIT")

    print("Detector Training Data:", X_fit.shape)
    print("Validation Data:", X_val.shape)

    return X_fit, X_val, y_fit, y_val


# ============================================
# 4. PREPARE NORMAL TRAFFIC
# ============================================

def prepare_normal_data(X_fit, y_fit, benign_index):

    normal_data = X_fit[y_fit == benign_index]

    sample_size = min(
        NORMAL_SAMPLE_SIZE,
        len(normal_data)
    )

    if sample_size == 0:
        raise ValueError("No BENIGN training samples found!")

    rng = np.random.default_rng(RANDOM_STATE)

    indices = rng.choice(
        len(normal_data),
        size=sample_size,
        replace=False
    )

    normal_data = normal_data[indices]

    print("\nNORMAL TRAFFIC PREPARED")
    print("Normal Samples:", normal_data.shape)

    return normal_data


# ============================================
# 5. NORMALIZE DATA
# ============================================

def normalize_data(normal_data, X_val, X_test):

    scaler = MinMaxScaler()

    # Fit scaler only on normal training samples
    normal_scaled = scaler.fit_transform(normal_data)

    X_val_scaled = scaler.transform(X_val)

    X_test_scaled = scaler.transform(X_test)

    print("\nDATA NORMALIZATION COMPLETED")

    print("Normal Data:", normal_scaled.shape)
    print("Validation Data:", X_val_scaled.shape)
    print("Testing Data:", X_test_scaled.shape)

    return (
        scaler,
        normal_scaled,
        X_val_scaled,
        X_test_scaled
    )


# ============================================
# 6. GENERATE AIS DETECTORS
# ============================================

def generate_detectors(
    normal_scaled,
    detector_count=DETECTOR_COUNT,
    self_radius=SELF_RADIUS,
    max_candidates=MAX_CANDIDATES,
    batch_size=500
):

    print("\nAIS DETECTOR GENERATION STARTED")

    rng = np.random.default_rng(RANDOM_STATE)

    number_of_features = normal_scaled.shape[1]

    # Model representing normal traffic
    self_model = NearestNeighbors(
        n_neighbors=1,
        algorithm="brute",
        n_jobs=-1
    )

    self_model.fit(normal_scaled)

    detectors = []

    candidates_checked = 0

    while (
        len(detectors) < detector_count
        and candidates_checked < max_candidates
    ):

        current_batch = min(
            batch_size,
            max_candidates - candidates_checked
        )

        candidates = rng.uniform(
            low=0.0,
            high=1.0,
            size=(current_batch, number_of_features)
        )

        distances, _ = self_model.kneighbors(
            candidates,
            return_distance=True
        )

        # Candidates sufficiently far from normal traffic
        # are accepted as detectors.
        accepted_candidates = candidates[
            distances.ravel() > self_radius
        ]

        for candidate in accepted_candidates:

            detectors.append(candidate)

            if len(detectors) >= detector_count:
                break

        candidates_checked += current_batch

        print(
            f"Candidates Checked: {candidates_checked} | "
            f"Detectors Generated: {len(detectors)}"
        )

    if len(detectors) == 0:

        raise ValueError(
            "No detectors generated. "
            "Check SELF_RADIUS and normalized data."
        )

    detectors = np.asarray(detectors)

    print("\nDETECTOR GENERATION COMPLETED")

    print("Required Detectors:", detector_count)
    print("Generated Detectors:", len(detectors))

    if len(detectors) < detector_count:

        print(
            "WARNING: Required detector count "
            "could not be reached."
        )

    return detectors


# ============================================
# 7. BUILD DETECTOR MODEL
# ============================================

def build_detector_model(detectors):

    detector_model = NearestNeighbors(
        n_neighbors=1,
        algorithm="brute",
        n_jobs=-1
    )

    detector_model.fit(detectors)

    print("\nAIS DETECTOR MODEL CREATED")

    return detector_model


# ============================================
# 8. CALCULATE DETECTOR DISTANCES
# ============================================

def calculate_detector_distances(
    detector_model,
    X_data,
    batch_size=BATCH_SIZE
):

    all_distances = []

    for start in range(0, len(X_data), batch_size):

        end = min(
            start + batch_size,
            len(X_data)
        )

        batch = X_data[start:end]

        distances, _ = detector_model.kneighbors(
            batch,
            return_distance=True
        )

        all_distances.append(distances.ravel())

    return np.concatenate(all_distances)


# ============================================
# 9. SELECT DETECTION THRESHOLD
# ============================================

def select_detection_threshold(
    detector_model,
    X_val_scaled,
    y_val,
    benign_index
):

    print("\nSELECTING DETECTION THRESHOLD")

    y_binary = (y_val != benign_index).astype(int)

    sample_size = min(50000, len(X_val_scaled))

    if sample_size == 0:
        raise ValueError("Validation dataset is empty!")

    # Use all validation records if dataset is small.
    if sample_size == len(X_val_scaled):

        X_sample = X_val_scaled
        y_sample = y_binary

    else:

        X_sample, _, y_sample, _ = train_test_split(
            X_val_scaled,
            y_binary,
            train_size=sample_size,
            random_state=RANDOM_STATE,
            stratify=y_binary
        )

    distances = calculate_detector_distances(
        detector_model,
        X_sample
    )

    # Candidate thresholds from validation distances
    thresholds = np.unique(
        np.quantile(
            distances,
            np.linspace(0.01, 1.0, 200)
        )
    )

    best_threshold = None
    best_f1 = -1

    for threshold in thresholds:

        predictions = (
            distances <= threshold
        ).astype(int)

        current_f1 = f1_score(
            y_sample,
            predictions,
            zero_division=0
        )

        if current_f1 > best_f1:

            best_f1 = current_f1
            best_threshold = threshold

    if best_threshold is None:
        raise ValueError("Unable to select detection threshold!")

    print("\nTHRESHOLD SELECTION COMPLETED")

    print("Selected Detection Threshold:", best_threshold)
    print("Validation F1 Score:", round(best_f1, 4))

    return float(best_threshold)


# ============================================
# 10. DETECT ANOMALIES
# ============================================

def detect_anomalies(
    detector_model,
    X_test_scaled,
    detection_radius,
    batch_size=BATCH_SIZE
):

    print("\nAIS ANOMALY DETECTION STARTED")

    predictions = []

    for start in range(0, len(X_test_scaled), batch_size):

        end = min(
            start + batch_size,
            len(X_test_scaled)
        )

        batch = X_test_scaled[start:end]

        distances, _ = detector_model.kneighbors(
            batch,
            return_distance=True
        )

        batch_predictions = (
            distances.ravel() <= detection_radius
        ).astype(int)

        predictions.append(batch_predictions)

    predictions = np.concatenate(predictions)

    print("\nANOMALY DETECTION COMPLETED")

    return predictions


# ============================================
# 11. EVALUATE AIS MODEL
# ============================================

def evaluate_ais(y_test, y_predictions, benign_index):

    y_actual = (y_test != benign_index).astype(int)

    accuracy = accuracy_score(
        y_actual,
        y_predictions
    )

    precision = precision_score(
        y_actual,
        y_predictions,
        zero_division=0
    )

    recall = recall_score(
        y_actual,
        y_predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_actual,
        y_predictions,
        zero_division=0
    )

    print("\n========== AIS PERFORMANCE ==========")

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")

    print("\nCLASSIFICATION REPORT")

    report_text = classification_report(
        y_actual,
        y_predictions,
        labels=[0, 1],
        target_names=["BENIGN", "MALICIOUS"],
        zero_division=0
    )

    print(report_text)

    # Save classification report
    report_dict = classification_report(
        y_actual,
        y_predictions,
        labels=[0, 1],
        target_names=["BENIGN", "MALICIOUS"],
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report_dict).transpose()

    report_df.to_csv(
        OUTPUT_DIR / "ais_classification_report.csv"
    )

    # Confusion matrix
    cm = confusion_matrix(
        y_actual,
        y_predictions,
        labels=[0, 1]
    )

    print("\nCONFUSION MATRIX")
    print(cm)

    cm_df = pd.DataFrame(
        cm,
        index=["Actual BENIGN", "Actual MALICIOUS"],
        columns=["Predicted BENIGN", "Predicted MALICIOUS"]
    )

    cm_df.to_csv(
        OUTPUT_DIR / "ais_confusion_matrix.csv"
    )

    # Save predictions
    np.save(
        OUTPUT_DIR / "ais_predictions.npy",
        y_predictions
    )

    np.save(
        OUTPUT_DIR / "ais_actual.npy",
        y_actual
    )

    print("\nAIS EVALUATION RESULTS SAVED")

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    }


# ============================================
# 12. SAVE AIS MODEL
# ============================================

def save_ais_model(
    scaler,
    detectors,
    detection_radius,
    self_radius
):

    joblib.dump(
        scaler,
        MODEL_DIR / "ais_scaler.pkl"
    )

    np.save(
        MODEL_DIR / "ais_detectors.npy",
        detectors
    )

    joblib.dump(
        float(detection_radius),
        MODEL_DIR / "ais_detection_radius.pkl"
    )

    joblib.dump(
        float(self_radius),
        MODEL_DIR / "ais_self_radius.pkl"
    )

    print("\nAIS MODEL SAVED SUCCESSFULLY")

    print("Saved Files:")
    print("1. ais_scaler.pkl")
    print("2. ais_detectors.npy")
    print("3. ais_detection_radius.pkl")
    print("4. ais_self_radius.pkl")


# ============================================
# 13. COMPLETE AIS PIPELINE
# ============================================

def run_ais_pipeline():

    print("\n======================================")
    print("AIS TRAINING STARTED")
    print("======================================")

    # Step 1: Load data
    (
        X_train,
        X_test,
        y_train,
        y_test,
        benign_index
    ) = load_data()

    # Step 2: Split training data
    X_fit, X_val, y_fit, y_val = split_training_data(
        X_train,
        y_train
    )

    # Step 3: Prepare normal traffic
    normal_data = prepare_normal_data(
        X_fit,
        y_fit,
        benign_index
    )

    # Step 4: Normalize data
    (
        scaler,
        normal_scaled,
        X_val_scaled,
        X_test_scaled
    ) = normalize_data(
        normal_data,
        X_val,
        X_test
    )

    # Step 5: Generate detectors
    detectors = generate_detectors(
        normal_scaled,
        detector_count=DETECTOR_COUNT,
        self_radius=SELF_RADIUS,
        max_candidates=MAX_CANDIDATES
    )

    # Step 6: Build detector model
    detector_model = build_detector_model(detectors)

    # Step 7: Select threshold using validation data
    detection_radius = select_detection_threshold(
        detector_model,
        X_val_scaled,
        y_val,
        benign_index
    )

    # Step 8: Detect anomalies on test data
    y_predictions = detect_anomalies(
        detector_model,
        X_test_scaled,
        detection_radius
    )

    # Step 9: Evaluate on untouched test data
    metrics = evaluate_ais(
        y_test,
        y_predictions,
        benign_index
    )

    # Step 10: Save trained AIS components
    save_ais_model(
        scaler,
        detectors,
        detection_radius,
        SELF_RADIUS
    )

    print("\n======================================")
    print("AIS PIPELINE COMPLETED")
    print("======================================")

    print("Final AIS F1 Score:", round(metrics["f1_score"], 4))


# ============================================
# 14. MAIN EXECUTION
# ============================================

if __name__ == "__main__":

    run_ais_pipeline()
