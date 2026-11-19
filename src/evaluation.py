
# ==========================================
# CYBER SECURITY THREAT DETECTION USING AIS
# MODEL EVALUATION: RF vs AIS vs HYBRID
# ==========================================

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from sklearn.neighbors import NearestNeighbors


# ==========================================
# 1. PROJECT PATHS
# ==========================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

OUTPUT_DIR = os.path.join(BASE_DIR, "output")
MODEL_DIR = os.path.join(BASE_DIR, "models")

REPORT_DIR = os.path.join(OUTPUT_DIR, "evaluation_reports")
CM_DIR = os.path.join(OUTPUT_DIR, "confusion_matrices")
GRAPH_DIR = os.path.join(OUTPUT_DIR, "visualizations")

os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(CM_DIR, exist_ok=True)
os.makedirs(GRAPH_DIR, exist_ok=True)


print("\n====================================")
print("MODEL EVALUATION STARTED")
print("====================================")


# ==========================================
# 2. LOAD TEST DATA
# ==========================================

print("\nLoading Test Data...")

X_test = np.load(os.path.join(OUTPUT_DIR, "X_test.npy"))
y_test = np.load(os.path.join(OUTPUT_DIR, "y_test.npy"))

label_encoder = joblib.load(
    os.path.join(MODEL_DIR, "label_encoder.pkl")
)

classes = list(label_encoder.classes_)
benign_index = classes.index("BENIGN")

# Convert multiclass actual labels into binary labels
# 0 = BENIGN
# 1 = MALICIOUS

y_actual = (y_test != benign_index).astype(int)

print("Test Data Loaded Successfully!")
print("X_test Shape:", X_test.shape)
print("y_test Shape:", y_test.shape)
print("BENIGN Class Index:", benign_index)


# ==========================================
# 3. LOAD RANDOM FOREST MODEL
# ==========================================

print("\nLoading Random Forest Model...")

rf_model = joblib.load(
    os.path.join(MODEL_DIR, "random_forest_model.pkl")
)

rf_predictions = rf_model.predict(X_test)

rf_binary = (rf_predictions != benign_index).astype(int)

print("Random Forest Predictions Completed!")


# ==========================================
# 4. LOAD AIS COMPONENTS
# ==========================================

print("\nLoading AIS Components...")

ais_scaler = joblib.load(
    os.path.join(MODEL_DIR, "ais_scaler.pkl")
)

ais_detectors = np.load(
    os.path.join(MODEL_DIR, "ais_detectors.npy")
)

detection_radius = joblib.load(
    os.path.join(MODEL_DIR, "ais_detection_radius.pkl")
)

print("AIS Components Loaded Successfully!")
print("Number of Detectors:", len(ais_detectors))
print("Detection Radius:", detection_radius)


# ==========================================
# 5. AIS PREDICTION
# ==========================================

print("\nRunning AIS Detection...")

X_scaled = ais_scaler.transform(X_test)

nearest_neighbors = NearestNeighbors(
    n_neighbors=1,
    algorithm="brute",
    n_jobs=-1
)

nearest_neighbors.fit(ais_detectors)

ais_binary = np.zeros(len(X_test), dtype=int)

# Process data in batches to reduce memory usage

batch_size = 50000

for start in range(0, len(X_scaled), batch_size):

    end = min(start + batch_size, len(X_scaled))

    batch = X_scaled[start:end]

    distances, _ = nearest_neighbors.kneighbors(batch)

    ais_binary[start:end] = (
        distances[:, 0] <= detection_radius
    ).astype(int)

    print(f"AIS Processed: {end}/{len(X_scaled)}")

print("AIS Predictions Completed!")


# ==========================================
# 6. HYBRID MODEL PREDICTION
# ==========================================

print("\nGenerating Hybrid Predictions...")

# Hybrid combines RF and AIS using OR logic

hybrid_binary = np.logical_or(
    rf_binary,
    ais_binary
).astype(int)

print("Hybrid Predictions Completed!")


# ==========================================
# 7. EVALUATION FUNCTION
# ==========================================

def evaluate_model(model_name, y_true, y_pred):

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true, y_pred, zero_division=0
    )

    recall = recall_score(
        y_true, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred, zero_division=0
    )

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=[0, 1]
    )

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["BENIGN", "MALICIOUS"],
        zero_division=0
    )

    print("\n====================================")
    print(model_name, "EVALUATION")
    print("====================================")

    print("Accuracy :", round(accuracy, 4))
    print("Precision:", round(precision, 4))
    print("Recall   :", round(recall, 4))
    print("F1 Score :", round(f1, 4))

    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")
    print(report)

    # Save classification report

    report_path = os.path.join(
        REPORT_DIR,
        model_name.lower().replace(" ", "_") + "_report.txt"
    )

    with open(report_path, "w") as file:
        file.write(model_name + "\n\n")
        file.write(report)
        file.write("\nConfusion Matrix:\n")
        file.write(str(cm))

    # Save confusion matrix graph

    plt.figure(figsize=(6, 5))

    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title(model_name + " Confusion Matrix")
    plt.colorbar()

    plt.xticks([0, 1], ["BENIGN", "MALICIOUS"])
    plt.yticks([0, 1], ["BENIGN", "MALICIOUS"])

    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")

    for i in range(2):
        for j in range(2):
            plt.text(
                j, i, str(cm[i, j]),
                ha="center",
                va="center",
                color="black",
                fontsize=12
            )

    plt.tight_layout()

    graph_path = os.path.join(
        CM_DIR,
        model_name.lower().replace(" ", "_") + "_confusion_matrix.png"
    )

    plt.savefig(graph_path, dpi=300)
    plt.close()

    print("\nReport Saved:", report_path)
    print("Confusion Matrix Saved:", graph_path)

    return {
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    }


# ==========================================
# 8. EVALUATE ALL THREE MODELS
# ==========================================

results = []

results.append(
    evaluate_model(
        "Random Forest",
        y_actual,
        rf_binary
    )
)

results.append(
    evaluate_model(
        "AIS",
        y_actual,
        ais_binary
    )
)

results.append(
    evaluate_model(
        "Hybrid Model",
        y_actual,
        hybrid_binary
    )
)


# ==========================================
# 9. MODEL COMPARISON TABLE
# ==========================================

comparison = pd.DataFrame(results)

print("\n====================================")
print("FINAL MODEL COMPARISON")
print("====================================")

print(comparison.to_string(index=False))

comparison_path = os.path.join(
    REPORT_DIR,
    "model_comparison.csv"
)

comparison.to_csv(comparison_path, index=False)

print("\nComparison Saved:", comparison_path)


# ==========================================
# 10. MODEL COMPARISON GRAPH
# ==========================================

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score"
]

comparison_plot = comparison.set_index("Model")[metrics]

comparison_plot.plot(
    kind="bar",
    figsize=(11, 6)
)

plt.title("Random Forest vs AIS vs Hybrid Model")
plt.ylabel("Score")
plt.xlabel("Models")

plt.ylim(0, 1.05)
plt.xticks(rotation=0)

plt.legend(loc="lower right")
plt.grid(axis="y", linestyle="--", alpha=0.5)

plt.tight_layout()

comparison_graph = os.path.join(
    GRAPH_DIR,
    "model_comparison.png"
)

plt.savefig(comparison_graph, dpi=300)
plt.close()


# ==========================================
# 11. SAVE INDIVIDUAL PREDICTIONS
# ==========================================

np.save(
    os.path.join(OUTPUT_DIR, "rf_predictions.npy"),
    rf_binary
)

np.save(
    os.path.join(OUTPUT_DIR, "ais_predictions.npy"),
    ais_binary
)

np.save(
    os.path.join(OUTPUT_DIR, "hybrid_predictions.npy"),
    hybrid_binary
)

np.save(
    os.path.join(OUTPUT_DIR, "evaluation_actual.npy"),
    y_actual
)


# ==========================================
# 12. FINAL STATUS
# ==========================================

print("\n====================================")
print("MODEL EVALUATION COMPLETED!")
print("====================================")

print("Reports Folder:", REPORT_DIR)
print("Confusion Matrix Folder:", CM_DIR)
print("Visualizations Folder:", GRAPH_DIR)

print("\nAll Three Models Evaluated Successfully!")
