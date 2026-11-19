
import joblib
import pickle
import numpy as np
from pathlib import Path

base = Path(__file__).resolve().parent.parent
models = base / "models"
output = base / "output"

# Load Random Forest Model
ml_model = joblib.load(models / "random_forest_model.pkl")

# Load Label Encoder
encoder = joblib.load(models / "label_encoder.pkl")

# Load Test Data
X_test = np.load(output / "X_test.npy")
y_test = np.load(output / "y_test.npy")

# Load AIS Results
ais_actual = np.load(output / "ais_actual.npy")
ais_predictions = np.load(output / "ais_predictions.npy")

print("========== MODEL INFORMATION ==========")
print("ML Model:", type(ml_model).__name__)
print("ML Expected Features:", ml_model.n_features_in_)
print("X_test Shape:", X_test.shape)

print("\n========== LABEL INFORMATION ==========")
print("Number of Classes:", len(encoder.classes_))
print("Classes:", encoder.classes_)

print("\n========== AIS INFORMATION ==========")
print("AIS Actual Shape:", ais_actual.shape)
print("AIS Predictions Shape:", ais_predictions.shape)
print("AIS Actual Labels:", np.unique(ais_actual))
print("AIS Predictions:", np.unique(ais_predictions))

print("\n========== DATA ALIGNMENT ==========")
print("ML and AIS test labels same:",
      np.array_equal(y_test, ais_actual))


print("\n========== LABEL ALIGNMENT CHECK ==========")

# Convert multiclass test labels into binary labels
benign_index = list(encoder.classes_).index("BENIGN")

y_test_binary = (y_test != benign_index).astype(int)

print("Original y_test classes:", np.unique(y_test))
print("Binary y_test classes:", np.unique(y_test_binary))

print("AIS actual classes:", np.unique(ais_actual))

print(
    "ML Binary Labels and AIS Actual Labels Same:",
    np.array_equal(y_test_binary, ais_actual)
)

print("\n========== ML PREDICTION CHECK ==========")

ml_predictions = ml_model.predict(X_test)

ml_binary_predictions = (
    ml_predictions != benign_index
).astype(int)

print("ML Predictions Shape:", ml_predictions.shape)
print("ML Predicted Classes:", np.unique(ml_predictions))

print("\n========== COMPLETED ==========")

