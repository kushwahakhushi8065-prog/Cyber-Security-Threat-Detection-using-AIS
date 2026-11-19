
import pickle
import joblib
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"

files = [
    "random_forest_model.pkl",
    "label_encoder.pkl",
    "feature_names.pkl",
    "ais_scaler.pkl",
    "ais_detection_radius.pkl",
    "ais_self_radius.pkl"
]

for filename in files:

    path = MODEL_DIR / filename

    print("\nChecking:", filename)

    if not path.exists():
        print("FILE NOT FOUND")
        continue

    try:
        with open(path, "rb") as f:
            pickle.load(f)
        print("Pickle format: SUCCESS")

    except Exception as e:
        print("Pickle format:", str(e))

        try:
            joblib.load(path)
            print("Joblib format: SUCCESS")

        except Exception as joblib_error:
            print("Joblib format:", str(joblib_error))
