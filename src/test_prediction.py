
import numpy as np
import pandas as pd
import pickle
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

X_test = np.load(BASE_DIR / "output" / "X_test.npy")

with open(BASE_DIR / "models" / "feature_names.pkl", "rb") as f:
    feature_names = pickle.load(f)

# First 100 test records
test_data = pd.DataFrame(
    X_test[:100],
    columns=feature_names
)

test_data.to_csv(
    BASE_DIR / "output" / "test_traffic.csv",
    index=False
)

print("Test CSV created successfully!")
print("Shape:", test_data.shape)
print("File: output/test_traffic.csv")

