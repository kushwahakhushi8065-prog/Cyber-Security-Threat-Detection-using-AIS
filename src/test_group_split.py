
import pandas as pd
import numpy as np

from pathlib import Path
from sklearn.model_selection import GroupShuffleSplit

# ==========================================
# PROJECT PATHS
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_DIR / "output" / "cleaned_CICIDS2017.csv"


# ==========================================
# LOAD DATA
# ==========================================

print("\n======================================")
print("GROUP SPLIT TEST STARTED")
print("======================================")

df = pd.read_csv(DATASET_PATH, low_memory=False)

X = df.drop(columns=["Label"])
y = df["Label"].astype(str)

print("Dataset Shape:", X.shape)
print("Total Classes:", y.nunique())


# ==========================================
# CREATE HASH-BASED GROUP IDS
# ==========================================

print("\nCreating hash-based feature groups...")

groups = pd.util.hash_pandas_object(
    X,
    index=False
).to_numpy(dtype=np.uint64)

print("Total Unique Groups:", len(np.unique(groups)))


# ==========================================
# GROUP-BASED TRAIN TEST SPLIT
# ==========================================

print("\nPerforming Group-Based Split...")

splitter = GroupShuffleSplit(
    n_splits=1,
    test_size=0.20,
    random_state=42
)

train_idx, test_idx = next(
    splitter.split(X, y, groups)
)

X_train = X.iloc[train_idx]
X_test = X.iloc[test_idx]

y_train = y.iloc[train_idx]
y_test = y.iloc[test_idx]

train_groups = np.unique(groups[train_idx])
test_groups = np.unique(groups[test_idx])


# ==========================================
# RESULTS
# ==========================================

print("\n======================================")
print("GROUP SPLIT RESULTS")
print("======================================")

print("Training Shape:", X_train.shape)
print("Testing Shape:", X_test.shape)

print(
    "Training Percentage:",
    round(len(train_idx) / len(df) * 100, 2), "%"
)

print(
    "Testing Percentage:",
    round(len(test_idx) / len(df) * 100, 2), "%"
)

# GroupShuffleSplit guarantees groups are kept separate.
print(
    "Common Groups:",
    np.intersect1d(train_groups, test_groups).size
)

print("\nClass Distribution in Test Data:")
print(y_test.value_counts())

print("\nClasses Missing from Test Data:")

missing_classes = set(y.unique()) - set(y_test.unique())

print(missing_classes if missing_classes else "None")

print("\nGROUP SPLIT TEST COMPLETED")
