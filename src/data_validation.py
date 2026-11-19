
# =====================================================
# CYBER SECURITY THREAT DETECTION USING AIS
# EXACT DATA VALIDATION AND DATA LEAKAGE ANALYSIS
# =====================================================

import os
import numpy as np
import pandas as pd
import joblib

# =====================================================
# 1. PROJECT PATHS
# =====================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

OUTPUT_DIR = os.path.join(BASE_DIR, "output")
MODEL_DIR = os.path.join(BASE_DIR, "models")

REPORT_DIR = os.path.join(
    OUTPUT_DIR, "evaluation_reports"
)

os.makedirs(REPORT_DIR, exist_ok=True)

print("\n====================================")
print("EXACT DATA VALIDATION STARTED")
print("====================================")


# =====================================================
# 2. LOAD DATA
# =====================================================

X_train = np.load(
    os.path.join(OUTPUT_DIR, "X_train.npy")
)

X_test = np.load(
    os.path.join(OUTPUT_DIR, "X_test.npy")
)

y_train = np.load(
    os.path.join(OUTPUT_DIR, "y_train.npy")
)

y_test = np.load(
    os.path.join(OUTPUT_DIR, "y_test.npy")
)

label_encoder = joblib.load(
    os.path.join(MODEL_DIR, "label_encoder.pkl")
)

print("\nDATASETS LOADED SUCCESSFULLY!")

print("X_train:", X_train.shape)
print("X_test :", X_test.shape)
print("y_train:", y_train.shape)
print("y_test :", y_test.shape)

if X_train.shape[1] != X_test.shape[1]:
    raise ValueError("Train and test feature counts do not match!")

if len(X_train) != len(y_train):
    raise ValueError("Training features and labels do not match!")

if len(X_test) != len(y_test):
    raise ValueError("Testing features and labels do not match!")


# =====================================================
# 3. BASIC DATA VALIDATION
# =====================================================

print("\n====================================")
print("BASIC DATA VALIDATION")
print("====================================")

train_nan = int(np.isnan(X_train).sum())
test_nan = int(np.isnan(X_test).sum())

train_inf = int(np.isinf(X_train).sum())
test_inf = int(np.isinf(X_test).sum())

print("Training NaN Values:", train_nan)
print("Testing NaN Values :", test_nan)

print("Training Infinite Values:", train_inf)
print("Testing Infinite Values :", test_inf)


# =====================================================
# 4. CLASS DISTRIBUTION
# =====================================================

print("\n====================================")
print("CLASS DISTRIBUTION")
print("====================================")

train_counts = (
    pd.Series(y_train)
    .value_counts()
    .sort_index()
)

test_counts = (
    pd.Series(y_test)
    .value_counts()
    .sort_index()
)

class_distribution = pd.DataFrame({
    "Class": label_encoder.classes_,
    "Train_Count": train_counts.reindex(
        range(len(label_encoder.classes_)),
        fill_value=0
    ).values,
    "Test_Count": test_counts.reindex(
        range(len(label_encoder.classes_)),
        fill_value=0
    ).values
})

print(class_distribution.to_string(index=False))


# =====================================================
# 5. GENERATE HASHES
# =====================================================

print("\n====================================")
print("GENERATING RECORD HASHES")
print("====================================")


def get_hashes(data, batch_size=50000):

    hashes = []

    for start in range(0, len(data), batch_size):

        end = min(start + batch_size, len(data))

        batch = pd.DataFrame(data[start:end])

        batch_hashes = pd.util.hash_pandas_object(
            batch,
            index=False
        )

        hashes.append(
            batch_hashes.to_numpy(dtype=np.uint64)
        )

    return np.concatenate(hashes)


train_hashes = get_hashes(X_train)
test_hashes = get_hashes(X_test)

print("Training Hashes Generated:", len(train_hashes))
print("Testing Hashes Generated :", len(test_hashes))


# =====================================================
# 6. EXACT FEATURE ROW COMPARISON
# =====================================================

# Hash is used to find candidate matching rows.
# Original feature values are then checked.
# Negative zero is normalized because -0.0 == 0.0.

def exact_row_key(row):

    row_copy = np.asarray(row).copy()

    row_copy[row_copy == 0] = 0

    return row_copy.tobytes()


def get_hash_groups(hashes):

    order = np.argsort(hashes, kind="stable")

    sorted_hashes = hashes[order]

    unique_hashes, starts, counts = np.unique(
        sorted_hashes,
        return_index=True,
        return_counts=True
    )

    return order, unique_hashes, starts, counts


# =====================================================
# 7. EXACT DUPLICATE ANALYSIS
# =====================================================

print("\n====================================")
print("EXACT DUPLICATE RECORD ANALYSIS")
print("====================================")


def count_exact_duplicates(data, hashes):

    order, unique_hashes, starts, counts = (
        get_hash_groups(hashes)
    )

    exact_duplicates = 0

    for start, count in zip(starts, counts):

        if count <= 1:
            continue

        indexes = order[start:start + count]

        unique_rows = set()

        for index in indexes:
            unique_rows.add(
                exact_row_key(data[index])
            )

        exact_duplicates += count - len(unique_rows)

    return int(exact_duplicates)


train_duplicates = count_exact_duplicates(
    X_train,
    train_hashes
)

test_duplicates = count_exact_duplicates(
    X_test,
    test_hashes
)

print("Exact Training Duplicate Rows:", train_duplicates)
print("Exact Testing Duplicate Rows :", test_duplicates)


# =====================================================
# 8. EXACT TRAIN-TEST OVERLAP ANALYSIS
# =====================================================

print("\n====================================")
print("EXACT TRAIN-TEST OVERLAP ANALYSIS")
print("====================================")

train_order, train_unique_hashes, train_starts, train_counts = (
    get_hash_groups(train_hashes)
)

test_order, test_unique_hashes, test_starts, test_counts = (
    get_hash_groups(test_hashes)
)

common_hashes = np.intersect1d(
    train_unique_hashes,
    test_unique_hashes,
    assume_unique=True
)

exact_common_records = 0

for common_hash in common_hashes:

    train_position = np.searchsorted(
        train_unique_hashes,
        common_hash
    )

    test_position = np.searchsorted(
        test_unique_hashes,
        common_hash
    )

    train_start = train_starts[train_position]
    train_count = train_counts[train_position]

    test_start = test_starts[test_position]
    test_count = test_counts[test_position]

    train_indexes = train_order[
        train_start:train_start + train_count
    ]

    test_indexes = test_order[
        test_start:test_start + test_count
    ]

    train_keys = {
        exact_row_key(X_train[index])
        for index in train_indexes
    }

    test_keys = {
        exact_row_key(X_test[index])
        for index in test_indexes
    }

    exact_common_records += len(
        train_keys.intersection(test_keys)
    )


test_unique_exact_records = (
    len(test_unique_hashes)
    - test_duplicates
)

overlap_percentage = (
    exact_common_records / max(test_unique_exact_records, 1)
) * 100

print("Common Exact Unique Records:", exact_common_records)

print(
    "Exact Train-Test Overlap Percentage:",
    round(overlap_percentage, 4),
    "%"
)


# =====================================================
# 9. EXACT LABEL CONSISTENCY ANALYSIS
# =====================================================

print("\n====================================")
print("EXACT LABEL CONSISTENCY ANALYSIS")
print("====================================")

all_hashes = np.concatenate([
    train_hashes,
    test_hashes
])

all_labels = np.concatenate([
    y_train,
    y_test
])

all_features = np.concatenate([
    X_train,
    X_test
], axis=0)

order, unique_hashes, starts, counts = (
    get_hash_groups(all_hashes)
)

conflicting_groups = 0
conflicting_rows = 0

for start, count in zip(starts, counts):

    if count <= 1:
        continue

    indexes = order[start:start + count]

    row_labels = {}

    for index in indexes:

        key = exact_row_key(all_features[index])

        if key not in row_labels:
            row_labels[key] = set()

        row_labels[key].add(
            int(all_labels[index])
        )

    for labels in row_labels.values():

        if len(labels) > 1:

            conflicting_groups += 1

            conflicting_rows += len(labels)

print(
    "Exact Feature Groups With Conflicting Labels:",
    conflicting_groups
)

print(
    "Distinct Labels In Conflicting Groups:",
    conflicting_rows
)


# =====================================================
# 10. FEATURE RANGE VALIDATION
# =====================================================

print("\n====================================")
print("FEATURE RANGE VALIDATION")
print("====================================")

feature_names = joblib.load(
    os.path.join(MODEL_DIR, "feature_names.pkl")
)

if len(feature_names) != X_train.shape[1]:
    raise ValueError(
        "Feature names count does not match training data!"
    )

feature_df = pd.DataFrame(
    X_train,
    columns=feature_names
)

feature_stats = feature_df.describe().T

feature_stats.to_csv(
    os.path.join(
        REPORT_DIR,
        "feature_statistics.csv"
    )
)

print("Feature Statistics Saved!")


# =====================================================
# 11. SAVE VALIDATION SUMMARY
# =====================================================

summary = {
    "Training_Rows": len(X_train),
    "Testing_Rows": len(X_test),

    "Exact_Training_Duplicates": train_duplicates,
    "Exact_Testing_Duplicates": test_duplicates,

    "Exact_Train_Test_Common_Unique_Records":
        exact_common_records,

    "Exact_Train_Test_Overlap_Percentage":
        round(overlap_percentage, 4),

    "Exact_Conflicting_Label_Groups":
        conflicting_groups,

    "Training_NaN": train_nan,
    "Testing_NaN": test_nan,

    "Training_Infinite": train_inf,
    "Testing_Infinite": test_inf
}

summary_df = pd.DataFrame(
    list(summary.items()),
    columns=["Metric", "Value"]
)

summary_path = os.path.join(
    REPORT_DIR,
    "data_validation_report.csv"
)

summary_df.to_csv(
    summary_path,
    index=False
)

class_distribution.to_csv(
    os.path.join(
        REPORT_DIR,
        "class_distribution.csv"
    ),
    index=False
)


# =====================================================
# 12. FINAL SUMMARY
# =====================================================

print("\n====================================")
print("EXACT DATA VALIDATION COMPLETED!")
print("====================================")

for key, value in summary.items():
    print(f"{key}: {value}")

print("\nValidation Report Saved:", summary_path)

print("\nNext: Review exact overlap and label findings.")
