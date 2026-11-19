
import pandas as pd
import numpy as np
from pathlib import Path

# ==========================================
# PROJECT PATHS
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent
DATASET_PATH = PROJECT_DIR / "output" / "cleaned_CICIDS2017.csv"
OUTPUT_DIR = PROJECT_DIR / "output" / "evaluation_reports"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ==========================================
# LOAD DATA
# ==========================================

print("\n======================================")
print("LABEL CONFLICT ANALYSIS STARTED")
print("======================================")

df = pd.read_csv(DATASET_PATH, low_memory=False)

print("Dataset Shape:", df.shape)

X = df.drop(columns=["Label"])
y = df["Label"].astype(str)

# ==========================================
# IDENTIFY EXACT FEATURE GROUPS
# ==========================================

print("\nIdentifying identical feature records...")

# Hash only narrows candidate groups.
# Actual feature values are verified using groupby.
hashes = pd.util.hash_pandas_object(X, index=False)

temp = pd.DataFrame({
    "hash": hashes,
    "label": y
})

# Candidate groups with multiple labels
candidate_hashes = (
    temp.groupby("hash")["label"]
    .nunique()
)

candidate_hashes = candidate_hashes[
    candidate_hashes > 1
].index

print("Candidate conflicting hash groups:", len(candidate_hashes))

# Verify exact feature equality within each candidate group
conflict_records = []

for hash_value in candidate_hashes:
    positions = np.flatnonzero(
        hashes.to_numpy() == hash_value
    )

    group_X = X.iloc[positions]

    # Group identical feature rows exactly
    exact_groups = group_X.groupby(
        list(X.columns),
        dropna=False,
        sort=False
    ).indices

    for local_positions in exact_groups.values():
        if len(local_positions) < 2:
            continue

        original_positions = positions[
            np.asarray(local_positions)
        ]

        labels = y.iloc[original_positions]
        label_counts = labels.value_counts()

        if len(label_counts) > 1:
            row = {
                "group_size": len(original_positions),
                "number_of_labels": len(label_counts),
                "labels": " | ".join(
                    f"{label}: {count}"
                    for label, count in label_counts.items()
                )
            }

            conflict_records.append(row)


# ==========================================
# SAVE REPORT
# ==========================================

conflicts = pd.DataFrame(conflict_records)

report_path = OUTPUT_DIR / "label_conflict_analysis.csv"
conflicts.to_csv(report_path, index=False)

print("\n======================================")
print("ANALYSIS SUMMARY")
print("======================================")

print("Conflicting feature groups:", len(conflicts))

if not conflicts.empty:
    print("\nNumber of records in conflicting groups:",
          conflicts["group_size"].sum())

    print("\nLabel combinations (first 20):")
    print(conflicts["labels"].value_counts().head(20))

    print("\nLargest conflicting groups:")
    print(
        conflicts.sort_values(
            "group_size",
            ascending=False
        ).head(10).to_string(index=False)
    )
else:
    print("No conflicting groups found.")

print("\nReport saved at:")
print(report_path)

print("\nLABEL CONFLICT ANALYSIS COMPLETED")
