
# ============================================================
# CYBER SECURITY THREAT DETECTION USING AIS
# CICIDS2017 DATASET CLEANING
# ============================================================

import pandas as pd
import numpy as np
from pathlib import Path


# ============================================================
# 1. PROJECT PATHS
# ============================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = PROJECT_DIR / "dataset"
OUTPUT_DIR = PROJECT_DIR / "output"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. CICIDS2017 DATASET FILES
# ============================================================

files = [
    "Monday-WorkingHours.pcap_ISCX.csv",
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-workingHours.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
]

print("\n============================================")
print("CYBER SECURITY DATASET CLEANING STARTED")
print("============================================")

print("\nNumber of dataset files:", len(files))


# ============================================================
# 3. CHECK DATASET FILES
# ============================================================

missing_files = [
    file for file in files
    if not (DATASET_DIR / file).exists()
]

if missing_files:
    raise FileNotFoundError(
        f"Dataset files missing: {missing_files}"
    )

print("\nAll 8 dataset files found successfully!")


# ============================================================
# 4. DATA CLEANING FUNCTION
# ============================================================

def clean_cicids_file(file_path):

    print("\n--------------------------------------------")
    print("Processing:", file_path.name)
    print("--------------------------------------------")

    data = pd.read_csv(
        file_path,
        low_memory=False
    )

    original_rows = len(data)

    # Clean column names
    data.columns = data.columns.str.strip()

    # Check Label column
    if "Label" not in data.columns:
        raise ValueError(
            f"Label column missing in {file_path.name}"
        )

    # Remove empty column names if any
    if data.columns.duplicated().any():
        raise ValueError(
            f"Duplicate column names found in {file_path.name}"
        )

    # Replace infinite values with NaN
    data.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )

    # Remove completely duplicate rows within this file
    file_duplicates = int(data.duplicated().sum())

    data.drop_duplicates(
        keep="first",
        inplace=True
    )

    # Remove rows with missing labels
    missing_label_rows = int(data["Label"].isna().sum())

    data.dropna(
        subset=["Label"],
        inplace=True
    )

    # Clean labels
    data["Label"] = (
        data["Label"]
        .astype(str)
        .str.strip()
    )

    # Remove empty labels
    data = data[data["Label"] != ""]

    # Handle missing values in rate columns
    rate_columns = [
        "Flow Bytes/s",
        "Flow Packets/s"
    ]

    for column in rate_columns:

        if column in data.columns:

            data[column] = data[column].fillna(0)

    final_rows = len(data)

    print("Original rows:", original_rows)
    print("Duplicate rows removed:", file_duplicates)
    print("Rows with missing labels:", missing_label_rows)
    print("Final rows:", final_rows)
    print("Number of classes:", data["Label"].nunique())

    return data, {
        "File Name": file_path.name,
        "Original Rows": original_rows,
        "File Duplicates Removed": file_duplicates,
        "Missing Label Rows": missing_label_rows,
        "Final Rows": final_rows,
        "Features": data.shape[1] - 1,
        "Classes": data["Label"].nunique()
    }


# ============================================================
# 5. PROCESS ALL 8 FILES
# ============================================================

cleaned_data = []
file_summary = []

reference_columns = None

for file in files:

    file_path = DATASET_DIR / file

    data, summary = clean_cicids_file(file_path)

    # Check column consistency across files
    if reference_columns is None:

        reference_columns = list(data.columns)

    else:

        if set(data.columns) != set(reference_columns):

            raise ValueError(
                f"Column mismatch found in {file}. "
                "Please check the dataset files."
            )

        # Keep column order consistent
        data = data[reference_columns]

    cleaned_data.append(data)

    file_summary.append(summary)


# ============================================================
# 6. DISPLAY FILE-WISE CLEANING SUMMARY
# ============================================================

summary_df = pd.DataFrame(file_summary)

print("\n============================================")
print("FILE-WISE CLEANING SUMMARY")
print("============================================")

print(summary_df.to_string(index=False))


# ============================================================
# 7. COMBINE ALL CLEANED FILES
# ============================================================

print("\n============================================")
print("COMBINING ALL DATASETS")
print("============================================")

all_data = pd.concat(
    cleaned_data,
    ignore_index=True
)

rows_before_global_cleaning = len(all_data)

print("Combined dataset shape:", all_data.shape)
print("Combined dataset rows:", rows_before_global_cleaning)


# ============================================================
# 8. REMOVE EXACT DUPLICATES AFTER MERGING
# ============================================================

print("\n============================================")
print("GLOBAL DUPLICATE ANALYSIS")
print("============================================")

# Count exact duplicate rows across all 8 files
global_duplicates = int(all_data.duplicated().sum())

print("Exact duplicate rows after merging:", global_duplicates)

# Remove exact duplicates only
all_data.drop_duplicates(
    keep="first",
    inplace=True,
    ignore_index=True
)

rows_after_global_cleaning = len(all_data)

print("Global duplicate rows removed:", global_duplicates)
print("Rows after global duplicate removal:", rows_after_global_cleaning)

# Verify
remaining_duplicates = int(all_data.duplicated().sum())

print("Remaining exact duplicate rows:", remaining_duplicates)


# ============================================================
# 9. CHECK SAME FEATURES WITH DIFFERENT LABELS
# ============================================================

print("\n============================================")
print("FEATURE-ONLY DUPLICATE CHECK")
print("============================================")

feature_columns = [
    column for column in all_data.columns
    if column != "Label"
]

# Hash features without including labels.
# These are candidate matches, not proof of conflicting labels.
feature_hashes = pd.util.hash_pandas_object(
    all_data[feature_columns],
    index=False
)

label_check = pd.DataFrame({
    "Feature_Hash": feature_hashes.to_numpy(),
    "Label": all_data["Label"].to_numpy()
})

label_counts = label_check.groupby(
    "Feature_Hash"
)["Label"].nunique()

conflicting_hash_groups = int(
    (label_counts > 1).sum()
)

print(
    "Candidate feature groups with different labels:",
    conflicting_hash_groups
)

print(
    "Note: These hash matches require exact feature comparison "
    "before drawing conclusions."
)


# ============================================================
# 10. CHECK MISSING VALUES
# ============================================================

print("\n============================================")
print("MISSING VALUE ANALYSIS")
print("============================================")

missing_values = all_data.isnull().sum()

missing_values = missing_values[
    missing_values > 0
]

if len(missing_values) == 0:

    print("No missing values found.")

else:

    print(missing_values)

print(
    "\nTotal missing values:",
    int(all_data.isnull().sum().sum())
)


# ============================================================
# 11. LABEL DISTRIBUTION
# ============================================================

print("\n============================================")
print("LABEL DISTRIBUTION")
print("============================================")

label_counts = all_data["Label"].value_counts()

print(label_counts)

label_percentage = (
    all_data["Label"].value_counts(normalize=True) * 100
)

print("\nLabel Percentage:")
print(label_percentage.round(2))


# ============================================================
# 12. SAVE CLEANED DATASET
# ============================================================

print("\n============================================")
print("SAVING CLEANED DATASET")
print("============================================")

output_path = OUTPUT_DIR / "cleaned_CICIDS2017.csv"

all_data.to_csv(
    output_path,
    index=False
)

print("Cleaned dataset saved successfully!")
print("Saved at:", output_path)


# ============================================================
# 13. SAVE CLEANING SUMMARY
# ============================================================

combined_summary = {
    "File Name": "COMBINED DATASET",
    "Original Rows": rows_before_global_cleaning,
    "File Duplicates Removed": 0,
    "Missing Label Rows": 0,
    "Final Rows": rows_after_global_cleaning,
    "Features": all_data.shape[1] - 1,
    "Classes": all_data["Label"].nunique()
}

summary_df = pd.concat(
    [
        summary_df,
        pd.DataFrame([combined_summary])
    ],
    ignore_index=True
)

summary_path = OUTPUT_DIR / "cleaning_summary.csv"

summary_df.to_csv(
    summary_path,
    index=False
)

print("\nCleaning summary saved successfully!")
print("Saved at:", summary_path)


# ============================================================
# 14. FINAL SUMMARY
# ============================================================

print("\n============================================")
print("DATASET CLEANING COMPLETED")
print("============================================")

print("Final Dataset Shape:", all_data.shape)
print("Total Classes:", all_data["Label"].nunique())

print("Global Duplicates Removed:", global_duplicates)
print("Remaining Exact Duplicates:", remaining_duplicates)

print(
    "Candidate Conflicting Feature Groups:",
    conflicting_hash_groups
)

print("\nAll cleaning operations completed successfully!")
