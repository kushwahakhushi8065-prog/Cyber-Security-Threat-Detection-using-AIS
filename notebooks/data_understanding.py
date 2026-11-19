# %% . ALL CICIDS2017 FILES

import os
import pandas as pd
import numpy as np

dataset_folder = "../dataset"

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

print("Number of files:", len(files))

for file in files:
    path = os.path.join(dataset_folder, file)
    print(path, "->", os.path.exists(path))

# %% 24. CHECK ALL DATASET FILES

import os
dataset_folder = "../dataset"
csv_files = [
    file for file in os.listdir(dataset_folder)
    if file.lower().endswith(".csv")
]
print("=" * 60)
print("DATASET FILES")
print("=" * 60)
print("Total CSV files:", len(csv_files))
for i, file in enumerate(csv_files, start=1):
    print(i, "->", file)


# %% 25. REUSABLE CLEANING FUNCTION

def clean_cicids_file(file_path):
    data = pd.read_csv(file_path)
    original_rows = len(data)
    # Clean column names
    data.columns = data.columns.str.strip()
    # Replace infinity with NaN
    data.replace(
        [np.inf, -np.inf],
        np.nan,
        inplace=True
    )
    # Remove duplicate rows
    duplicate_count = data.duplicated().sum()
    data.drop_duplicates(inplace=True)
    # Remove rows where target is missing
    data.dropna(
        subset=["Label"],
        inplace=True
    )
    return data, original_rows, duplicate_count

# %% 26. PROCESS ALL CSV FILES

cleaned_data = {}
file_summary = []
for file in csv_files:

    file_path = os.path.join(
        dataset_folder,
        file
    )
    data, original_rows, duplicates = clean_cicids_file(
        file_path
    )
    cleaned_data[file] = data
    file_summary.append({
        "File": file,
        "Original Rows": original_rows,
        "Cleaned Rows": len(data),
        "Duplicates Removed": duplicates,
        "Features": data.shape[1] - 1,
        "Classes": data["Label"].nunique()
    })
print("All files processed successfully.")


# %% 27. ALL FILES SUMMARY

summary_df = pd.DataFrame(file_summary)
print("=" * 60)
print("ALL FILES SUMMARY")
print("=" * 60)
print(summary_df)

# %% 27. ALL FILES SUMMARY

summary_df = pd.DataFrame(file_summary)
print("=" * 60)
print("ALL FILES SUMMARY")
print("=" * 60)
print(summary_df)


# %% 28. LABEL DISTRIBUTION OF ALL FILES

for file, data in cleaned_data.items():
    print("\n" + "=" * 70)
    print(file)
    print("=" * 70)
    print("Number of classes:",
          data["Label"].nunique())
    print("\nLabel distribution:")
    print(
        data["Label"]
        .value_counts()
    )

# %% 29. COMPACT LABEL SUMMARY

label_summary = []
for file, data in cleaned_data.items():
    counts = data["Label"].value_counts()
    for label, count in counts.items():
        label_summary.append({
            "File": file,
            "Label": label,
            "Count": count
        })
label_summary_df = pd.DataFrame(label_summary)
print("=" * 80)
print("COMPLETE LABEL SUMMARY")
print("=" * 80)
print(label_summary_df.to_string(index=False))


# %% 30. OVERALL LABEL DISTRIBUTION

all_labels = pd.concat(
    [
        data["Label"]
        for data in cleaned_data.values()
    ],
    ignore_index=True
)
overall_label_counts = (
    all_labels
    .value_counts()
    .sort_values(ascending=False)
)
print("=" * 80)
print("OVERALL LABEL DISTRIBUTION")
print("=" * 80)
print(overall_label_counts)

# %% 31. MISSING VALUES IN ALL FILES

missing_summary = []
for file, data in cleaned_data.items():
    total_missing = data.isnull().sum().sum()
    columns_with_missing = (
        data.isnull()
        .sum()
    )
    columns_with_missing = columns_with_missing[
        columns_with_missing > 0
    ]
    missing_summary.append({
        "File": file,
        "Total Missing Values": total_missing,
        "Columns With Missing Values": len(columns_with_missing)
    })
missing_summary_df = pd.DataFrame(missing_summary)
print("=" * 80)
print("MISSING VALUE SUMMARY - ALL FILES")
print("=" * 80)
print(
    missing_summary_df.to_string(index=False)
)


# %% 32. MISSING VALUES BY COLUMN

for file, data in cleaned_data.items():
    missing = data.isnull().sum()
    missing = missing[
        missing > 0
    ].sort_values(ascending=False)
    print("\n" + "=" * 70)
    print(file)
    print("=" * 70)
    if len(missing) == 0:
        print("No missing values.")
    else:
        print(missing)

# %% 33. FINAL MISSING VALUE SUMMARY

missing_summary = []
for file, data in cleaned_data.items():
    total_missing = data.isnull().sum().sum()
    missing_columns = (
        data.isnull()
        .sum()
    )
    missing_columns = missing_columns[
        missing_columns > 0
    ]
    missing_summary.append({
        "File": file,
        "Total Missing": total_missing,
        "Missing Columns": ", ".join(
            missing_columns.index
        )
    })
missing_summary_df = pd.DataFrame(
    missing_summary
)
print("=" * 100)
print("FINAL MISSING VALUE SUMMARY")
print("=" * 100)
print(
    missing_summary_df.to_string(index=False)
)


# %% 34. HANDLE UNDEFINED FLOW RATE VALUES

rate_columns = [
    "Flow Bytes/s",
    "Flow Packets/s"
]
for file, data in cleaned_data.items():
    before = data[rate_columns].isnull().sum().sum()
    data[rate_columns] = data[rate_columns].fillna(0)
    after = data[rate_columns].isnull().sum().sum()
    print(
        f"{file}: "
        f"Missing before = {before}, "
        f"Missing after = {after}"
    )
# %% 36. COMBINE ALL CLEANED DATASETS

print("=" * 80)
print("COMBINING ALL CLEANED DATASETS")
print("=" * 80)
all_data = pd.concat(
    cleaned_data.values(),
    ignore_index=True
)
print("Combined dataset created successfully.")
print("\nFinal shape:")
print(all_data.shape)


# %% 37. COMBINED DATASET BASIC CHECK

print("=" * 80)
print("COMBINED DATASET CHECK")
print("=" * 80)
print("\nShape:")
print(all_data.shape)
print("\nFirst 5 rows:")
print(all_data.head())
print("\nLast 5 rows:")
print(all_data.tail())
print("\nColumns:")
print(len(all_data.columns))

# %% 38. FINAL LABEL DISTRIBUTION

print("=" * 80)
print("FINAL LABEL DISTRIBUTION")
print("=" * 80)
label_counts = all_data["Label"].value_counts()
print(label_counts)
print("\nPercentage distribution:")
print(
    all_data["Label"]
    .value_counts(normalize=True)
    .mul(100)
    .round(2)
)