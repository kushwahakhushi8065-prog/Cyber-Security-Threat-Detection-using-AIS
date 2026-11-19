
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import GroupShuffleSplit
from sklearn.impute import SimpleImputer


# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

OUTPUT_DIR = PROJECT_DIR / "output"
MODELS_DIR = PROJECT_DIR / "models"

DATASET_PATH = OUTPUT_DIR / "cleaned_CICIDS2017.csv"


# ==========================================
# 2. LOAD DATASET
# ==========================================

def load_data():

    df = pd.read_csv(DATASET_PATH, low_memory=False)

    print("Dataset Loaded Successfully!")
    print("Original Shape:", df.shape)

    return df


# ==========================================
# 3. REMOVE CONSTANT FEATURES
# ==========================================

def remove_constant_features(df):

    numeric_df = df.select_dtypes(include=np.number)

    constant_features = [
        col for col in numeric_df.columns
        if numeric_df[col].nunique() <= 1
    ]

    df = df.drop(columns=constant_features)

    print("\nConstant Features Removed:", len(constant_features))
    print("Remaining Shape:", df.shape)

    return df, constant_features


# ==========================================
# 4. HANDLE INFINITE AND NEGATIVE VALUES
# ==========================================

def clean_invalid_values(df):

    numeric_columns = df.select_dtypes(include=np.number).columns

    df[numeric_columns] = df[numeric_columns].replace(
        [np.inf, -np.inf], np.nan
    )

    negative_features = [
        col for col in numeric_columns
        if (df[col] < 0).any()
    ]

    # Preserve -1 sentinel values in Init_Win_bytes features
    suspicious_features = [
        col for col in negative_features
        if col not in [
            "Init_Win_bytes_forward",
            "Init_Win_bytes_backward"
        ]
    ]

    # Convert suspicious negative values into NaN
    for col in suspicious_features:
        df.loc[df[col] < 0, col] = np.nan

    print("\nSuspicious Negative Features:", len(suspicious_features))
    print("Missing Values After Cleaning:", df.isnull().sum().sum())

    return df, suspicious_features


# ==========================================
# 5. SEPARATE FEATURES AND TARGET
# ==========================================

def separate_features_target(df):

    X = df.drop(columns=["Label"])
    y = df["Label"].astype(str)

    print("\nFeatures Shape:", X.shape)
    print("Target Shape:", y.shape)

    return X, y


# ==========================================
# 6. ENCODE TARGET LABELS
# ==========================================

def encode_labels(y):

    label_encoder = LabelEncoder()

    y = label_encoder.fit_transform(y)

    print("\nTotal Classes:", len(label_encoder.classes_))
    print("Class Names:", label_encoder.classes_)

    return y, label_encoder


# ==========================================
# 7. GROUP-BASED TRAIN-TEST SPLIT
# ==========================================

def split_data(X, y):

    print("\nCreating Hash-Based Feature Groups...")

    # Identical feature rows receive the same group ID
    groups = pd.util.hash_pandas_object(
        X,
        index=False
    ).to_numpy(dtype=np.uint64)

    print("Total Unique Groups:", len(np.unique(groups)))

    print("\nPerforming Group-Based Train-Test Split...")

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

    y_train = y[train_idx]
    y_test = y[test_idx]

    # Verify group separation
    train_groups = np.unique(groups[train_idx])
    test_groups = np.unique(groups[test_idx])

    common_groups = np.intersect1d(
        train_groups,
        test_groups
    )

    print("\nTraining Features:", X_train.shape)
    print("Testing Features:", X_test.shape)

    print("Training Labels:", y_train.shape)
    print("Testing Labels:", y_test.shape)

    print("Common Groups:", len(common_groups))

    if len(common_groups) != 0:
        raise ValueError(
            "Data Leakage Detected: Common groups found!"
        )

    print("\nTest Class Distribution:")
    print(pd.Series(y_test).value_counts().sort_index())

    print("\nGroup-Based Split Successful!")

    return X_train, X_test, y_train, y_test


# ==========================================
# 8. HANDLE MISSING VALUES
# ==========================================

def handle_missing_values(X_train, X_test):

    imputer = SimpleImputer(strategy="median")

    # Fit only on training data
    X_train = imputer.fit_transform(X_train)

    # Apply training medians to testing data
    X_test = imputer.transform(X_test)

    print("\nMissing Values Handled Successfully!")

    return X_train, X_test, imputer


# ==========================================
# 9. SAVE DATA AND PREPROCESSING OBJECTS
# ==========================================

def save_preprocessed_data(
    X_train, X_test, y_train, y_test,
    imputer, label_encoder, feature_names,
    constant_features, suspicious_features
):

    OUTPUT_DIR.mkdir(exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)

    # Reduce storage size
    X_train = X_train.astype(np.float32)
    X_test = X_test.astype(np.float32)

    # Save training and testing arrays
    np.save(OUTPUT_DIR / "X_train.npy", X_train)
    np.save(OUTPUT_DIR / "X_test.npy", X_test)

    np.save(OUTPUT_DIR / "y_train.npy", y_train)
    np.save(OUTPUT_DIR / "y_test.npy", y_test)

    # Save preprocessing objects
    joblib.dump(imputer, MODELS_DIR / "imputer.pkl")
    joblib.dump(label_encoder, MODELS_DIR / "label_encoder.pkl")

    joblib.dump(
        feature_names,
        MODELS_DIR / "feature_names.pkl"
    )

    joblib.dump(
        constant_features,
        MODELS_DIR / "constant_features.pkl"
    )

    joblib.dump(
        suspicious_features,
        MODELS_DIR / "suspicious_features.pkl"
    )

    print("\nAll Preprocessed Files Saved Successfully!")


# ==========================================
# 10. COMPLETE PREPROCESSING PIPELINE
# ==========================================

def preprocess_data():

    print("\n======================================")
    print("CYBER SECURITY DATA PREPROCESSING")
    print("======================================")

    df = load_data()

    df, constant_features = remove_constant_features(df)

    df, suspicious_features = clean_invalid_values(df)

    X, y = separate_features_target(df)

    feature_names = X.columns.tolist()

    y, label_encoder = encode_labels(y)

    X_train, X_test, y_train, y_test = split_data(X, y)

    X_train, X_test, imputer = handle_missing_values(
        X_train, X_test
    )

    save_preprocessed_data(
        X_train,
        X_test,
        y_train,
        y_test,
        imputer,
        label_encoder,
        feature_names,
        constant_features,
        suspicious_features
    )

    print("\n========== PREPROCESSING COMPLETED ==========")
    print("Training Data:", X_train.shape)
    print("Testing Data:", X_test.shape)
    print("Number of Classes:", len(label_encoder.classes_))


# ==========================================
# 11. EXECUTE PIPELINE
# ==========================================

if __name__ == "__main__":
    preprocess_data()
