import numpy as np
import pandas as pd
import joblib

from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)


# ==========================================
# 1. PROJECT PATHS
# ==========================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

OUTPUT_DIR = PROJECT_DIR / "output"
MODELS_DIR = PROJECT_DIR / "models"


# ==========================================
# 2. LOAD PREPROCESSED DATA
# ==========================================

def load_training_data():

    X_train = np.load(OUTPUT_DIR / "X_train.npy")
    X_test = np.load(OUTPUT_DIR / "X_test.npy")

    y_train = np.load(OUTPUT_DIR / "y_train.npy")
    y_test = np.load(OUTPUT_DIR / "y_test.npy")

    label_encoder = joblib.load(
        MODELS_DIR / "label_encoder.pkl"
    )

    feature_names = joblib.load(
        MODELS_DIR / "feature_names.pkl"
    )

    print("Training Data Loaded Successfully!")
    print("X_train:", X_train.shape)
    print("X_test:", X_test.shape)
    print("Number of Classes:", len(label_encoder.classes_))

    return (
        X_train, X_test,
        y_train, y_test,
        label_encoder, feature_names
    )


# ==========================================
# 3. CREATE RANDOM FOREST MODEL
# ==========================================

def create_model():

    model = RandomForestClassifier(
        n_estimators=50,
        max_depth=20,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    )

    print("\nRandom Forest Model Created!")

    return model


# ==========================================
# 4. TRAIN MODEL
# ==========================================

def train_model(model, X_train, y_train):

    print("\nModel Training Started...")

    model.fit(X_train, y_train)

    print("Model Training Completed!")

    return model


# ==========================================
# 5. EVALUATE MODEL
# ==========================================

def evaluate_model(
    model, X_test, y_test,
    label_encoder, feature_names
):

    print("\nGenerating Predictions...")

    y_pred = model.predict(X_test)

    # Accuracy
    accuracy = accuracy_score(y_test, y_pred)

    # Macro and weighted F1 scores
    macro_f1 = f1_score(
        y_test, y_pred,
        average="macro",
        zero_division=0
    )

    weighted_f1 = f1_score(
        y_test, y_pred,
        average="weighted",
        zero_division=0
    )

    print("\n========== MODEL PERFORMANCE ==========")

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1 Score: {macro_f1:.4f}")
    print(f"Weighted F1 Score: {weighted_f1:.4f}")

    # Classification report
    report = classification_report(
        y_test,
        y_pred,
        labels=np.arange(len(label_encoder.classes_)),
        target_names=label_encoder.classes_,
        zero_division=0
    )

    print("\nClassification Report:")
    print(report)

    # Save classification report
    report_dict = classification_report(
        y_test,
        y_pred,
        labels=np.arange(len(label_encoder.classes_)),
        target_names=label_encoder.classes_,
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report_dict).transpose()

    report_df.to_csv(
        OUTPUT_DIR / "classification_report.csv"
    )

    # Confusion matrix
    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=np.arange(len(label_encoder.classes_))
    )

    cm_df = pd.DataFrame(
        cm,
        index=label_encoder.classes_,
        columns=label_encoder.classes_
    )

    cm_df.to_csv(OUTPUT_DIR / "confusion_matrix.csv")

    print("Confusion Matrix Saved!")

    # Feature importance
    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": model.feature_importances_
    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    importance_df.to_csv(
        OUTPUT_DIR / "feature_importance.csv",
        index=False
    )

    print("\nTop 10 Important Features:")
    print(importance_df.head(10).to_string(index=False))

    return y_pred


# ==========================================
# 6. SAVE TRAINED MODEL
# ==========================================

def save_model(model):

    MODELS_DIR.mkdir(exist_ok=True)

    model_path = MODELS_DIR / "random_forest_model.pkl"

    joblib.dump(model, model_path)

    print("\nTrained Model Saved Successfully!")
    print("Location:", model_path)


# ==========================================
# 7. LOAD MODEL FOR FUTURE PREDICTIONS
# ==========================================

def load_model():

    model_path = MODELS_DIR / "random_forest_model.pkl"

    model = joblib.load(model_path)

    return model


def predict_traffic(model, input_data, label_encoder):

    prediction = model.predict(input_data)

    return label_encoder.inverse_transform(prediction)


# ==========================================
# 8. COMPLETE ML PIPELINE
# ==========================================

def run_ml_pipeline():

    (
        X_train, X_test,
        y_train, y_test,
        label_encoder, feature_names
    ) = load_training_data()

    model = create_model()

    model = train_model(model, X_train, y_train)

    evaluate_model(
        model,
        X_test,
        y_test,
        label_encoder,
        feature_names
    )

    save_model(model)

    print("\n========== ML PIPELINE COMPLETED ==========")


# ==========================================
# 9. EXECUTION
# ==========================================

if __name__ == "__main__":

    run_ml_pipeline()