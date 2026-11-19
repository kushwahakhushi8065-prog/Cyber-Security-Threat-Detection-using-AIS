
import streamlit as st
import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.neighbors import NearestNeighbors


# ==================================================
# 1. PROJECT PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "output"


# ==================================================
# 2. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Cyber Security Threat Detection Using AIS",
    page_icon="🛡️",
    layout="wide"
)


# ==================================================
# 3. LOAD TRAINED MODELS
# ==================================================

@st.cache_resource
def load_models():

    rf_model = joblib.load(
        MODEL_DIR / "random_forest_model.pkl"
    )

    label_encoder = joblib.load(
        MODEL_DIR / "label_encoder.pkl"
    )

    feature_names = joblib.load(
        MODEL_DIR / "feature_names.pkl"
    )

    imputer = joblib.load(
        MODEL_DIR / "imputer.pkl"
    )

    ais_scaler = joblib.load(
        MODEL_DIR / "ais_scaler.pkl"
    )

    detection_radius = joblib.load(
        MODEL_DIR / "ais_detection_radius.pkl"
    )

    ais_detectors = np.load(
        MODEL_DIR / "ais_detectors.npy"
    )

    detector_model = NearestNeighbors(
        n_neighbors=1,
        algorithm="brute",
        n_jobs=-1
    )

    detector_model.fit(ais_detectors)

    return (
        rf_model,
        label_encoder,
        feature_names,
        imputer,
        ais_scaler,
        detection_radius,
        detector_model
    )


try:

    (
        rf_model,
        label_encoder,
        feature_names,
        imputer,
        ais_scaler,
        detection_radius,
        detector_model
    ) = load_models()

except Exception as e:

    st.error(f"Model loading failed: {e}")
    st.stop()


# ==================================================
# 4. SIDEBAR NAVIGATION
# ==================================================

st.sidebar.title("🛡️ Cyber Security AIS")

page = st.sidebar.radio(
    "Navigation",
    [
        "Project Overview",
        "Model Comparison",
        "Model Evaluation",
        "Traffic Detection"
    ]
)


# ==================================================
# 5. PROJECT OVERVIEW
# ==================================================

if page == "Project Overview":

    st.title("🛡️ Cyber Security Threat Detection Using AIS")

    st.write(
        """
        This project detects malicious network traffic
        using Artificial Immune System (AIS) and Machine Learning.

        It analyzes network traffic and classifies it
        as BENIGN or MALICIOUS.
        """
    )

    st.subheader("Project Objectives")

    st.markdown(
        """
        - Analyze network traffic.
        - Identify normal and malicious traffic.
        - Implement Artificial Immune System.
        - Compare Random Forest, AIS and Hybrid Models.
        - Detect cyber attacks using uploaded network traffic.
        """
    )

    st.subheader("Dataset Information")

    col1, col2, col3 = st.columns(3)

    col1.metric("Dataset", "CICIDS2017")
    col2.metric("Attack Classes", len(label_encoder.classes_))
    col3.metric("Features", len(feature_names))

    st.subheader("Models Used")

    col1, col2, col3 = st.columns(3)

    col1.info("Random Forest\n\nMulticlass Classification")

    col2.info(
        "Artificial Immune System\n\nNegative Selection Algorithm"
    )

    col3.info("Hybrid Model\n\nRandom Forest + AIS")


# ==================================================
# 6. MODEL COMPARISON
# ==================================================

elif page == "Model Comparison":

    st.title("📊 Model Comparison")

    comparison_file = OUTPUT_DIR / "model_comparison.csv"
    graph_file = OUTPUT_DIR / "model_comparison.png"

    if comparison_file.exists():

        comparison_df = pd.read_csv(comparison_file)

        st.subheader("Performance Comparison")

        st.dataframe(
            comparison_df,
            use_container_width=True
        )

    else:

        st.warning("Model comparison CSV file not found.")

    if graph_file.exists():

        st.subheader("Model Performance Graph")

        st.image(
            str(graph_file),
            use_container_width=True
        )

    else:

        st.warning("Model comparison graph not found.")


# ==================================================
# 7. MODEL EVALUATION
# ==================================================

elif page == "Model Evaluation":

    st.title("📈 Model Evaluation")

    st.write(
        "Evaluation reports and confusion matrices of trained models."
    )

    evaluation_files = [
        "classification_report.csv",
        "confusion_matrix.csv",
        "ais_classification_report.csv",
        "ais_confusion_matrix.csv",
        "hybrid_classification_report.csv",
        "hybrid_confusion_matrix.csv"
    ]

    for filename in evaluation_files:

        file_path = OUTPUT_DIR / filename

        if file_path.exists():

            st.subheader(
                filename.replace("_", " ").replace(".csv", "").title()
            )

            try:

                df = pd.read_csv(file_path)

                st.dataframe(
                    df,
                    use_container_width=True
                )

            except Exception as e:

                st.warning(f"Could not read {filename}: {e}")


# ==================================================
# 8. TRAFFIC DETECTION
# ==================================================

elif page == "Traffic Detection":

    st.title("🔍 Network Traffic Detection")

    st.write(
        """
        Upload a preprocessed network traffic CSV file.
        It must contain the same 70 numerical features
        used during model training.
        """
    )

    uploaded_file = st.file_uploader(
        "Upload Network Traffic CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            uploaded_df = pd.read_csv(uploaded_file)

            if uploaded_df.empty:
                st.error("Uploaded CSV is empty.")
                st.stop()

            st.subheader("Uploaded Data Preview")

            st.dataframe(
                uploaded_df.head(),
                use_container_width=True
            )

            st.write(f"Uploaded Records: {len(uploaded_df)}")

            # --------------------------------------
            # FEATURE VALIDATION
            # --------------------------------------

            expected_features = list(feature_names)

            missing_features = [
                col for col in expected_features
                if col not in uploaded_df.columns
            ]

            if missing_features:

                st.error(
                    f"Missing {len(missing_features)} required features."
                )

                st.write(missing_features)
                st.stop()

            # --------------------------------------
            # PREPARE INPUT DATA
            # --------------------------------------

            X = uploaded_df[expected_features].copy()

            X = X.apply(
                pd.to_numeric,
                errors="coerce"
            )

            X = X.replace(
                [np.inf, -np.inf],
                np.nan
            )

            X = X.astype(np.float64)

            if np.isinf(X.to_numpy()).any():
                st.error("Input contains infinite values.")
                st.stop()

            # --------------------------------------
            # APPLY SAVED IMPUTER
            # --------------------------------------

            missing_count = int(X.isna().sum().sum())

            if missing_count > 0:

                st.warning(
                    f"{missing_count} missing or invalid values found. "
                    "Applying saved training imputer."
                )

                X = pd.DataFrame(
                    imputer.transform(X),
                    columns=expected_features
                )

            # --------------------------------------
            # RANDOM FOREST PREDICTIONS
            # --------------------------------------

            with st.spinner("Generating Random Forest predictions..."):

                rf_predictions = rf_model.predict(X)

            decoded_labels = label_encoder.inverse_transform(
                rf_predictions.astype(int)
            )

            rf_binary = np.array([
                0 if str(label).strip().upper() == "BENIGN" else 1
                for label in decoded_labels
            ])

            # --------------------------------------
            # AIS PREDICTIONS - BATCH PROCESSING
            # --------------------------------------

            ais_predictions = []

            batch_size = 10000

            with st.spinner("Generating AIS predictions..."):

                for start in range(0, len(X), batch_size):

                    end = min(start + batch_size, len(X))

                    batch = X.iloc[start:end]

                    batch_scaled = ais_scaler.transform(batch)

                    distances, _ = detector_model.kneighbors(
                        batch_scaled
                    )

                    batch_predictions = (
                        distances.ravel() <= detection_radius
                    ).astype(int)

                    ais_predictions.extend(batch_predictions)

            ais_binary = np.array(
                ais_predictions,
                dtype=int
            )

            # --------------------------------------
            # HYBRID PREDICTIONS
            # --------------------------------------

            hybrid_binary = np.logical_or(
                rf_binary,
                ais_binary
            ).astype(int)

            # --------------------------------------
            # RESULT DATAFRAME
            # --------------------------------------

            results = pd.DataFrame({

                "Random Forest": np.where(
                    rf_binary == 1,
                    "MALICIOUS",
                    "BENIGN"
                ),

                "AIS": np.where(
                    ais_binary == 1,
                    "MALICIOUS",
                    "BENIGN"
                ),

                "Hybrid Model": np.where(
                    hybrid_binary == 1,
                    "MALICIOUS",
                    "BENIGN"
                )

            })

            # --------------------------------------
            # DETECTION SUMMARY
            # --------------------------------------

            st.divider()

            st.subheader("Detection Summary")

            total_records = len(results)

            hybrid_malicious = int(
                (hybrid_binary == 1).sum()
            )

            hybrid_benign = int(
                (hybrid_binary == 0).sum()
            )

            col1, col2, col3 = st.columns(3)

            col1.metric("Total Records", total_records)
            col2.metric("Malicious Traffic", hybrid_malicious)
            col3.metric("Benign Traffic", hybrid_benign)

            # --------------------------------------
            # INDIVIDUAL MODEL COUNTS
            # --------------------------------------

            st.divider()

            st.subheader("Individual Model Detection Summary")

            col1, col2, col3 = st.columns(3)

            col1.metric(
                "Random Forest",
                int(rf_binary.sum())
            )

            col2.metric(
                "AIS",
                int(ais_binary.sum())
            )

            col3.metric(
                "Hybrid Model",
                int(hybrid_binary.sum())
            )

            # --------------------------------------
            # MODEL PREDICTIONS
            # --------------------------------------

            st.divider()

            st.subheader("Model Predictions")

            st.dataframe(
                results,
                use_container_width=True
            )

            # --------------------------------------
            # DOWNLOAD RESULTS
            # --------------------------------------

            download_df = pd.concat(
                [
                    uploaded_df.reset_index(drop=True),
                    results.reset_index(drop=True)
                ],
                axis=1
            )

            csv_data = download_df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="Download Detection Results",
                data=csv_data,
                file_name="cyber_security_detection_results.csv",
                mime="text/csv"
            )

            st.success(
                "Traffic detection completed successfully!"
            )

        except Exception as e:

            st.error(
                f"Error during traffic detection: {e}"
            )


# ==================================================
# 9. FOOTER
# ==================================================

st.sidebar.divider()

st.sidebar.caption(
    "Cyber Security Threat Detection Using AIS"
)

st.sidebar.caption(
    "Random Forest | AIS | Hybrid Model"
)
