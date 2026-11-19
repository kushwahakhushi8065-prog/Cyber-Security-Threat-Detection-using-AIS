
# =====================================================
# CYBER SECURITY THREAT DETECTION USING AIS
# FEATURE IMPORTANCE AND EXPLAINABILITY
# =====================================================

import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt


# =====================================================
# 1. PROJECT PATHS
# =====================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

MODEL_DIR = os.path.join(BASE_DIR, "models")
OUTPUT_DIR = os.path.join(BASE_DIR, "output")

REPORT_DIR = os.path.join(
    OUTPUT_DIR, "evaluation_reports"
)

GRAPH_DIR = os.path.join(
    OUTPUT_DIR, "visualizations"
)

os.makedirs(REPORT_DIR, exist_ok=True)
os.makedirs(GRAPH_DIR, exist_ok=True)


print("\n====================================")
print("FEATURE IMPORTANCE ANALYSIS STARTED")
print("====================================")


# =====================================================
# 2. LOAD RANDOM FOREST MODEL
# =====================================================

print("\nLoading Random Forest Model...")

model_path = os.path.join(
    MODEL_DIR, "random_forest_model.pkl"
)

rf_model = joblib.load(model_path)

print("Random Forest Model Loaded Successfully!")


# =====================================================
# 3. LOAD FEATURE NAMES
# =====================================================

print("\nLoading Feature Names...")

feature_path = os.path.join(
    MODEL_DIR, "feature_names.pkl"
)

feature_names = joblib.load(feature_path)

feature_names = list(feature_names)

print("Feature Names Loaded Successfully!")
print("Total Features:", len(feature_names))


# =====================================================
# 4. EXTRACT FEATURE IMPORTANCE
# =====================================================

print("\nExtracting Feature Importance...")

if not hasattr(rf_model, "feature_importances_"):
    raise ValueError(
        "The loaded model does not support feature importance."
    )

importances = rf_model.feature_importances_

if len(importances) != len(feature_names):
    raise ValueError(
        "Mismatch between model features and feature names!"
    )

print("Feature Importance Extracted Successfully!")


# =====================================================
# 5. CREATE FEATURE IMPORTANCE DATAFRAME
# =====================================================

feature_df = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importances
})

feature_df = feature_df.sort_values(
    by="Importance",
    ascending=False
).reset_index(drop=True)

feature_df["Rank"] = feature_df.index + 1

feature_df = feature_df[
    ["Rank", "Feature", "Importance"]
]


# =====================================================
# 6. DISPLAY TOP 20 FEATURES
# =====================================================

top_20 = feature_df.head(20)

print("\n====================================")
print("TOP 20 IMPORTANT FEATURES")
print("====================================")

print(top_20.to_string(index=False))


# =====================================================
# 7. SAVE COMPLETE FEATURE IMPORTANCE REPORT
# =====================================================

report_path = os.path.join(
    REPORT_DIR,
    "feature_importance.csv"
)

feature_df.to_csv(report_path, index=False)

print("\nComplete Feature Report Saved:")
print(report_path)


# =====================================================
# 8. SAVE TOP 20 FEATURES
# =====================================================

top20_path = os.path.join(
    REPORT_DIR,
    "top_20_features.csv"
)

top_20.to_csv(top20_path, index=False)

print("\nTop 20 Features Saved:")
print(top20_path)


# =====================================================
# 9. GENERATE FEATURE IMPORTANCE GRAPH
# =====================================================

print("\nGenerating Feature Importance Graph...")

plt.figure(figsize=(12, 8))

plot_data = top_20.sort_values(
    by="Importance",
    ascending=True
)

plt.barh(
    plot_data["Feature"],
    plot_data["Importance"]
)

plt.xlabel("Feature Importance Score")
plt.ylabel("Network Features")

plt.title(
    "Top 20 Important Features - Random Forest"
)

plt.tight_layout()

graph_path = os.path.join(
    GRAPH_DIR,
    "feature_importance.png"
)

plt.savefig(graph_path, dpi=300)

plt.close()

print("\nFeature Importance Graph Saved:")
print(graph_path)


# =====================================================
# 10. DISPLAY TOP 5 FEATURES
# =====================================================

print("\n====================================")
print("TOP 5 MOST IMPORTANT FEATURES")
print("====================================")

for _, row in feature_df.head(5).iterrows():

    print(
        f"{int(row['Rank'])}. "
        f"{row['Feature']} : "
        f"{row['Importance']:.6f}"
    )


# =====================================================
# 11. FINAL STATUS
# =====================================================

print("\n====================================")
print("FEATURE IMPORTANCE ANALYSIS COMPLETED!")
print("====================================")

print("Total Features Analysed:", len(feature_df))
print("Top 20 Features Generated Successfully!")

print("\nReports Folder:", REPORT_DIR)
print("Visualizations Folder:", GRAPH_DIR)
