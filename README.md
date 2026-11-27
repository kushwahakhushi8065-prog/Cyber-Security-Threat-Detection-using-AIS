# Cyber Security Threat Detection using Artificial Immune System (AIS)

A machine learning and Artificial Immune System (AIS) based project for detecting malicious network traffic using the CICIDS2017 dataset.

The project implements Random Forest, AIS Negative Selection Algorithm, and a Hybrid Detection Model, supported by a Streamlit dashboard.

## 1. Project Overview

This project focuses on identifying benign and malicious network traffic using machine learning and bio-inspired detection techniques.

It uses the CICIDS2017 dataset containing 15 traffic classes. Random Forest performs multiclass classification, while AIS and the Hybrid Model support binary BENIGN vs MALICIOUS detection.

## 2. Project Objectives

- Analyze network traffic using the CICIDS2017 dataset.
- Clean and preprocess network traffic records.
- Train a Random Forest classification model.
- Implement the Artificial Immune System Negative Selection Algorithm.
- Develop a Hybrid Detection Model.
- Compare model performance using evaluation metrics.
- Display predictions and model results through a Streamlit dashboard.

## 3. Dataset Description

**Dataset:** CICIDS2017

The dataset contains benign network traffic and multiple attack categories.

- Original records: 2,574,264
- Cleaned records: 2,522,362
- Original features: 78
- Features after constant-feature removal: 70
- Traffic classes: 15
- Dataset files processed: 8 CSV files

### Attack categories

BENIGN, Bot, DDoS, DoS GoldenEye, DoS Hulk, DoS Slowhttptest, DoS slowloris, FTP-Patator, Heartbleed, Infiltration, PortScan, SSH-Patator, Web Attack Brute Force, Web Attack SQL Injection, and Web Attack XSS.

The CICIDS2017 dataset is not included in this repository. Users must obtain the dataset separately and place its CSV files in the `dataset/` directory.

## 4. Technologies and Libraries

- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib
- Streamlit

## 5. Models Implemented

### Random Forest

A supervised machine learning algorithm used for multiclass network traffic classification.

### Artificial Immune System (AIS)

Implements the Negative Selection Algorithm to distinguish benign traffic from potentially malicious traffic.

### Hybrid Detection Model

Combines Random Forest and AIS-based detection to support binary network traffic classification.

## 6. Data Preprocessing

The preprocessing pipeline includes:

- Loading and combining eight CICIDS2017 CSV files.
- Cleaning column names and network traffic data.
- Removing duplicate records.
- Handling missing labels and invalid values.
- Checking duplicate feature patterns with different labels.
- Removing constant features.
- Encoding target labels.
- Splitting data into training and testing sets.
- Applying median imputation using training data.
- Saving processed datasets and preprocessing artifacts.

The final model input contains 70 features.

## 7. Project Workflow

1. Dataset collection
2. Data understanding and exploratory data analysis
3. Data cleaning
4. Feature preprocessing
5. Label encoding
6. Train-test splitting
7. Random Forest model training
8. AIS Negative Selection implementation
9. Hybrid model development
10. Model evaluation and comparison
11. Streamlit dashboard development

## 8. Project Structure

```text
CyberSecurity_AIS/
├── dataset/
├── notebooks/
│   ├── data_preprocessing.ipynb
│   ├── data_understanding.py
│   └── EDA.ipynb
├── src/
│   ├── clean_dataset.py
│   ├── preprocessing.py
│   ├── ml_model.py
│   ├── ais.py
│   ├── hybrid_model.py
│   ├── evaluation.py
│   ├── model_comparison.py
│   └── explainability.py
├── models/
├── output/
├── app.py
├── requirements.txt
└── README.md
```

## 9. Streamlit Dashboard

The project includes a Streamlit dashboard with the following sections:

- Project Overview
- Model Comparison
- Model Evaluation
- Traffic Detection

The dashboard provides an interface to explore model results and test network traffic records.

## 10. Model Evaluation and Results

The models are evaluated using Accuracy, Precision, Recall, and F1 Score.

| Model | Accuracy | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| Random Forest | 99.47% | 97.01% | 99.93% | 98.45% |
| AIS | 75.41% | 33.13% | 44.80% | 38.09% |
| Hybrid Model | 84.20% | 51.67% | 99.94% | 68.12% |

**Observation:** Random Forest achieved the highest overall F1 Score in the current evaluation. The Hybrid Model achieved high recall, but its lower precision indicates that further false-positive reduction is needed.

These results represent the current saved evaluation outputs and may change after further validation.

## 11. How to Run the Project

### Step 1: Clone the repository

```bash
git clone https://github.com/kushwahakhushi8065-prog/Cyber-Security-Threat-Detection-using-AIS.git
cd Cyber-Security-Threat-Detection-using-AIS
```

### Step 2: Create a virtual environment

```bash
python -m venv venv
```

### Step 3: Activate the environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### Step 4: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Run the dashboard

```bash
streamlit run app.py
```

Note: The CICIDS2017 dataset is required to rerun the complete data processing and training pipeline. Pretrained model artifacts required by the dashboard are included in the repository.

## 12. Current Progress

- Dataset understanding and EDA completed.
- Data cleaning and preprocessing implemented.
- Random Forest model implemented.
- AIS Negative Selection Algorithm implemented.
- Hybrid model implemented.
- Model evaluation and comparison implemented.
- Streamlit dashboard implemented.

## 13. Project Status

**Work in Progress**

Further improvements and validation are planned, particularly for reducing false positives and strengthening the reliability of the detection system.

## Author

**Unnati Kushwaha**

GitHub: [kushwahakhushi8065-prog](https://github.com/kushwahakhushi8065-prog)
