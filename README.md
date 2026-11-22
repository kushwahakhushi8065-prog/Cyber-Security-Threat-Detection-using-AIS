

# Cyber Security Threat Detection using Artificial Immune System (AIS)



## 1. Project Overview



This project focuses on detecting malicious network traffic using Machine Learning and Artificial Immune System (AIS).



It uses the CICIDS2017 dataset to classify network traffic as BENIGN or MALICIOUS.



The project combines Random Forest and the AIS Negative Selection Algorithm to develop a hybrid threat detection system.



## 2. Project Objectives



\- Detect malicious network traffic.

\- Identify normal and suspicious network activities.

\- Apply machine learning for traffic classification.

\- Implement AIS using the Negative Selection Algorithm.

\- Combine ML and AIS through a hybrid model.

\- Display prediction results using a Streamlit dashboard.



## 3. Dataset



\*\*Dataset:\*\* CICIDS2017



The dataset contains network traffic records representing benign activities and different cyberattacks.



Attack categories include:

\- DDoS

\- DoS

\- PortScan

\- Bot

\- FTP-Patator

\- SSH-Patator

\- Web Attacks

\- Infiltration

\- Heartbleed



## 4. Technologies and Libraries



\- Python

\- Pandas

\- NumPy

\- Scikit-learn

\- Matplotlib

\- Joblib

\- Streamlit



## 5. Models Implemented



### Random Forest

A supervised machine learning algorithm used to classify network traffic.



### Artificial Immune System (AIS)

Uses the Negative Selection Algorithm to identify potentially abnormal network traffic based on normal traffic patterns.



### Hybrid Model

Combines Random Forest and AIS predictions for malicious traffic detection.



## 6. Project Workflow



1\. Load the CICIDS2017 dataset.

2\. Perform data understanding and exploratory data analysis.

3\. Clean and preprocess network traffic records.

4\. Prepare training and testing datasets.

5\. Train the Random Forest model.

6\. Implement the AIS Negative Selection Algorithm.

7\. Combine both approaches using a hybrid model.

8\. Evaluate model performance.

9\. Display predictions through the Streamlit dashboard.



## 7. Project Structure



```text

CyberSecurity\_AIS/

â”œâ”€â”€ notebooks/

â”œâ”€â”€ src/

â”œâ”€â”€ models/

â”œâ”€â”€ output/

â”œâ”€â”€ app.py

â”œâ”€â”€ requirements.txt

â”œâ”€â”€ README.md

â””â”€â”€ .gitignore

```



## 8. Dashboard



The project includes a Streamlit-based dashboard for displaying network traffic predictions and model results.



## 9. Current Progress



\- Dataset understanding and EDA completed.

\- Data cleaning and preprocessing implemented.

\- Random Forest model implemented.

\- AIS Negative Selection Algorithm implemented.

\- Hybrid model implemented.

\- Model comparison implemented.

\- Leakage-resistant evaluation is in progress.



## 10. Project Status



\*\*Work in Progress\*\*



Further validation and improvements are planned to strengthen the reliability of the detection system.
