# Transaction Anomaly Detector 🔍

A beginner-friendly Machine Learning project that identifies unusual credit card transactions using the Isolation Forest algorithm.

## Project Overview

This project analyzes real-world credit card transaction data and detects potentially suspicious transactions using unsupervised anomaly detection.

## Dataset

- **Dataset:** Credit Card Fraud Detection
- **Source:** [Kaggle – Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)
- **Records:** 284,807 transactions
- **Target column:** `Class`
- `0` = Legitimate transaction
- `1` = Fraudulent transaction

Download `creditcard.csv` and place it inside the `data` folder before running the project.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

## Machine Learning Algorithm

**Isolation Forest**

An unsupervised machine learning algorithm used to identify unusual patterns in transaction data.

## Project Features

- Dataset exploration and analysis
- Fraud distribution visualization
- Transaction amount analysis
- Data preprocessing and feature scaling
- Isolation Forest model training
- Anomaly detection
- Precision, Recall and F1-score evaluation
- Average Precision evaluation using anomaly scores
- Suspicious transaction identification
- Exporting suspicious transactions to CSV
- Saving the trained model

## Project Structure

```text
transaction-anomaly-detector/
│
├── data/
│   └── creditcard.csv
│
├── models/
│   ├── isolation_forest.pkl
│   └── scaler.pkl
│
├── outputs/
│   └── suspicious_transactions.csv
│
├── anomaly_detection.py
├── requirements.txt
├── README.md
└── .gitignore
```

## How to Run

1. Clone this repository.
2. Install the required libraries:

   `python -m pip install -r requirements.txt`

3. Download the dataset and place it in `data/creditcard.csv`.
4. Run the Python program:

   `python anomaly_detection.py`

## Important Note

Isolation Forest identifies unusual transactions, not confirmed fraud. Its anomaly predictions should be investigated rather than treated as definitive fraud classifications.

## Author

MCA Student | Aspiring AI & Machine Learning Engineer
