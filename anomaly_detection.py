
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
# Load the credit card transaction dataset
df = pd.read_csv("data/creditcard.csv")

# Display basic information
print("========== DATASET OVERVIEW ==========")
print("Dataset Shape:", df.shape)

print("\n========== FIRST 5 RECORDS ==========")
print(df.head())

print("\n========== COLUMN NAMES ==========")
print(df.columns.tolist())

print("\n========== DATASET INFORMATION ==========")
df.info()

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== FRAUD DISTRIBUTION ==========")
print(df["Class"].value_counts())

print("\n========== FRAUD PERCENTAGE ==========")
print(df["Class"].value_counts(normalize=True) * 100)


import pandas as pd

# Load the credit card transaction dataset
df = pd.read_csv("data/creditcard.csv")

# Display basic information
print("========== DATASET OVERVIEW ==========")
print("Dataset Shape:", df.shape)

print("\n========== FIRST 5 RECORDS ==========")
print(df.head())

print("\n========== COLUMN NAMES ==========")
print(df.columns.tolist())

print("\n========== DATASET INFORMATION ==========")
df.info()

print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

print("\n========== FRAUD DISTRIBUTION ==========")
print(df["Class"].value_counts())

print("\n========== FRAUD PERCENTAGE ==========")
print(df["Class"].value_counts(normalize=True) * 100)


# Transaction amount statistics
print("\n========== TRANSACTION AMOUNT ANALYSIS ==========")

print("Average Amount:", df["Amount"].mean())
print("Maximum Amount:", df["Amount"].max())
print("Minimum Amount:", df["Amount"].min())
print("Median Amount:", df["Amount"].median())

# Compare transaction amounts by class
print("\n========== AMOUNT BY TRANSACTION TYPE ==========")

print(
    df.groupby("Class")["Amount"].agg(
        ["count", "mean", "median", "max"]
    )
)

# Visualize transaction amounts
plt.figure(figsize=(9, 5))

sns.boxplot(
    x="Class",
    y="Amount",
    data=df
)

plt.title("Transaction Amount Distribution by Class")
plt.xlabel("Class (0 = Legitimate, 1 = Fraudulent)")
plt.ylabel("Transaction Amount")
plt.tight_layout()
plt.show()


from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Separate input features and target
X = df.drop("Class", axis=1)
y = df["Class"]

# Split dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Scale transaction amount and time
scaler = StandardScaler()

X_train[["Amount", "Time"]] = scaler.fit_transform(
    X_train[["Amount", "Time"]]
)

X_test[["Amount", "Time"]] = scaler.transform(
    X_test[["Amount", "Time"]]
)

print("\n========== DATA PREPARATION ==========")
print("Training Features:", X_train.shape)
print("Testing Features:", X_test.shape)

print("\nTraining Fraud Distribution:")
print(y_train.value_counts())

print("\nTesting Fraud Distribution:")
print(y_test.value_counts())

print("\nData preparation completed successfully!")

from sklearn.ensemble import IsolationForest

# Create the Isolation Forest model
model = IsolationForest(
    n_estimators=100,
    contamination="auto",
    random_state=42
)

# Train the model
model.fit(X_train)

print("\n========== MODEL TRAINING ==========")
print("Isolation Forest model trained successfully!")


# Generate predictions
predictions = model.predict(X_test)

# Convert predictions:
# Isolation Forest: -1 = Anomaly, 1 = Normal
# Our dataset: 1 = Fraud, 0 = Legitimate

y_pred = [1 if prediction == -1 else 0 for prediction in predictions]

# Display prediction counts
print("\n========== ANOMALY DETECTION RESULTS ==========")

print("Total Test Transactions:", len(y_pred))
print("Predicted Fraudulent Transactions:", sum(y_pred))
print("Predicted Legitimate Transactions:", len(y_pred) - sum(y_pred))

print("\nPrediction process completed!")


from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    average_precision_score
)

# Calculate confusion matrix
cm = confusion_matrix(y_test, y_pred)

print("\n========== CONFUSION MATRIX ==========")
print(cm)

# Classification report
print("\n========== CLASSIFICATION REPORT ==========")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["Legitimate", "Fraud"],
        zero_division=0
    )
)

# Average Precision Score
ap_score = average_precision_score(y_test, y_pred)

print("\n========== MODEL PERFORMANCE ==========")
print("Average Precision Score:", round(ap_score, 4))

# Visualize confusion matrix
plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Legitimate", "Fraud"],
    yticklabels=["Legitimate", "Fraud"]
)

plt.title("Confusion Matrix - Isolation Forest")
plt.xlabel("Predicted Class")
plt.ylabel("Actual Class")
plt.tight_layout()
plt.show()


# Calculate anomaly scores
anomaly_scores = model.decision_function(X_test)

# Create a results DataFrame
results = pd.DataFrame({
    "Actual_Class": y_test.values,
    "Predicted_Class": y_pred,
    "Anomaly_Score": anomaly_scores,
    "Transaction_Amount": df.loc[X_test.index, "Amount"].values
})

# Sort by anomaly score (lowest = most suspicious)
suspicious_transactions = results.sort_values(
    by="Anomaly_Score",
    ascending=True
)

print("\n========== TOP 10 SUSPICIOUS TRANSACTIONS ==========")
print(suspicious_transactions.head(10).to_string(index=False))

# Count actual fraud cases among the top 10
actual_frauds = suspicious_transactions.head(10)["Actual_Class"].sum()

print("\nActual Fraud Cases in Top 10:", actual_frauds)


from sklearn.metrics import average_precision_score

# Get continuous anomaly scores
# Lower Isolation Forest scores indicate greater anomaly
anomaly_scores = model.decision_function(X_test)

# Reverse scores so higher values indicate greater fraud suspicion
fraud_scores = -anomaly_scores

# Calculate improved Average Precision
improved_ap = average_precision_score(y_test, fraud_scores)

print("\n========== IMPROVED MODEL EVALUATION ==========")
print("Average Precision (using anomaly scores):", round(improved_ap, 4))


import os
import joblib

# Create models folder
os.makedirs("models", exist_ok=True)

# Save trained model and scaler
joblib.dump(model, "models/isolation_forest.pkl")
joblib.dump(scaler, "models/scaler.pkl")

print("\n========== MODEL SAVING ==========")
print("Model saved: models/isolation_forest.pkl")
print("Scaler saved: models/scaler.pkl")
print("Both files saved successfully!")


# Create output folder
os.makedirs("outputs", exist_ok=True)

# Save the top 100 most suspicious transactions
top_suspicious = suspicious_transactions.head(100)

top_suspicious.to_csv(
    "outputs/suspicious_transactions.csv",
    index=False
)

print("\n========== EXPORT RESULTS ==========")
print("Total transactions exported:", len(top_suspicious))
print("File saved: outputs/suspicious_transactions.csv")
