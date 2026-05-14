# model.py
import pandas as pd
import numpy as np
import shap
import pickle
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
from imblearn.over_sampling import SMOTE

# Load data
df = pd.read_csv('stroke-data-balanced.csv')
df = df.dropna()  # Drop rows with missing values

# Encode categorical features
for col in df.select_dtypes('object').columns:
    df[col] = LabelEncoder().fit_transform(df[col])

# Define features and target
X = df.drop(['stroke', 'id'], axis=1)
y = df['stroke']

# Handle imbalance with SMOTE
smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X, y)

print(f"Original dataset shape: {X.shape}, {y.value_counts().to_dict()}")
print(f"Resampled dataset shape: {X_res.shape}, {pd.Series(y_res).value_counts().to_dict()}")

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_res, y_res, stratify=y_res, test_size=0.2, random_state=42
)

# Train model with class weights
model = RandomForestClassifier(
    n_estimators=200, 
    random_state=42, 
    class_weight="balanced"
)
model.fit(X_train, y_train)

# ---- Model Evaluation ----
y_pred = model.predict(X_test)
y_proba = model.predict_proba(X_test)[:, 1]

print("\n--- Model Evaluation ---")
print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred, digits=4))
print(f"ROC-AUC: {roc_auc_score(y_test, y_proba):.4f}")

# Cross-validation (with AUC scoring)
cv_scores = cross_val_score(model, X_res, y_res, cv=5, scoring='roc_auc')
print(f"\nCross-Validation ROC-AUC Scores: {cv_scores}")
print(f"Mean ROC-AUC: {np.mean(cv_scores):.4f}")

# ---- SHAP Explainer ----
explainer = shap.Explainer(model, X_train)

# Save model, explainer, and feature columns
with open('model.pkl', 'wb') as f:
    pickle.dump(model, f)

with open('explainer.pkl', 'wb') as f:
    pickle.dump(explainer, f)

with open('columns.pkl', 'wb') as f:
    pickle.dump(X_train.columns.tolist(), f)

print("\nModel, SHAP explainer, and column order saved successfully.")
