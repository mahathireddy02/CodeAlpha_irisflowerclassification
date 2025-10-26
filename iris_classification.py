import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

# ========== CONFIG ==========
DATA_PATH = "Iris.csv"   # put Iris.csv in the same folder as this script
RANDOM_STATE = 42
TEST_SIZE = 0.2
MODEL_OUT = "iris_random_forest.joblib"

# ========== 1. Load dataset ==========
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"{DATA_PATH} not found. Download the dataset from Kaggle and place Iris.csv here.")

df = pd.read_csv(DATA_PATH)
print("First 5 rows of the dataset:")
print(df.head())
print("\nData shape:", df.shape)
print("\nColumns:", df.columns.tolist())

# Some Kaggle versions include an 'Id' column; drop if present
if "Id" in df.columns:
    df = df.drop(columns=["Id"])

# ========== 2. Quick EDA ==========
print("\nClass distribution:")
print(df['Species'].value_counts())

# ========== 3. Prepare X, y ==========
X = df.drop(columns=["Species"])
y = df["Species"]

# Encode labels to integers
le = LabelEncoder()
y_encoded = le.fit_transform(y)   # setosa -> 0, versicolor -> 1, virginica -> 2
print("\nEncoded classes:", dict(zip(le.classes_, le.transform(le.classes_))))

# ========== 4. Train/test split (stratified) ==========
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_encoded
)

print(f"\nTrain size: {X_train.shape[0]}, Test size: {X_test.shape[0]}")

# ========== 5. Feature scaling ==========
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ========== 6. Train Random Forest ==========
clf = RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE)
clf.fit(X_train_scaled, y_train)

# Cross-validated score (stratified k-fold)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
cv_scores = cross_val_score(clf, scaler.transform(X), y_encoded, cv=cv, scoring="accuracy")
print("\nCross-validation accuracies (5-fold):", np.round(cv_scores, 4))
print("CV mean accuracy:", np.round(cv_scores.mean(), 4))

# ========== 7. Evaluate on test set ==========
y_pred = clf.predict(X_test_scaled)
acc = accuracy_score(y_test, y_pred)
print("\nTest accuracy:", np.round(acc, 4))
print("\nClassification report:")
print(classification_report(y_test, y_pred, target_names=le.classes_))

print("\nConfusion matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

# Plot confusion matrix
plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt="d", xticklabels=le.classes_, yticklabels=le.classes_)
plt.xlabel("Predicted")
plt.ylabel("True")
plt.title(f"Confusion Matrix (accuracy={acc:.3f})")
plt.tight_layout()
plt.show()

# ========== 8. Feature importances ==========
feature_names = X.columns.tolist()
importances = clf.feature_importances_
feat_imp = pd.Series(importances, index=feature_names).sort_values(ascending=False)
print("\nFeature importances:")
print(feat_imp)

# Plot feature importances
plt.figure(figsize=(6,3))
feat_imp.plot(kind="bar")
plt.title("Feature importances (Random Forest)")
plt.tight_layout()
plt.show()

# ========== 9. Save scaler & model ==========
joblib.dump({"model": clf, "scaler": scaler, "label_encoder": le}, MODEL_OUT)
print(f"\nSaved model + scaler + label encoder to {MODEL_OUT}")

# ========== 10. Quick inference example ==========
# Example: take the first test sample and predict
example = X_test_scaled[0].reshape(1, -1)
pred = clf.predict(example)[0]
print("\nExample true label:", le.inverse_transform([y_test[0]])[0])
print("Example predicted:", le.inverse_transform([pred])[0])
