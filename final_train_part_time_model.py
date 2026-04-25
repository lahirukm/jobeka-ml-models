
# Part-Time Job Matching Model Training
# This notebook includes:
# 1. Dataset loading
# 2. Data cleaning
# 3. Exploratory data analysis with graphs
# 4. Model comparison
# 5. Random Forest final model
# 6. Confusion matrix, classification report, feature importance
# 7. Final model saving

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

DATASET_PATH = "part_time_model_training_dataset_4364.csv"

if not os.path.exists(DATASET_PATH):
    # fallback path for direct running from downloaded notebook folder
    DATASET_PATH = r"/mnt/data/part_time_dataset_extracted/part_time_model_training_dataset_4364.csv"

df = pd.read_csv(DATASET_PATH)

print("Dataset loaded successfully")
print("Shape:", df.shape)
print("Columns:")
print(list(df.columns))





# Data Cleaning

required_columns = [
    "distance_km",
    "availability_match",
    "skill_match_ratio",
    "trust_score",
    "reliability_score",
    "match_label"
]

missing_columns = [col for col in required_columns if col not in df.columns]
if missing_columns:
    raise ValueError(f"Missing required columns: {missing_columns}")

clean_df = df.copy()
clean_df = clean_df.drop_duplicates()

# Select only model features + target
clean_df = clean_df[required_columns]

# Convert to numeric
for col in required_columns:
    clean_df[col] = pd.to_numeric(clean_df[col], errors="coerce")

# Remove invalid rows
clean_df = clean_df.dropna()

# Clip values to valid ranges
clean_df["distance_km"] = clean_df["distance_km"].clip(0, 50)
clean_df["availability_match"] = clean_df["availability_match"].clip(0, 1)
clean_df["skill_match_ratio"] = clean_df["skill_match_ratio"].clip(0, 1)
clean_df["trust_score"] = clean_df["trust_score"].clip(0, 100)
clean_df["reliability_score"] = clean_df["reliability_score"].clip(0, 100)

# Valid target labels only
clean_df = clean_df[clean_df["match_label"].isin([0, 1, 2])]

clean_df.to_csv("clean_part_time_dataset.csv", index=False)

print("Cleaned dataset shape:", clean_df.shape)
print("\nMissing values after cleaning:")
print(clean_df.isnull().sum())

print("\nLabel distribution:")
print(clean_df["match_label"].value_counts().sort_index())





# Feature Selection and Train/Test Split

feature_cols = [
    "distance_km",
    "availability_match",
    "skill_match_ratio",
    "trust_score",
    "reliability_score"
]

X = clean_df[feature_cols]
y = clean_df["match_label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training rows:", X_train.shape[0])
print("Testing rows:", X_test.shape[0])



# Model Comparison
# We compare multiple ML algorithms and choose the best model.

models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42))
    ]),
    "Decision Tree": DecisionTreeClassifier(max_depth=10, class_weight="balanced", random_state=42),
    "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=10, class_weight="balanced", random_state=42),
    "KNN": Pipeline([
        ("scaler", StandardScaler()),
        ("model", KNeighborsClassifier(n_neighbors=7))
    ]),
    "SVM/RBF": Pipeline([
        ("scaler", StandardScaler()),
        ("model", SVC(kernel="rbf", class_weight="balanced", probability=True, random_state=42))
    ])
}

results = []

for name, model in models.items():
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    acc = accuracy_score(y_test, preds)
    results.append({"model": name, "accuracy": acc})
    print(f"{name} Accuracy: {acc:.4f}")

results_df = pd.DataFrame(results).sort_values("accuracy", ascending=False)
print(results_df)

plt.figure(figsize=(9, 5))
plt.bar(results_df["model"], results_df["accuracy"])
plt.title("Model Accuracy Comparison")
plt.xlabel("Model")
plt.ylabel("Accuracy")
plt.xticks(rotation=25, ha="right")
plt.ylim(0, 1)
plt.show()



# Hyperparameter Tuning for Random Forest

param_grid = {
    "n_estimators": [100, 150, 200],
    "max_depth": [8, 10, 12, None],
    "min_samples_split": [2, 5],
    "min_samples_leaf": [1, 2],
}

rf = RandomForestClassifier(class_weight="balanced", random_state=42)

grid = GridSearchCV(
    estimator=rf,
    param_grid=param_grid,
    cv=3,
    scoring="accuracy",
    n_jobs=-1,
    verbose=1
)

grid.fit(X_train, y_train)

best_rf = grid.best_estimator_

print("Best parameters:", grid.best_params_)
print("Best CV accuracy:", grid.best_score_)



# Final Random Forest Evaluation

y_pred = best_rf.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print("Final Random Forest Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=["Poor Match", "Medium Match", "Strong Match"]))

cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["Poor", "Medium", "Strong"])
print("Confusion Matrix:\n", cm)



# Feature Importance

importances = pd.DataFrame({
    "feature": feature_cols,
    "importance": best_rf.feature_importances_
}).sort_values("importance", ascending=True)

print(importances.sort_values("importance", ascending=False))





# Save Final Model and Metadata

joblib.dump(best_rf, "FINAL_part_time_random_forest_model.pkl")

model_metadata = {
    "features": feature_cols,
    "labels": {
        "0": "Poor Match",
        "1": "Medium Match",
        "2": "Strong Match"
    },
    "accuracy": float(accuracy),
    "model": "RandomForestClassifier",
    "best_params": grid.best_params_
}

import json
with open("part_time_model_metadata.json", "w") as f:
    json.dump(model_metadata, f, indent=4)

print("Saved:")
print("- FINAL_part_time_random_forest_model.pkl")
print("- part_time_model_metadata.json")
print("- clean_part_time_dataset.csv")



# Prediction Test

sample = pd.DataFrame([
    {
        "distance_km": 2.0,
        "availability_match": 1,
        "skill_match_ratio": 0.75,
        "trust_score": 80,
        "reliability_score": 88
    },
    {
        "distance_km": 25.0,
        "availability_match": 0,
        "skill_match_ratio": 0.20,
        "trust_score": 45,
        "reliability_score": 40
    }
])

predictions = best_rf.predict(sample)
probabilities = best_rf.predict_proba(sample)

for i, pred in enumerate(predictions):
    label = {0: "Poor Match", 1: "Medium Match", 2: "Strong Match"}[pred]
    confidence = probabilities[i].max()
    print(f"Sample {i+1}: {label} | Confidence: {confidence:.2f}")
