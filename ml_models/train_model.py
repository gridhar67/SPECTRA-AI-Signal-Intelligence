import pandas as pd
import numpy as np
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# SPECTRA - IMPROVED AI MODEL TRAINING
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "results" / "spectra_dataset.csv"
MODEL_PATH = BASE_DIR / "ml_models" / "spectra_model.pkl"

print("\n================================")
print(" SPECTRA IMPROVED AI TRAINING")
print("================================\n")

# 1. Load dataset
df = pd.read_csv(DATASET_PATH)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)

# 2. Separate target
target_column = "Modulation"

if target_column not in df.columns:
    raise ValueError(f"Target column '{target_column}' not found.")

y = df[target_column]

# 3. Remove SNR_D​B to test blind classification
X = df.drop(columns=[target_column, "SNR_dB"], errors="ignore")

# Keep numerical features only
X = X.select_dtypes(include=[np.number])

# Handle invalid values
X = X.replace([np.inf, -np.inf], np.nan)
X = X.fillna(X.median())

print("\nInput features:", list(X.columns))
print("Total features:", X.shape[1])
print("Classes:", sorted(y.unique()))

# 4. Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# 5. Create Random Forest
model = RandomForestClassifier(
    n_estimators=250,
    max_depth=18,
    min_samples_split=4,
    min_samples_leaf=2,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1
)

# 6. Train model
print("\nTraining improved AI model...")
model.fit(X_train, y_train)

# 7. Evaluate
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\n================================")
print(" IMPROVED MODEL PERFORMANCE")
print("================================")

print(f"\nAccuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# 8. Feature importance
importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
}).sort_values(by="Importance", ascending=False)

print("\nTop 10 Important Features:")
print(importance.head(10).to_string(index=False))

# 9. Save model
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

joblib.dump(
    {
        "model": model,
        "features": list(X.columns),
        "classes": list(model.classes_),
        "target": target_column,
        "snr_used_as_input": False
    },
    MODEL_PATH
)

print("\n================================")
print(" IMPROVED TRAINING COMPLETED")
print("================================")

print("Model saved at:", MODEL_PATH)