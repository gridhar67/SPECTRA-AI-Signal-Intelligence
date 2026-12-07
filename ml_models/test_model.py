import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# ==========================================
# SPECTRA - FINAL MODEL EVALUATION
# ==========================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "ml_models" / "spectra_model.pkl"
DATASET_PATH = BASE_DIR / "results" / "spectra_dataset.csv"

print("\n================================")
print(" SPECTRA AI MODEL EVALUATION")
print("================================\n")

# Load saved model
saved_data = joblib.load(MODEL_PATH)

model = saved_data["model"]
features = saved_data["features"]

print("Model loaded successfully!")
print("Input features:", len(features))

# Load dataset
df = pd.read_csv(DATASET_PATH)

X = df[features]
y = df["Modulation"]

# Recreate the original held-out test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Predict
y_pred = model.predict(X_test)

# Evaluate
accuracy = accuracy_score(y_test, y_pred)

print("\n================================")
print(" FINAL MODEL PERFORMANCE")
print("================================")

print(f"\nTest Accuracy: {accuracy * 100:.2f}%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# Show 10 test predictions
print("\n================================")
print(" SAMPLE PREDICTIONS")
print("================================\n")

for i in range(10):
    actual = y_test.iloc[i]
    predicted = y_pred[i]

    print(f"Sample {i + 1}")
    print("Actual:", actual)
    print("Predicted:", predicted)
    print("Result:", "CORRECT" if actual == predicted else "INCORRECT")
    print("--------------------------------")

print("\nSPECTRA MODEL EVALUATION COMPLETED!")