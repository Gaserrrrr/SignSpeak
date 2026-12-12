
from pathlib import Path

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay
)


# Project paths
ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = ROOT / "dataset" / "signspeak_dataset.csv"
MODEL_DIR = ROOT / "ml" / "models"

MODEL_PATH = MODEL_DIR / "signspeak_model.joblib"
MATRIX_PATH = MODEL_DIR / "confusion_matrix.png"


def main():
    print("Loading dataset...")

    data = pd.read_csv(DATASET_PATH)

    feature_columns = sorted(
        [column for column in data.columns if column.startswith("f")]
    )

    if len(feature_columns) != 60:
        raise ValueError(
            f"Expected 60 features, found {len(feature_columns)}"
        )

    X = data[feature_columns]
    y = data["label"]

    if X.isna().any().any() or y.isna().any():
        raise ValueError("Dataset contains missing values.")

    print(f"Total samples: {len(data)}")
    print(f"Number of features: {len(feature_columns)}")
    print(f"Number of classes: {y.nunique()}")

    # Split dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    print(f"\nTraining samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")

    # Create model
    print("\nTraining Random Forest...")

    model = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        class_weight="balanced",
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    # Evaluate
    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    print("\n========== RESULTS ==========")
    print(f"Test Accuracy: {accuracy * 100:.2f}%")

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    # Save model
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, MODEL_PATH)

    print(f"\nModel saved to: {MODEL_PATH}")

    # Save confusion matrix
    display = ConfusionMatrixDisplay.from_predictions(
        y_test,
        predictions,
        labels=model.classes_,
        xticks_rotation=45,
        cmap="Blues"
    )

    display.ax_.set_title("SignSpeak Confusion Matrix")
    display.figure_.tight_layout()
    display.figure_.savefig(MATRIX_PATH, dpi=150)
    plt.close(display.figure_)

    print(f"Confusion matrix saved to: {MATRIX_PATH}")

    print("\nTraining completed successfully.")


if __name__ == "__main__":
    main()
