"""
ml/train_v2.py
Retrains the Random Forest with:
  - class balancing,
  - contiguous-block cross-validation (more honest than a random split),
  - numpy inputs (no sklearn feature-name warnings).
Backs up the current model as signspeak_model_v1.joblib before replacing it.
Run:  python -m ml.train_v2
"""
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "dataset" / "signspeak_dataset.csv"
MODEL_PATH = ROOT / "ml" / "models" / "signspeak_model.joblib"
BACKUP_PATH = ROOT / "ml" / "models" / "signspeak_model_v1.joblib"

FEATURES = [f"f{i:02d}" for i in range(60)]
N_BLOCKS = 5


def make_model():
    return RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )


def main():
    df = pd.read_csv(CSV_PATH)
    X = df[FEATURES].to_numpy(dtype=np.float32)
    y = df["label"].to_numpy()

    print("Rows per label:")
    print(df["label"].value_counts().sort_index().to_string(), "\n")

    # Each class is cut into N_BLOCKS contiguous chunks (recording order).
    groups = np.zeros(len(y), dtype=int)
    for label in np.unique(y):
        idx = np.where(y == label)[0]
        for b, part in enumerate(np.array_split(idx, N_BLOCKS)):
            groups[part] = b

    y_pred = np.empty(len(y), dtype=object)
    fold_acc = []
    for fold, (tr, te) in enumerate(GroupKFold(n_splits=N_BLOCKS).split(X, y, groups), 1):
        model = make_model()
        model.fit(X[tr], y[tr])
        y_pred[te] = model.predict(X[te])
        acc = float(np.mean(y_pred[te] == y[te]))
        fold_acc.append(acc)
        print(f"Fold {fold}: accuracy {acc * 100:.1f}%")

    print(f"\nMean block-CV accuracy: {np.mean(fold_acc) * 100:.1f}%\n")

    labels = sorted(np.unique(y))
    print(classification_report(y, y_pred.astype(str), labels=labels, zero_division=0))

    cm = confusion_matrix(y, y_pred.astype(str), labels=labels)
    pairs = [(int(cm[i, j]), a, b)
             for i, a in enumerate(labels)
             for j, b in enumerate(labels)
             if i != j and cm[i, j] > 0]
    pairs.sort(reverse=True)
    print("Most confused (true -> predicted):")
    if pairs:
        for n, a, b in pairs[:8]:
            print(f"  {a} -> {b}: {n}")
    else:
        print("  none")

    # Final model on all data
    final = make_model()
    final.fit(X, y)

    if MODEL_PATH.exists() and not BACKUP_PATH.exists():
        shutil.copy2(MODEL_PATH, BACKUP_PATH)
        print(f"\nOld model backed up to: {BACKUP_PATH.name}")
    joblib.dump(final, MODEL_PATH)
    print(f"New model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    main()