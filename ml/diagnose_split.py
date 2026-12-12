"""
ml/diagnose_split.py
Honest dataset check. For every gesture, the first 70% of its rows (in recording
order) are used for training and the last 30% for testing, so near-identical
consecutive frames cannot leak between train and test.
Does NOT modify the dataset or the saved model.
Run:  python -m ml.diagnose_split
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / "dataset" / "signspeak_dataset.csv"
FEATURES = [f"f{i:02d}" for i in range(60)]


def main():
    df = pd.read_csv(CSV_PATH)
    print("Rows per label:")
    print(df["label"].value_counts().sort_index().to_string(), "\n")

    train_parts, test_parts = [], []
    for _, g in df.groupby("label", sort=True):   # keeps original row order
        cut = int(len(g) * 0.7)
        train_parts.append(g.iloc[:cut])
        test_parts.append(g.iloc[cut:])
    train = pd.concat(train_parts)
    test = pd.concat(test_parts)

    X_train, y_train = train[FEATURES].to_numpy(), train["label"].to_numpy()
    X_test, y_test = test[FEATURES].to_numpy(), test["label"].to_numpy()

    model = RandomForestClassifier(n_estimators=200, random_state=42)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)

    acc = float(np.mean(pred == y_test))
    print(f"Time-ordered split accuracy: {acc * 100:.1f}%  "
          f"(train {len(train)}, test {len(test)})\n")

    labels = sorted(df["label"].unique())
    print(classification_report(y_test, pred, labels=labels, zero_division=0))

    cm = confusion_matrix(y_test, pred, labels=labels)
    pairs = [(int(cm[i, j]), a, b)
             for i, a in enumerate(labels)
             for j, b in enumerate(labels)
             if i != j and cm[i, j] > 0]
    pairs.sort(reverse=True)
    print("Most confused (true -> predicted):")
    for n, a, b in (pairs[:8] if pairs else []):
        print(f"  {a} -> {b}: {n}")
    if not pairs:
        print("  none")

    # How far apart are the average hands of the three problem classes?
    means = {l: train[train["label"] == l][FEATURES].to_numpy().mean(axis=0)
             for l in ["HELLO", "OK", "PLEASE"]}
    print("\nDistance between class averages (bigger = more different):")
    for a, b in [("HELLO", "OK"), ("HELLO", "PLEASE"), ("OK", "PLEASE")]:
        print(f"  {a} vs {b}: {np.linalg.norm(means[a] - means[b]):.2f}")


if __name__ == "__main__":
    main()