"""
ml/evaluate_live.py
Independent live test of the trained model.
For each gesture it asks you to perform it, records raw per-frame predictions
(no smoothing, no confidence threshold) and reports real accuracy.
Run:  python -m ml.evaluate_live
"""
import time
from pathlib import Path

import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (ConfusionMatrixDisplay, classification_report,
                             confusion_matrix)

from core.gestures import ALL_LABELS, GESTURES
from vision.features import landmarks_to_features
from vision.hand_tracking import HandTracker

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "ml" / "models" / "signspeak_model.joblib"
OUT_PATH = ROOT / "ml" / "models" / "live_test_confusion_matrix.png"

PREPARE_SECONDS = 4
RECORD_SECONDS = 6


def put(frame, text, y, color=(255, 255, 255), scale=0.8):
    cv2.putText(frame, text, (20, y), cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, 2)


def main():
    model = joblib.load(MODEL_PATH)
    class_names = [str(c) for c in model.classes_]
    tracker = HandTracker()
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: could not open webcam.")
        tracker.close()
        return

    y_true, y_pred, confs = [], [], []
    no_hand = {}
    aborted = False

    print("Live test started. Press Q in the window to abort.")
    try:
        for label in ALL_LABELS:
            hint = GESTURES.get(label, "Relaxed hand / moving, no gesture.")
            start = time.monotonic()
            no_hand[label] = 0

            while True:
                ok, frame = cap.read()
                if not ok:
                    aborted = True
                    break
                frame = cv2.flip(frame, 1)
                hands = tracker.process(frame)
                elapsed = time.monotonic() - start

                if elapsed < PREPARE_SECONDS:
                    put(frame, f"GET READY: {label}", 40, (0, 255, 255), 1.0)
                    put(frame, f"{PREPARE_SECONDS - elapsed:.0f}s", 80)
                    put(frame, hint[:60], 120, (200, 200, 200), 0.55)
                elif elapsed < PREPARE_SECONDS + RECORD_SECONDS:
                    left = PREPARE_SECONDS + RECORD_SECONDS - elapsed
                    put(frame, f"RECORDING: {label}  ({left:.0f}s)", 40,
                        (0, 255, 0), 1.0)
                    put(frame, "Vary distance/angle slightly", 80,
                        (200, 200, 200), 0.6)
                    if hands:
                        f = np.asarray(landmarks_to_features(
                            hands[0]["landmarks"]),
                            dtype=np.float32).reshape(1, -1)
                        probs = model.predict_proba(f)[0]
                        idx = int(np.argmax(probs))
                        y_true.append(label)
                        y_pred.append(class_names[idx])
                        confs.append(float(probs[idx]))
                    else:
                        no_hand[label] += 1
                else:
                    break

                cv2.imshow("SignSpeak - Live Evaluation", frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    aborted = True
                    break

            if aborted:
                break
    finally:
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()

    if not y_true:
        print("No samples recorded.")
        return

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    acc = float(np.mean(y_true == y_pred))

    print("\n" + "=" * 50)
    print(f"Frames evaluated : {len(y_true)}")
    print(f"Overall accuracy : {acc * 100:.1f}%")
    print(f"Mean confidence  : {np.mean(confs) * 100:.1f}%")
    print("=" * 50)
    print(classification_report(y_true, y_pred, labels=class_names,
                                zero_division=0))

    print("Frames with no hand detected, per gesture:")
    for k, v in no_hand.items():
        print(f"  {k:8s} {v}")

    cm = confusion_matrix(y_true, y_pred, labels=class_names)
    pairs = []
    for i, a in enumerate(class_names):
        for j, b in enumerate(class_names):
            if i != j and cm[i, j] > 0:
                pairs.append((int(cm[i, j]), a, b))
    pairs.sort(reverse=True)
    print("\nMost confused (true -> predicted):")
    if pairs:
        for n, a, b in pairs[:8]:
            print(f"  {a} -> {b}: {n} frames")
    else:
        print("  none")

    fig, ax = plt.subplots(figsize=(9, 8))
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(
        ax=ax, cmap="Blues", xticks_rotation=45)
    ax.set_title("SignSpeak - Live Test Confusion Matrix")
    plt.tight_layout()
    plt.savefig(OUT_PATH, dpi=120)
    print(f"\nSaved: {OUT_PATH}")


if __name__ == "__main__":
    main()