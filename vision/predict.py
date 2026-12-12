"""
vision/predict.py
Real-time webcam gesture recognition with smoothing and offline speech.
Run:  python -m vision.predict
"""
import cv2
import joblib
import numpy as np
from pathlib import Path

from vision.hand_tracking import HandTracker
from vision.features import landmarks_to_features
from speech.speaker import Speaker


ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "ml" / "models" / "signspeak_model.joblib"

CONFIDENCE_THRESHOLD = 0.65
SMOOTHING_FRAMES = 7


def main():
    print("Loading SignSpeak model...")

    model = joblib.load(MODEL_PATH)
    tracker = HandTracker()
    speaker = Speaker()

    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        print("ERROR: Could not open webcam.")
        tracker.close()
        return

    predictions = []
    current_label = "NO HAND"
    current_confidence = 0.0

    print("SignSpeak Recognition + Speech started.")
    print("Press Q to quit.")

    try:
        while True:
            success, frame = camera.read()

            if not success:
                print("ERROR: Could not read webcam frame.")
                break

            frame = cv2.flip(frame, 1)
            hands = tracker.process(frame)

            if hands:
                landmarks = hands[0]["landmarks"]
                features = landmarks_to_features(landmarks)
                features = np.asarray(features, dtype=np.float32).reshape(1, -1)

                probabilities = model.predict_proba(features)[0]
                best_index = int(np.argmax(probabilities))

                confidence = float(probabilities[best_index])
                label = str(model.classes_[best_index])

                if confidence >= CONFIDENCE_THRESHOLD:
                    predictions.append(label)
                else:
                    predictions.append("UNCERTAIN")

                if len(predictions) > SMOOTHING_FRAMES:
                    predictions.pop(0)

                stable_label = max(set(predictions), key=predictions.count)

                current_label = stable_label
                current_confidence = confidence

                if stable_label == "NEUTRAL":
                    speaker.reset()          # allow repeating the next gesture
                elif stable_label != "UNCERTAIN":
                    speaker.speak(stable_label)

            else:
                predictions.clear()
                current_label = "NO HAND"
                current_confidence = 0.0
                speaker.reset()

            cv2.putText(frame, f"Gesture: {current_label}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            cv2.putText(frame, f"Confidence: {current_confidence * 100:.1f}%",
                        (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                        (255, 255, 255), 2)

            cv2.imshow("SignSpeak - Recognition + Speech", frame)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        camera.release()
        tracker.close()
        speaker.close()
        cv2.destroyAllWindows()
        print("SignSpeak stopped.")


if __name__ == "__main__":
    main()