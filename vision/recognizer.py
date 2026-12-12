"""
vision/recognizer.py
CameraRecognizer: webcam frame -> hand landmarks -> features -> model -> Prediction,
with majority-vote smoothing.
Run this file for a live demo:  python -m vision.recognizer
"""
from collections import Counter, deque
from pathlib import Path

import cv2
import joblib
import numpy as np

from core.prediction import NO_HAND, UNCERTAIN, Prediction
from core.sentence import SentenceBuilder, WordStabilizer
from speech.speaker import Speaker
from vision.features import landmarks_to_features
from vision.hand_tracking import HandTracker, draw_hands

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = ROOT / "ml" / "models" / "signspeak_model.joblib"


class CameraRecognizer:
    source = "camera"

    def __init__(self, model_path=DEFAULT_MODEL, threshold=0.65, smoothing=7):
        self.model = joblib.load(model_path)
        self.tracker = HandTracker(max_hands=1)
        self.threshold = threshold
        self._window = deque(maxlen=smoothing)

    def process(self, frame_bgr):
        """Returns (Prediction, hands). hands is used for drawing landmarks."""
        hands = self.tracker.process(frame_bgr)
        if not hands:
            self._window.clear()
            return Prediction(NO_HAND, 0.0, source=self.source), hands

        feats = np.asarray(
            landmarks_to_features(hands[0]["landmarks"]), dtype=np.float32
        ).reshape(1, -1)
        probs = self.model.predict_proba(feats)[0]
        i = int(np.argmax(probs))
        conf = float(probs[i])
        label = str(self.model.classes_[i])
        if conf < self.threshold:
            label = UNCERTAIN

        self._window.append((label, conf))
        stable = Counter(l for l, _ in self._window).most_common(1)[0][0]
        mean_conf = float(np.mean([c for l, c in self._window if l == stable]))
        return Prediction(stable, mean_conf, source=self.source), hands

    def close(self):
        self.tracker.close()


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: could not open webcam.")
        return

    recognizer = CameraRecognizer()
    stabilizer = WordStabilizer(hold_seconds=0.8)
    sentence = SentenceBuilder()
    speaker = Speaker()

    print("Wait ~3 seconds for the speech engine to start, then try gestures.")
    print("Keys: C = clear sentence, U = undo last word, Q = quit")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("ERROR: could not read frame.")
                break
            frame = cv2.flip(frame, 1)

            prediction, hands = recognizer.process(frame)
            draw_hands(frame, hands)

            word = stabilizer.update(prediction)
            if word:
                sentence.add(word)
                speaker.reset()          # allow speaking the same word again
                speaker.speak(word)

            cv2.putText(frame, f"{prediction.label}  {prediction.confidence * 100:.0f}%",
                        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            bar = int(stabilizer.progress() * 200)
            cv2.rectangle(frame, (20, 55), (220, 65), (80, 80, 80), 1)
            cv2.rectangle(frame, (20, 55), (20 + bar, 65), (0, 255, 255), -1)
            cv2.putText(frame, sentence.text, (20, frame.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

            cv2.imshow("SignSpeak - Sentence Demo", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("c"):
                sentence.clear()
            if key == ord("u"):
                sentence.undo()
    finally:
        cap.release()
        recognizer.close()
        speaker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()