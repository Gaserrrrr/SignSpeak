"""
vision/hand_tracking.py
Wraps MediaPipe Hand Landmarker (Tasks API) and exposes 21 landmarks per hand.
Run this file directly for a live webcam demo:  python vision\\hand_tracking.py
"""
import time
from pathlib import Path

import cv2
import mediapipe as mp

MODEL_PATH = Path(__file__).parent / "models" / "hand_landmarker.task"

# Pairs of landmark indices that form the hand skeleton
HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # pinky
    (0, 17),                                 # palm edge
]


class HandTracker:
    """Returns, for each detected hand:
    {"landmarks": [(x, y, z) * 21], "label": "Left"/"Right", "score": float}
    x, y are normalized 0..1 relative to the image; z is relative depth."""

    def __init__(self, max_hands=1, detection_conf=0.5,
                 presence_conf=0.5, tracking_conf=0.5):
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

        BaseOptions = mp.tasks.BaseOptions
        HandLandmarker = mp.tasks.vision.HandLandmarker
        HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
        RunningMode = mp.tasks.vision.RunningMode

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
            running_mode=RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=detection_conf,
            min_hand_presence_confidence=presence_conf,
            min_tracking_confidence=tracking_conf,
        )
        self._landmarker = HandLandmarker.create_from_options(options)
        self._t0 = time.monotonic()
        self._last_ts = -1

    def process(self, frame_bgr):
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        # VIDEO mode needs strictly increasing timestamps (milliseconds)
        ts = int((time.monotonic() - self._t0) * 1000)
        if ts <= self._last_ts:
            ts = self._last_ts + 1
        self._last_ts = ts

        result = self._landmarker.detect_for_video(mp_image, ts)

        hands = []
        for i, lms in enumerate(result.hand_landmarks):
            side = result.handedness[i][0]
            hands.append({
                "landmarks": [(lm.x, lm.y, lm.z) for lm in lms],
                "label": side.category_name,
                "score": side.score,
            })
        return hands

    def close(self):
        self._landmarker.close()


def draw_hands(frame, hands):
    h, w = frame.shape[:2]
    for hand in hands:
        pts = [(int(x * w), int(y * h)) for x, y, _ in hand["landmarks"]]
        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], (255, 200, 0), 2)
        for p in pts:
            cv2.circle(frame, p, 4, (0, 255, 120), -1)
        cv2.putText(frame, f'{hand["label"]} {hand["score"]:.2f}',
                    (pts[0][0] - 20, pts[0][1] + 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Cannot open webcam")
        return

    tracker = HandTracker(max_hands=1)
    prev = time.monotonic()
    print("Running. Press 'q' in the video window to quit.")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Failed to read frame")
                break

            frame = cv2.flip(frame, 1)  # mirror view
            hands = tracker.process(frame)
            draw_hands(frame, hands)

            now = time.monotonic()
            fps = 1.0 / max(now - prev, 1e-6)
            prev = now
            cv2.putText(frame, f"FPS: {fps:.0f}  Hands: {len(hands)}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)

            cv2.imshow("SignSpeak - Hand Tracking", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        tracker.close()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()