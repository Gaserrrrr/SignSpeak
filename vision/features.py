"""
vision/features.py
Turns 21 MediaPipe hand landmarks into a normalized feature vector.

Steps:
  1. Move the origin to the wrist, so hand position in the frame doesn't matter.
  2. Divide by hand size (wrist -> middle finger base), so distance from the camera doesn't matter.
  3. Drop the wrist (always 0,0,0) and flatten the other 20 points -> 60 numbers.

Run for a quick test:  python -m vision.features
"""
import numpy as np

WRIST = 0
MIDDLE_MCP = 9
FEATURE_SIZE = 60


def landmarks_to_features(landmarks):
    """landmarks: list of 21 (x, y, z) tuples -> numpy array of 60 floats."""
    pts = np.array(landmarks, dtype=np.float32)      # (21, 3)
    pts = pts - pts[WRIST]
    scale = float(np.linalg.norm(pts[MIDDLE_MCP][:2]))
    if scale < 1e-6:
        scale = 1.0
    pts = pts / scale
    return pts[1:].flatten()                          # (60,)


def main():
    import cv2
    from vision.hand_tracking import HandTracker

    cap = cv2.VideoCapture(0)
    tracker = HandTracker(max_hands=1)
    print("Show your hand to the camera...")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Failed to read frame")
                return
            hands = tracker.process(cv2.flip(frame, 1))
            if hands:
                f = landmarks_to_features(hands[0]["landmarks"])
                print("Feature vector length:", len(f), "(expected", FEATURE_SIZE, ")")
                print("First 6 values:", np.round(f[:6], 3))
                return
    finally:
        tracker.close()
        cap.release()


if __name__ == "__main__":
    main()