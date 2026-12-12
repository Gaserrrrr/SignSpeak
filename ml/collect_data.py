
"""
SignSpeak - Dataset Collection Tool

Controls:
1-9 : Select gestures
0   : Select WAIT
N   : Select NEUTRAL
C   : Start / Stop automatic collection
Q   : Quit

Each CSV row:
60 features + label + timestamp
"""

import cv2
import csv
import time

from pathlib import Path
from datetime import datetime

from core.gestures import ALL_LABELS
from vision.hand_tracking import HandTracker, draw_hands
from vision.features import landmarks_to_features, FEATURE_SIZE


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATASET_DIR = PROJECT_ROOT / "dataset"
CSV_PATH = DATASET_DIR / "signspeak_dataset.csv"

DATASET_DIR.mkdir(parents=True, exist_ok=True)


# Keyboard mapping
KEY_MAP = {
    ord("1"): "HELLO",
    ord("2"): "YES",
    ord("3"): "NO",
    ord("4"): "STOP",
    ord("5"): "PLEASE",
    ord("6"): "HELP",
    ord("7"): "LOVE",
    ord("8"): "OK",
    ord("9"): "CALL",
    ord("0"): "WAIT",
    ord("n"): "NEUTRAL",
    ord("N"): "NEUTRAL",
}

COLLECTION_INTERVAL = 0.15


def get_sample_counts():
    """Read current number of samples for each class."""

    counts = {label: 0 for label in ALL_LABELS}

    if not CSV_PATH.exists():
        return counts

    with open(CSV_PATH, "r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            label = row.get("label")

            if label in counts:
                counts[label] += 1

    return counts


def save_sample(features, label, writer, file):
    """Save one feature vector and its label."""

    if len(features) != FEATURE_SIZE:
        raise ValueError(
            f"Expected {FEATURE_SIZE} features, got {len(features)}"
        )

    timestamp = datetime.now().isoformat(timespec="milliseconds")

    row = list(features) + [label, timestamp]

    writer.writerow(row)
    file.flush()


def draw_interface(frame, selected_label, collecting,
                   counts, total_saved, hand_detected):

    color = (0, 255, 0) if collecting else (0, 200, 255)

    status = "COLLECTING" if collecting else "PAUSED"

    cv2.putText(
        frame,
        f"Selected: {selected_label or 'NONE'}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Status: {status}",
        (10, 65),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        color,
        2
    )

    cv2.putText(
        frame,
        f"Hand detected: {'YES' if hand_detected else 'NO'}",
        (10, 100),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Saved this session: {total_saved}",
        (10, 135),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    # Display class counts
    y = 175

    for label, count in counts.items():

        text = f"{label}: {count}"

        cv2.putText(
            frame,
            text,
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.48,
            (255, 255, 255),
            1
        )

        y += 23

    cv2.putText(
        frame,
        "1-9: Select | 0: WAIT | N: NEUTRAL",
        (10, frame.shape[0] - 55),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1
    )

    cv2.putText(
        frame,
        "C: Start/Stop | Q: Quit",
        (10, frame.shape[0] - 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.48,
        (255, 255, 255),
        1
    )


def main():

    print("=" * 45)
    print("       SignSpeak Dataset Collector")
    print("=" * 45)

    print(f"Dataset file: {CSV_PATH}")

    counts = get_sample_counts()

    print("\nExisting samples:")

    for label, count in counts.items():
        print(f"{label}: {count}")

    # Open CSV
    file_exists = CSV_PATH.exists() and CSV_PATH.stat().st_size > 0

    file = open(
        CSV_PATH,
        "a",
        newline="",
        encoding="utf-8"
    )

    writer = csv.writer(file)

    if not file_exists:

        header = (
            [f"f{i:02d}" for i in range(FEATURE_SIZE)]
            + ["label", "timestamp"]
        )

        writer.writerow(header)
        file.flush()

    # Open webcam
    cap = cv2.VideoCapture(0)

    if not cap.isOpened():
        print("ERROR: Cannot open webcam.")
        file.close()
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    tracker = HandTracker(max_hands=1)

    selected_label = None
    collecting = False

    total_saved = 0
    last_save_time = 0

    print("\nWebcam started successfully.")
    print("Select a gesture using its keyboard key.")

    try:

        while True:

            success, frame = cap.read()

            if not success:
                print("ERROR: Failed to read webcam frame.")
                break

            # Mirror camera
            frame = cv2.flip(frame, 1)

            # Detect hand
            hands = tracker.process(frame)

            hand_detected = len(hands) > 0

            if hand_detected:
                draw_hands(frame, hands)

            # Automatic collection
            now = time.monotonic()

            if (
                collecting
                and selected_label is not None
                and hand_detected
                and now - last_save_time >= COLLECTION_INTERVAL
            ):

                features = landmarks_to_features(
                    hands[0]["landmarks"]
                )

                save_sample(
                    features,
                    selected_label,
                    writer,
                    file
                )

                counts[selected_label] += 1
                total_saved += 1

                last_save_time = now

            # Draw interface
            draw_interface(
                frame,
                selected_label,
                collecting,
                counts,
                total_saved,
                hand_detected
            )

            cv2.imshow("SignSpeak - Dataset Collector", frame)

            key = cv2.waitKey(1) & 0xFF

            # Quit
            if key == ord("q") or key == ord("Q"):
                break

            # Select gesture
            if key in KEY_MAP:

                selected_label = KEY_MAP[key]

                # Pause when changing class
                collecting = False

                print(f"\nSelected gesture: {selected_label}")

            # Start / Stop collection
            elif key == ord("c") or key == ord("C"):

                if selected_label is None:

                    print("Select a gesture first.")

                else:

                    collecting = not collecting
                    last_save_time = 0

                    print(
                        "Collection started."
                        if collecting
                        else "Collection paused."
                    )

    except KeyboardInterrupt:

        print("\nCollection interrupted.")

    finally:

        tracker.close()
        cap.release()
        cv2.destroyAllWindows()
        file.close()

        print("\n" + "=" * 45)
        print("Dataset collection finished.")
        print(f"Total samples saved: {total_saved}")
        print(f"Dataset location: {CSV_PATH}")
        print("=" * 45)


if __name__ == "__main__":
    main()
