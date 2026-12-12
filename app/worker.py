"""
app/worker.py
Background thread: webcam -> CameraRecognizer -> WordStabilizer.
Keeps the GUI responsive. The GUI only receives signals.
"""
import cv2
from PySide6.QtCore import QThread, Signal
from PySide6.QtGui import QImage

from core.sentence import WordStabilizer
from vision.hand_tracking import draw_hands
from vision.recognizer import CameraRecognizer


class CameraWorker(QThread):
    frame_ready = Signal(QImage)
    prediction_ready = Signal(str, float)   # label, confidence 0..1
    hold_progress = Signal(float)           # 0..1
    word_accepted = Signal(str, float)      # word, confidence 0..1
    status_changed = Signal(str)            # starting / running / stopped / error
    error_message = Signal(str)

    def __init__(self, camera_index=0, hold_seconds=0.8, parent=None):
        super().__init__(parent)
        self.camera_index = camera_index
        self.hold_seconds = hold_seconds
        self._running = False

    def stop(self):
        self._running = False

    def run(self):
        self._running = True
        had_error = False
        cap = None
        recognizer = None
        try:
            self.status_changed.emit("starting")
            cap = cv2.VideoCapture(self.camera_index)
            if not cap.isOpened():
                raise RuntimeError("Could not open the webcam.")

            recognizer = CameraRecognizer()
            stabilizer = WordStabilizer(hold_seconds=self.hold_seconds)
            self.status_changed.emit("running")

            while self._running:
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError("Could not read a frame from the webcam.")
                frame = cv2.flip(frame, 1)

                prediction, hands = recognizer.process(frame)
                draw_hands(frame, hands)

                word = stabilizer.update(prediction)
                self.prediction_ready.emit(prediction.label, prediction.confidence)
                self.hold_progress.emit(stabilizer.progress())
                if word:
                    self.word_accepted.emit(word, prediction.confidence)

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                h, w, ch = rgb.shape
                image = QImage(rgb.data, w, h, ch * w,
                               QImage.Format.Format_RGB888).copy()
                self.frame_ready.emit(image)
        except Exception as error:
            had_error = True
            self.error_message.emit(str(error))
            self.status_changed.emit("error")
        finally:
            if cap is not None:
                cap.release()
            if recognizer is not None:
                recognizer.close()
            if not had_error:
                self.status_changed.emit("stopped")