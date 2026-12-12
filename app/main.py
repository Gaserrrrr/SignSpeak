"""
app/main.py
SignSpeak desktop application (PySide6).
Run from the project root:  python -m app.main
"""
import csv
import sys
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (QApplication, QCheckBox, QComboBox, QFrame,
                               QHBoxLayout, QLabel, QListWidget, QMainWindow,
                               QProgressBar, QPushButton, QSizePolicy,
                               QTextEdit, QVBoxLayout, QWidget)

from app.worker import CameraWorker
from core.sentence import SentenceBuilder
from speech.speaker import Speaker

ROOT = Path(__file__).resolve().parent.parent
HISTORY_PATH = ROOT / "database" / "history.csv"

STYLE = """
QMainWindow, QWidget { background:#0b1220; color:#d6e4ff;
    font-family:'Segoe UI'; font-size:14px; }
QFrame#panel { background:#101a30; border:1px solid #1d3b66; border-radius:10px; }
QLabel#title { font-size:26px; font-weight:700; color:#38e8ff; letter-spacing:5px; }
QLabel#subtitle { color:#6f8bb3; font-size:12px; }
QLabel#section { color:#6f8bb3; font-size:12px; letter-spacing:2px; }
QLabel#video { background:#05080f; border:1px solid #1d3b66; border-radius:10px;
    color:#6f8bb3; }
QPushButton { background:#12325a; border:1px solid #2a6fb5; border-radius:6px;
    padding:8px 14px; color:#e6f2ff; }
QPushButton:hover { background:#1a4a82; }
QPushButton:disabled { color:#5d7391; background:#0e1c33; border-color:#1d3b66; }
QPushButton#primary { background:#0aa6c2; border-color:#38e8ff; color:#04121c;
    font-weight:700; }
QPushButton#primary:hover { background:#14c4e2; }
QPushButton#stop { background:#7a1f2b; border-color:#e0556a; }
QProgressBar { background:#0b1424; border:1px solid #1d3b66; border-radius:5px;
    text-align:center; color:#d6e4ff; height:16px; }
QProgressBar::chunk { background:#38e8ff; border-radius:4px; }
QProgressBar#hold::chunk { background:#ffd84a; }
QTextEdit, QListWidget, QComboBox { background:#0b1424;
    border:1px solid #1d3b66; border-radius:6px; padding:4px; }
QCheckBox { spacing:8px; }
"""

COLOR_ON = "#3dff8f"
COLOR_OFF = "#5d7391"
COLOR_BAD = "#ff5c6c"
COLOR_WAIT = "#ffd84a"


def append_history(word, confidence):
    HISTORY_PATH.parent.mkdir(exist_ok=True)
    is_new = not HISTORY_PATH.exists()
    with open(HISTORY_PATH, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["timestamp", "word", "confidence", "source"])
        writer.writerow([datetime.now().isoformat(timespec="seconds"),
                         word, f"{confidence:.3f}", "camera"])


def panel():
    frame = QFrame()
    frame.setObjectName("panel")
    return frame


def section_label(text):
    label = QLabel(text)
    label.setObjectName("section")
    return label


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("SignSpeak")
        self.resize(1180, 720)

        self.sentence = SentenceBuilder()
        self.speaker = Speaker()
        self.worker = None

        self._build_ui()
        self._set_camera_status("stopped")
        self._set_dot(self.glove_dot, COLOR_OFF)

    # ---------- UI ----------
    def _build_ui(self):
        root = QWidget()
        self.setCentralWidget(root)
        outer = QVBoxLayout(root)
        outer.setContentsMargins(18, 14, 18, 14)
        outer.setSpacing(12)

        # header
        header = QHBoxLayout()
        title_box = QVBoxLayout()
        title = QLabel("SIGNSPEAK")
        title.setObjectName("title")
        subtitle = QLabel("Hand gesture recognition  |  custom project vocabulary")
        subtitle.setObjectName("subtitle")
        title_box.addWidget(title)
        title_box.addWidget(subtitle)
        header.addLayout(title_box)
        header.addStretch()
        outer.addLayout(header)

        body = QHBoxLayout()
        body.setSpacing(14)
        outer.addLayout(body, 1)

        # left: video
        left = QVBoxLayout()
        self.video = QLabel("Camera is off\nPress START CAMERA")
        self.video.setObjectName("video")
        self.video.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.video.setMinimumSize(640, 480)
        self.video.setSizePolicy(QSizePolicy.Policy.Ignored,
                                 QSizePolicy.Policy.Ignored)
        left.addWidget(self.video, 1)

        controls = QHBoxLayout()
        self.camera_button = QPushButton("START CAMERA")
        self.camera_button.setObjectName("primary")
        self.camera_button.clicked.connect(self.toggle_camera)
        controls.addWidget(self.camera_button)
        controls.addStretch()
        left.addLayout(controls)
        body.addLayout(left, 3)

        # right column
        right = QVBoxLayout()
        right.setSpacing(12)
        body.addLayout(right, 2)

        # status panel
        status_panel = panel()
        sp = QVBoxLayout(status_panel)
        sp.addWidget(section_label("STATUS"))
        cam_row = QHBoxLayout()
        self.camera_dot = QLabel("●")
        self.camera_text = QLabel("Camera")
        cam_row.addWidget(self.camera_dot)
        cam_row.addWidget(self.camera_text)
        cam_row.addStretch()
        sp.addLayout(cam_row)
        glove_row = QHBoxLayout()
        self.glove_dot = QLabel("●")
        glove_row.addWidget(self.glove_dot)
        glove_row.addWidget(QLabel("Smart glove: not connected (added later)"))
        glove_row.addStretch()
        sp.addLayout(glove_row)
        mode_row = QHBoxLayout()
        mode_row.addWidget(QLabel("Mode"))
        self.mode_box = QComboBox()
        self.mode_box.addItems(["Camera", "Glove (coming soon)",
                                "Hybrid (coming soon)"])
        model = self.mode_box.model()
        for i in (1, 2):
            model.item(i).setEnabled(False)
        mode_row.addWidget(self.mode_box, 1)
        sp.addLayout(mode_row)
        right.addWidget(status_panel)

        # recognition panel
        rec_panel = panel()
        rp = QVBoxLayout(rec_panel)
        rp.addWidget(section_label("RECOGNIZED GESTURE"))
        self.gesture_label = QLabel("-")
        self.gesture_label.setStyleSheet(
            f"font-size:40px; font-weight:700; color:{COLOR_OFF};")
        rp.addWidget(self.gesture_label)
        rp.addWidget(QLabel("Confidence"))
        self.confidence_bar = QProgressBar()
        self.confidence_bar.setRange(0, 100)
        rp.addWidget(self.confidence_bar)
        rp.addWidget(QLabel("Hold to confirm"))
        self.hold_bar = QProgressBar()
        self.hold_bar.setObjectName("hold")
        self.hold_bar.setRange(0, 100)
        self.hold_bar.setTextVisible(False)
        rp.addWidget(self.hold_bar)
        right.addWidget(rec_panel)

        # sentence panel
        sent_panel = panel()
        tp = QVBoxLayout(sent_panel)
        tp.addWidget(section_label("TEXT"))
        self.text_box = QTextEdit()
        self.text_box.setReadOnly(True)
        self.text_box.setFixedHeight(80)
        self.text_box.setStyleSheet("font-size:20px;")
        tp.addWidget(self.text_box)
        buttons = QHBoxLayout()
        self.speak_button = QPushButton("SPEAK")
        self.speak_button.setObjectName("primary")
        self.speak_button.clicked.connect(self.speak_sentence)
        self.undo_button = QPushButton("UNDO")
        self.undo_button.clicked.connect(self.undo_word)
        self.clear_button = QPushButton("CLEAR")
        self.clear_button.clicked.connect(self.clear_text)
        buttons.addWidget(self.speak_button)
        buttons.addWidget(self.undo_button)
        buttons.addWidget(self.clear_button)
        tp.addLayout(buttons)
        self.auto_speak = QCheckBox("Speak each word automatically")
        self.auto_speak.setChecked(True)
        tp.addWidget(self.auto_speak)
        right.addWidget(sent_panel)

        # history panel
        hist_panel = panel()
        hp = QVBoxLayout(hist_panel)
        hp.addWidget(section_label("HISTORY (saved to database/history.csv)"))
        self.history = QListWidget()
        hp.addWidget(self.history)
        right.addWidget(hist_panel, 1)

    # ---------- helpers ----------
    @staticmethod
    def _set_dot(label, color):
        label.setStyleSheet(f"color:{color}; font-size:16px;")

    def _set_camera_status(self, status):
        texts = {
            "stopped": ("Camera: off", COLOR_OFF),
            "starting": ("Camera: starting...", COLOR_WAIT),
            "running": ("Camera: connected", COLOR_ON),
            "error": ("Camera: error", COLOR_BAD),
        }
        text, color = texts.get(status, ("Camera", COLOR_OFF))
        self.camera_text.setText(text)
        self._set_dot(self.camera_dot, color)

    # ---------- camera ----------
    def toggle_camera(self):
        if self.worker is not None and self.worker.isRunning():
            self.stop_camera()
        else:
            self.start_camera()

    def start_camera(self):
        self.worker = CameraWorker()
        self.worker.frame_ready.connect(self.on_frame)
        self.worker.prediction_ready.connect(self.on_prediction)
        self.worker.hold_progress.connect(self.on_hold)
        self.worker.word_accepted.connect(self.on_word)
        self.worker.status_changed.connect(self.on_status)
        self.worker.error_message.connect(self.on_error)
        self.worker.finished.connect(self.on_worker_finished)
        self.worker.start()
        self.camera_button.setText("STOP CAMERA")
        self.camera_button.setObjectName("stop")
        self.camera_button.setStyle(self.camera_button.style())

    def stop_camera(self):
        if self.worker is not None:
            self.worker.stop()
            self.worker.wait(3000)

    def on_worker_finished(self):
        self.camera_button.setText("START CAMERA")
        self.camera_button.setObjectName("primary")
        self.camera_button.setStyle(self.camera_button.style())
        self.video.setPixmap(QPixmap())
        self.video.setText("Camera is off\nPress START CAMERA")
        self.gesture_label.setText("-")
        self.gesture_label.setStyleSheet(
            f"font-size:40px; font-weight:700; color:{COLOR_OFF};")
        self.confidence_bar.setValue(0)
        self.hold_bar.setValue(0)

    # ---------- worker signals ----------
    def on_frame(self, image):
        pixmap = QPixmap.fromImage(image)
        self.video.setPixmap(pixmap.scaled(
            self.video.size(), Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.FastTransformation))

    def on_prediction(self, label, confidence):
        if label == "NO HAND":
            color = COLOR_OFF
        elif label == "UNCERTAIN":
            color = COLOR_WAIT
        elif label == "NEUTRAL":
            color = "#6fa8ff"
        else:
            color = "#38e8ff"
        self.gesture_label.setText(label)
        self.gesture_label.setStyleSheet(
            f"font-size:40px; font-weight:700; color:{color};")
        self.confidence_bar.setValue(int(confidence * 100))

    def on_hold(self, progress):
        self.hold_bar.setValue(int(progress * 100))

    def on_word(self, word, confidence):
        self.sentence.add(word)
        self.text_box.setPlainText(self.sentence.text)
        stamp = datetime.now().strftime("%H:%M:%S")
        self.history.insertItem(0, f"{stamp}   {word}   {confidence * 100:.0f}%")
        try:
            append_history(word, confidence)
        except OSError as error:
            print("History save error:", error)
        if self.auto_speak.isChecked():
            self.speaker.reset()
            self.speaker.speak(word)

    def on_status(self, status):
        self._set_camera_status(status)

    def on_error(self, message):
        self.video.setText(f"Camera error:\n{message}")
        print("Camera error:", message)

    # ---------- text buttons ----------
    def speak_sentence(self):
        text = self.sentence.text
        if text:
            self.speaker.reset()
            self.speaker.speak(text)

    def undo_word(self):
        self.sentence.undo()
        self.text_box.setPlainText(self.sentence.text)

    def clear_text(self):
        self.sentence.clear()
        self.text_box.clear()

    # ---------- shutdown ----------
    def closeEvent(self, event):
        self.stop_camera()
        self.speaker.close()
        super().closeEvent(event)


def main():
    app = QApplication(sys.argv)
    app.setStyleSheet(STYLE)
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()