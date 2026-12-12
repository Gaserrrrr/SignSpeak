import sys

print("Python:", sys.version)

import cv2, numpy, pandas, sklearn, pyttsx3, PySide6
import mediapipe as mp

print("OpenCV:", cv2.__version__)
print("NumPy:", numpy.__version__)
print("pandas:", pandas.__version__)
print("scikit-learn:", sklearn.__version__)
print("PySide6:", PySide6.__version__)
print("MediaPipe:", mp.__version__)
print("MediaPipe legacy API (mp.solutions):", hasattr(mp, "solutions"))
print("MediaPipe Tasks API (mp.tasks):", hasattr(mp, "tasks"))

cap = cv2.VideoCapture(0)
ok, frame = cap.read()
cap.release()
print("Webcam:", "OK, frame " + str(frame.shape) if ok else "FAILED")

engine = pyttsx3.init()
engine.say("SignSpeak environment is ready")
engine.runAndWait()
print("Speech: OK")