"""
core/gestures.py
Gesture dictionary for SignSpeak.
This is a CUSTOM project vocabulary, not a real sign language.
"""

NEUTRAL_LABEL = "NEUTRAL"

GESTURES = {
    "HELLO":  "Open palm, all five fingers extended and spread apart.",
    "YES":    "Closed fist with the thumb pointing up.",
    "NO":     "Only the index finger extended upward, other fingers closed.",
    "STOP":   "Four fingers extended and together, thumb folded across the palm.",
    "PLEASE": "Index and middle fingers extended in a V, others closed.",
    "HELP":   "Index, middle and ring fingers extended, thumb and pinky closed.",
    "LOVE":   "Thumb, index and pinky extended; middle and ring closed.",
    "OK":     "Thumb and index touching to form a circle; other three fingers extended.",
    "CALL":   "Thumb and pinky extended; index, middle and ring closed.",
    "WAIT":   "Closed fist with the thumb tucked in.",
}

# Labels the model is trained on (gestures + neutral class)
ALL_LABELS = list(GESTURES.keys()) + [NEUTRAL_LABEL]