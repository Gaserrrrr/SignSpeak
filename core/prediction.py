"""
core/prediction.py
Common result type returned by every recognizer (camera now, glove later).
"""
import time
from dataclasses import dataclass, field

NO_HAND = "NO HAND"
UNCERTAIN = "UNCERTAIN"


@dataclass
class Prediction:
    label: str                 # gesture name, NO_HAND, or UNCERTAIN
    confidence: float          # 0..1
    timestamp: float = field(default_factory=time.time)
    source: str = "camera"     # "camera" now, "glove" / "hybrid" later