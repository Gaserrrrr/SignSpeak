"""
core/sentence.py
WordStabilizer: turns a stream of per-frame predictions into accepted words.
SentenceBuilder: collects accepted words into a sentence.

A gesture is accepted only after being held for `hold_seconds`.
After a word is accepted, the same word is not repeated until the hand goes
back to rest (NEUTRAL / no hand) or a different gesture starts.
"""
import time

from core.gestures import NEUTRAL_LABEL
from core.prediction import NO_HAND, UNCERTAIN


class WordStabilizer:
    def __init__(self, hold_seconds=0.8):
        self.hold_seconds = hold_seconds
        self._candidate = None
        self._start = 0.0
        self._fired = False

    def update(self, prediction, now=None):
        """Returns the accepted word (str) or None."""
        now = time.monotonic() if now is None else now
        label = prediction.label

        if label in (NEUTRAL_LABEL, NO_HAND):      # rest: allows repeating a word
            self._candidate = None
            self._fired = False
            return None

        if label == UNCERTAIN:                     # ignore brief doubt, don't reset
            return None

        if label != self._candidate:               # a new gesture starts
            self._candidate = label
            self._start = now
            self._fired = False
            return None

        if not self._fired and (now - self._start) >= self.hold_seconds:
            self._fired = True
            return label
        return None

    def progress(self, now=None):
        """0..1 hold progress of the current candidate (for UI feedback)."""
        if self._candidate is None or self._fired:
            return 0.0
        now = time.monotonic() if now is None else now
        return min((now - self._start) / self.hold_seconds, 1.0)


class SentenceBuilder:
    def __init__(self):
        self.words = []

    def add(self, word):
        self.words.append(word)

    def undo(self):
        if self.words:
            self.words.pop()

    def clear(self):
        self.words.clear()

    @property
    def text(self):
        if not self.words:
            return ""
        parts = [w.lower() for w in self.words]
        parts[0] = parts[0].capitalize()
        return " ".join(parts)