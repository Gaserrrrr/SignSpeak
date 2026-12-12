"""
speech/speaker.py
Offline text-to-speech using the built-in Windows speech engine (SAPI via
System.Speech), driven by one long-running PowerShell process.
Used instead of pyttsx3 because pyttsx3 stops speaking after the first call
on this machine.

API (unchanged): speak(text), reset(), close()
"""
import subprocess
import sys

_PS_SCRIPT = (
    "Add-Type -AssemblyName System.Speech; "
    "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
    "$s.Rate = 0; "
    "while (($line = [Console]::In.ReadLine()) -ne $null) { "
    "  if ($line.Trim().Length -gt 0) { "
    "    $s.SpeakAsyncCancelAll(); "
    "    $null = $s.SpeakAsync($line) "
    "  } "
    "}"
)


class Speaker:
    def __init__(self):
        self._last_text = None
        self._proc = None

        flags = 0
        if sys.platform == "win32":
            flags = subprocess.CREATE_NO_WINDOW

        try:
            self._proc = subprocess.Popen(
                ["powershell", "-NoProfile", "-Command", _PS_SCRIPT],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
                encoding="utf-8",
                creationflags=flags,
            )
        except Exception as error:
            print("Speech init error:", error)

    def speak(self, text):
        """Speak text unless it equals the last spoken text.
        A new word interrupts the previous one."""
        if not text or text == self._last_text or self._proc is None:
            return
        self._last_text = text
        try:
            self._proc.stdin.write(text + "\n")
            self._proc.stdin.flush()
        except Exception as error:
            print("Speech error:", error)

    def reset(self):
        """Allow the same word to be spoken again."""
        self._last_text = None

    def close(self):
        if self._proc is not None:
            try:
                self._proc.stdin.close()
                self._proc.terminate()
            except Exception:
                pass
            self._proc = None


if __name__ == "__main__":
    import time

    speaker = Speaker()
    time.sleep(4)  # let PowerShell start
    print("Testing SignSpeak offline speech...")
    for word in ["Hello", "Yes", "Help"]:
        speaker.speak(word)
        time.sleep(2.5)
    input("You should have heard 3 words. Press Enter to exit...")
    speaker.close()