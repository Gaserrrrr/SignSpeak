\# SignSpeak



Real-time hand gesture recognition from a webcam, with sentence building and offline text-to-speech, in a desktop app.



> \*\*Note:\*\* SignSpeak recognizes a \*\*custom 11-class gesture vocabulary\*\* designed for this project. It is \*\*not\*\* a sign language translator and does not support Egyptian Sign Language or any other real sign language.



\## Features



\- Live webcam hand tracking with 21 landmarks (MediaPipe Tasks API)

\- Gesture classification with a Random Forest model on 60 normalized landmark features

\- Confidence display, temporal smoothing, and a hold-to-confirm step that avoids accidental words

\- Sentence builder (undo / clear) and offline speech through the built-in Windows speech engine

\- Recognition history saved to CSV

\- PySide6 desktop interface (camera runs in a separate thread, so the UI stays responsive)

\- Tools to collect your own samples, retrain, and evaluate the model live



\## How it works



```mermaid

flowchart LR

&#x20;   CAM\[Webcam] --> TRK\[HandTracker<br/>MediaPipe HandLandmarker]

&#x20;   TRK --> FEAT\[Feature extraction<br/>60 normalized features]

&#x20;   FEAT --> CLF\[Random Forest classifier]

&#x20;   CLF --> SM\[Smoothing<br/>7-frame majority vote<br/>+ confidence threshold]

&#x20;   SM --> PRED\[Prediction<br/>label, confidence]

&#x20;   PRED --> STAB\[WordStabilizer<br/>hold 0.8 s]

&#x20;   STAB --> SENT\[SentenceBuilder]

&#x20;   SENT --> GUI\[PySide6 GUI]

&#x20;   SENT --> TTS\[Offline speech]

&#x20;   SENT --> HIST\[(history.csv)]



&#x20;   GLOVE\[Smart glove<br/>Arduino - planned] -.-> PRED

```



Every recognizer returns the same `Prediction(label, confidence, timestamp, source)` object, so a second source (the planned Arduino glove) can be added without changing the interface or the sentence logic.



\*\*Features.\*\* The 21 landmarks are moved to a wrist-relative origin, divided by the wrist-to-middle-finger-base distance (so hand position and distance from the camera do not matter), and the wrist is dropped. This gives 60 values per frame.



\## Gesture vocabulary



| Label | Hand shape |

|---|---|

| HELLO | Open palm, fingers spread |

| YES | Fist, thumb up |

| NO | Index finger only |

| STOP | Four fingers together, thumb across the palm |

| PLEASE | Index and middle fingers in a V |

| HELP | Index, middle and ring fingers extended |

| LOVE | Thumb, index and pinky extended |

| OK | Thumb and index forming a circle, other three extended |

| CALL | Thumb and pinky extended |

| WAIT | Fist, thumb tucked in |

| NEUTRAL | Relaxed hand, no gesture |



\## Evaluation (read this before trusting the numbers)



The dataset has about 250 samples for each of the 11 classes, recorded by one person with the right hand, one webcam, and varied lighting, distance and angle across several rounds.



| Test | Result |

|---|---|

| Contiguous-block cross-validation (5 folds) | 98.5% mean accuracy |

| Live per-frame test, no smoothing or threshold (707 frames, new conditions) | 97.6% |

| Live app test: each gesture performed twice | 20 of 20 words accepted correctly |

| Idle test (hand out of view, relaxed, moving, near the face), about 100 s | 0 false words |



!\[Live test confusion matrix](ml/models/live\_test\_confusion\_matrix.png)



Weakest classes in the live test: HELP (some frames predicted as NO) and HELLO (a few frames predicted as NEUTRAL).



\*\*Limitations.\*\*



\- Data comes from \*\*one user, one hand and one camera\*\*. Accuracy on other people, other hands or other cameras has \*\*not\*\* been measured and is expected to be lower.

\- The live tests are small and were done in a few sessions. They show the system works in the tested conditions; they are not a general accuracy guarantee.

\- An early random train/test split reported 100%. That number was misleading because neighbouring webcam frames are almost identical, so train and test shared near-duplicates. The first live test of that model scored 75.3%. The current numbers come from block-wise splits and live tests, and the live score improved after recording more varied data.

\- A tightly closed fist is sometimes lost by the hand detector when it is very close to the camera.



\## Installation



Tested on \*\*Windows 11\*\* with \*\*Python 3.13.5\*\*. Speech output uses the Windows speech engine, so the app is Windows-only as written.



```powershell

git clone https://github.com/Gaserrrrr/SignSpeak.git

cd SignSpeak

python -m venv venv

venv\\Scripts\\activate

pip install -r requirements.txt

```



Download the MediaPipe hand landmarker model (it is not stored in this repository):



```powershell

New-Item -ItemType Directory -Force vision\\models | Out-Null

Invoke-WebRequest -Uri "https://storage.googleapis.com/mediapipe-models/hand\_landmarker/hand\_landmarker/float16/1/hand\_landmarker.task" -OutFile "vision\\models\\hand\_landmarker.task"

```



Do not install `opencv-python` separately; MediaPipe already installs the OpenCV package it needs.



\## Usage



Run all commands from the project root with the virtual environment active.



```powershell

python -m app.main          # desktop application

python -m vision.recognizer # simple OpenCV demo window

```



Collect data, retrain and evaluate with your own samples:



```powershell

python -m ml.collect\_data   # keys 1-9, 0, N select a gesture, C starts/stops recording, Q quits

python -m ml.train\_v2       # block cross-validation, then saves ml/models/signspeak\_model.joblib

python -m ml.evaluate\_live  # live per-frame test with a confusion matrix

```



Back up `dataset/signspeak\_dataset.csv` and the current model before retraining.



\## Project structure



```text

SignSpeak/

├── app/        PySide6 GUI (main.py) and camera thread (worker.py)

├── core/       gesture vocabulary, Prediction type, word/sentence logic

├── vision/     hand tracking, feature extraction, camera recognizer

├── ml/         data collection, training, evaluation, trained model

├── speech/     offline speech (Windows System.Speech)

├── dataset/    recorded landmark features (CSV)

└── requirements.txt

```



\## Roadmap



\- \[ ] Arduino smart glove with flex sensors (separate recognizer with the same `Prediction` interface)

\- \[ ] Confidence-based fusion of camera and glove, validated against camera-only and glove-only on the same held-out set

\- \[ ] Data from more users to measure generalization



The glove and fusion are \*\*not implemented yet\*\*; the GUI shows them as disabled placeholders.



\## Acknowledgements



Hand tracking uses \[MediaPipe](https://ai.google.dev/edge/mediapipe) by Google. Please check MediaPipe's terms for the model file you download.

