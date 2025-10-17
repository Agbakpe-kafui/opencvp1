# OpenCV Object Recognition Guide

Simple guide to object detection and gesture recognition with OpenCV + MediaPipe.

---

## What You Have

### 1. Object Detection (MobileNet SSD)
Detects 20 objects: people, cars, dogs, bottles, etc.

**Files:**
- `webcam_detection_v2.py` - Live webcam object detection
- `deploy.prototxt` - Model structure
- `mobilenet_iter_73000.caffemodel` - Pre-trained weights

**Run:**
```bash
python webcam_detection_v2.py
```

---

### 2. Hand Tracking (MediaPipe)
Tracks 21 points on your hand in real-time.

**Files:**
- `hand_tracking.py` - Basic hand skeleton tracking

**Run:**
```bash
pip install mediapipe  # If not installed
python hand_tracking.py
```

---

### 3. Gesture Recognition
Recognizes: Fist, Open Hand, Peace, Thumbs Up, Pointing, Rock

**Files:**
- `gesture_recognition.py` - Detects hand gestures

**Run:**
```bash
python gesture_recognition.py
```

---

### 4. Combined Detection
Objects (blue boxes) + Gestures (green) at the same time.

**Files:**
- `combined_detection.py` - Both running together

**Run:**
```bash
python combined_detection.py
```

---

## How It Works

### Pre-trained Models
- AI that already learned to see objects
- Skip training (expensive/slow)
- Just download and use

**MobileNet SSD:**
- 23MB model
- Trained on millions of images
- Fast, lightweight

**MediaPipe:**
- Google's hand tracking model
- Finds 21 hand landmarks
- Built for real-time use

### The Process
```
Camera → Preprocess → Model → Results → Draw on screen
```

1. **Load model:** `cv2.dnn.readNet()`
2. **Prepare image:** `blobFromImage()` - resize & normalize
3. **Run detection:** `net.forward()` - runs the AI
4. **Parse results:** Get boxes, labels, confidence scores
5. **Display:** Draw rectangles and text

---

## Setup

### Requirements
- **Python 3.12 or 3.11** (MediaPipe doesn't support 3.13 yet)
- Webcam
- Linux (Fedora/Ubuntu) or macOS

### Install Dependencies
```bash
python3.12 -m venv venv312
source venv312/bin/activate
pip install -r requirements.txt
```

### Download Models
```bash
./setup_mobilenet.sh
```

---

## Troubleshooting

### Wayland Error (Hyprland)
Fixed in code with:
```python
os.environ["QT_QPA_PLATFORM"] = "xcb"
```

### MediaPipe Not Installing
Python 3.13 not supported yet. Use Python 3.12:
```bash
python3.12 -m venv venv312
source venv312/bin/activate
```

### Webcam Not Working
Check permissions:
```bash
sudo usermod -a -G video $USER
```
Log out and back in.

### Slow Performance
- Lower resolution: Change `(300, 300)` to `(224, 224)`
- Skip frames: Process every 3rd frame
- Already done in `combined_detection.py`

---

## Key Concepts

**Blob:** 4D array format neural networks need (batch, channels, height, width)

**Confidence:** How sure the model is (0.0-1.0). We use >0.5 (50%)

**NMS (Non-Maximum Suppression):** Removes duplicate detections of same object

**Landmarks:** Specific points on hands (fingertips, knuckles, etc.)

---

## Next Steps

### More Accurate Models
- YOLOv8 (latest, most accurate)
- EfficientDet (Google's model)
- Cloud APIs (Google Vision, AWS Rekognition)

### Train Your Own Model
1. Collect 500+ images
2. Label with LabelImg or Roboflow
3. Fine-tune YOLOv8
4. Use Google Colab (free GPU)

### Add More Features
- Face detection
- Pose estimation
- Object tracking across frames
- Count objects
- Trigger actions based on gestures

---

## Files Overview

```
opencvTest/
├── webcam_detection_v2.py      # Object detection
├── hand_tracking.py             # Hand skeleton
├── gesture_recognition.py       # Gesture classifier
├── combined_detection.py        # Both together
├── setup_mobilenet.sh           # Download models
├── deploy.prototxt              # Model config
├── mobilenet_iter_73000.caffemodel  # Weights
└── README.md                    # This file
```

---

## Resources

- OpenCV DNN: https://docs.opencv.org/master/d2/d58/tutorial_table_of_content_dnn.html
- MediaPipe: https://google.github.io/mediapipe/
- YOLOv8: https://docs.ultralytics.com/
- Roboflow (training): https://roboflow.com/

---

Press 'q' to quit any running script.
