import os
os.environ["QT_QPA_PLATFORM"] = "xcb"

import cv2
import numpy as np
import mediapipe as mp

# Load MobileNet SSD for object detection
net = cv2.dnn.readNetFromCaffe("deploy.prototxt", "mobilenet_iter_73000.caffemodel")

classes = ["background", "aeroplane", "bicycle", "bird", "boat",
           "bottle", "bus", "car", "cat", "chair", "cow", "diningtable",
           "dog", "horse", "motorbike", "person", "pottedplant", "sheep",
           "sofa", "train", "tvmonitor"]

# Initialize MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.5)

def recognize_gesture(hand_landmarks):
    """Recognize basic gestures"""
    landmarks = hand_landmarks.landmark

    thumb_tip = landmarks[4]
    index_tip = landmarks[8]
    middle_tip = landmarks[12]
    ring_tip = landmarks[16]
    pinky_tip = landmarks[20]

    index_mcp = landmarks[5]
    middle_mcp = landmarks[9]
    ring_mcp = landmarks[13]
    pinky_mcp = landmarks[17]

    fingers_up = []
    fingers_up.append(1 if thumb_tip.x < landmarks[3].x else 0)
    fingers_up.append(1 if index_tip.y < index_mcp.y else 0)
    fingers_up.append(1 if middle_tip.y < middle_mcp.y else 0)
    fingers_up.append(1 if ring_tip.y < ring_mcp.y else 0)
    fingers_up.append(1 if pinky_tip.y < pinky_mcp.y else 0)

    total_fingers = sum(fingers_up)

    if total_fingers == 0:
        return "FIST"
    elif total_fingers == 5:
        return "OPEN"
    elif fingers_up == [0, 1, 1, 0, 0]:
        return "PEACE"
    elif fingers_up == [1, 0, 0, 0, 0]:
        return "THUMBS UP"
    elif fingers_up == [0, 1, 0, 0, 0]:
        return "POINTING"
    else:
        return f"{total_fingers}"

cap = cv2.VideoCapture(0)

print("Press 'q' to quit")
print("Combined: Object Detection (blue) + Gesture Recognition (green)")

frame_count = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break

    height, width = frame.shape[:2]
    frame_count += 1

    # Object detection (run every 3 frames for performance)
    if frame_count % 3 == 0:
        blob = cv2.dnn.blobFromImage(frame, 0.007843, (300, 300), 127.5)
        net.setInput(blob)
        detections = net.forward()

        for i in range(detections.shape[2]):
            confidence = detections[0, 0, i, 2]

            if confidence > 0.5:
                class_id = int(detections[0, 0, i, 1])
                x1 = int(detections[0, 0, i, 3] * width)
                y1 = int(detections[0, 0, i, 4] * height)
                x2 = int(detections[0, 0, i, 5] * width)
                y2 = int(detections[0, 0, i, 6] * height)

                label = f"{classes[class_id]}"
                cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.putText(frame, label, (x1, y1 - 10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

    # Hand tracking and gesture recognition (every frame)
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2),
                mp_drawing.DrawingSpec(color=(0, 255, 0), thickness=2)
            )

            gesture = recognize_gesture(hand_landmarks)
            cv2.putText(frame, f"Gesture: {gesture}", (50, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Object + Gesture Detection", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
hands.close()
