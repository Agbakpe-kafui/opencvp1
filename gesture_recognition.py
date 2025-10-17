import os
os.environ["QT_QPA_PLATFORM"] = "xcb"

import cv2
import mediapipe as mp

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(min_detection_confidence=0.7, min_tracking_confidence=0.5)

def recognize_gesture(hand_landmarks):
    """Recognize basic gestures based on finger positions"""

    # Get landmark positions
    landmarks = hand_landmarks.landmark

    # Finger tip and base indices
    thumb_tip = landmarks[4]
    index_tip = landmarks[8]
    middle_tip = landmarks[12]
    ring_tip = landmarks[16]
    pinky_tip = landmarks[20]

    # Finger base positions (MCP joints)
    index_mcp = landmarks[5]
    middle_mcp = landmarks[9]
    ring_mcp = landmarks[13]
    pinky_mcp = landmarks[17]
    wrist = landmarks[0]

    # Check which fingers are extended
    fingers_up = []

    # Thumb (check x-axis for left/right hand)
    if thumb_tip.x < landmarks[3].x:  # Assuming right hand
        fingers_up.append(1)
    else:
        fingers_up.append(0)

    # Other fingers (check if tip is above base)
    fingers_up.append(1 if index_tip.y < index_mcp.y else 0)
    fingers_up.append(1 if middle_tip.y < middle_mcp.y else 0)
    fingers_up.append(1 if ring_tip.y < ring_mcp.y else 0)
    fingers_up.append(1 if pinky_tip.y < pinky_mcp.y else 0)

    # Recognize gestures
    total_fingers = sum(fingers_up)

    if total_fingers == 0:
        return "FIST"
    elif total_fingers == 5:
        return "OPEN HAND"
    elif fingers_up == [0, 1, 1, 0, 0]:
        return "PEACE"
    elif fingers_up == [1, 0, 0, 0, 0]:
        return "THUMBS UP"
    elif fingers_up == [0, 1, 0, 0, 0]:
        return "POINTING"
    elif fingers_up == [0, 1, 0, 0, 1]:
        return "ROCK"
    else:
        return f"{total_fingers} FINGERS"

cap = cv2.VideoCapture(0)

print("Press 'q' to quit")
print("Show gestures: Fist, Open Hand, Peace, Thumbs Up, Pointing, Rock")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Draw landmarks
            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            # Recognize gesture
            gesture = recognize_gesture(hand_landmarks)

            # Display gesture name
            cv2.putText(frame, gesture, (50, 50),
                       cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3)

    cv2.imshow("Gesture Recognition", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
hands.close()
