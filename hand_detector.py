import cv2
import mediapipe as mp
import time

# Инициализация MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

cap = cv2.VideoCapture(0)

cv2.namedWindow('Hand Detection', cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
cv2.resizeWindow('Hand Detection', 640, 480)

print("Press 'ESC' to exit")

last_print_time = 0
print_interval = 1.0  # интервал между выводами (сек)

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("Camera error")
        break

    frame = cv2.flip(frame, 1)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(frame_rgb)

    current_time = time.time()

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:

            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            fingers_landmarks = {
                "thumb": [
                    hand_landmarks.landmark[1],
                    hand_landmarks.landmark[2],
                    hand_landmarks.landmark[3],
                    hand_landmarks.landmark[4]
                ],
                "index": [
                    hand_landmarks.landmark[5],
                    hand_landmarks.landmark[6],
                    hand_landmarks.landmark[7],
                    hand_landmarks.landmark[8]
                ],
                "middle": [
                    hand_landmarks.landmark[9],
                    hand_landmarks.landmark[10],
                    hand_landmarks.landmark[11],
                    hand_landmarks.landmark[12]
                ],
                "ring": [
                    hand_landmarks.landmark[13],
                    hand_landmarks.landmark[14],
                    hand_landmarks.landmark[15],
                    hand_landmarks.landmark[16]
                ],
                "little": [
                    hand_landmarks.landmark[17],
                    hand_landmarks.landmark[18],
                    hand_landmarks.landmark[19],
                    hand_landmarks.landmark[20]
                ]
            }

            def is_finger_up(finger):
                return all(finger[3].y < joint.y for joint in finger[:3])

            # печатаем только раз в секунду
            if current_time - last_print_time > print_interval:

                print("------")

                for name, finger in fingers_landmarks.items():
                    if is_finger_up(finger):
                        print(f"{name} finger up")

                last_print_time = current_time

    cv2.imshow('Hand Detection', frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
hands.close()