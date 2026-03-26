import cv2
import mediapipe as mp
import time
import math

# MediaPipe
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

print("Press ESC to exit")

last_print_time = 0
print_interval = 1.0


# функция расстояния между пальцами
def finger_distance(point1, point2, frame):

    h, w, _ = frame.shape

    x1, y1 = int(point1.x * w), int(point1.y * h)
    x2, y2 = int(point2.x * w), int(point2.y * h)

    distance = math.hypot(x2 - x1, y2 - y1)

    # фиолетовая линия
    cv2.line(frame, (x1, y1), (x2, y2), (255, 0, 255), 3)

    return distance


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

            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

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

            # расстояние между большим и указательным
            thumb_tip = hand_landmarks.landmark[4]
            index_tip = hand_landmarks.landmark[8]

            dist = finger_distance(thumb_tip, index_tip, frame)

            # вывод расстояния на экран
            cv2.putText(
                frame,
                f"Distance: {int(dist)}",
                (30, 50),
                cv2.FONT_HERSHEY_SIMPLEX,
                1,
                (255, 0, 255),
                2
            )

            # печать в консоль раз в секунду
            if current_time - last_print_time > print_interval:

                print("----------------------------")

                for name, finger in fingers_landmarks.items():
                    if is_finger_up(finger):
                        print(f"{name} finger up")

                print(f"Thumb-Index distance: {int(dist)}")

                last_print_time = current_time

    cv2.imshow('Hand Detection', frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break


cap.release()
cv2.destroyAllWindows()
hands.close()