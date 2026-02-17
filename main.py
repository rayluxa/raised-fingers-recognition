import cv2
import mediapipe as mp

# Инициализация MediaPipe Hands
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# Настройка детектора рук
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

# Захват видео с веб-камеры
cap = cv2.VideoCapture(0)

# Создание окна с возможностью изменения размера
cv2.namedWindow('Hand Detection', cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
cv2.resizeWindow('Hand Detection', 640, 480)  # Начальный размер окна

print("Нажмите 'ESC' для выхода")

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        print("Не удалось получить кадр с камеры")
        break

    # Инверсия (зеркальное отражение)
    frame = cv2.flip(frame, 1)

    # Конвертация BGR в RGB (MediaPipe работает с RGB)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    # Обработка изображения
    results = hands.process(frame_rgb)

    # Отрисовка результатов
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            # Отрисовка 21 точки и соединений между ними
            mp_drawing.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            # Словарь всех пальцев руки с их лэндмарками
            # Каждый палец представлен списком из 4 точек: [knuckle, joint1, joint2, tip]
            # пример обращения - fingers_landmarks["middle"][0] получаем координаты x,y,z костяшки среднего пальца т.е. hand_landmarks.landmark[9]
            fingers_landmarks = {
                "thumb": [
                    hand_landmarks.landmark[1],  # knuckle
                    hand_landmarks.landmark[2],  # joint1
                    hand_landmarks.landmark[3],  # joint2
                    hand_landmarks.landmark[4]  # tip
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
                """
                Функция проверят поднят ли определнный палец
                т.е. проверяем, выше ли кончик (tip) всех нижних точек палцьа
                finger = [knuckle, joint1, joint2, tip]
                """
                # finger = [knuckle, joint1, joint2, tip]; проверяем, выше ли кончик (tip) всех нижних точек
                return all(finger[3].y < joint.y for joint in finger[:3])


            for name, finger in fingers_landmarks.items():
                if is_finger_up(finger):
                    print(f"{name} палец поднят")

    # Показать результат
    cv2.imshow('Hand Detection', frame)

    # Выход по нажатию 'ESC'
    if cv2.waitKey(1) & 0xFF == 27:
        break

# Освобождение ресурсов
cap.release()
cv2.destroyAllWindows()
hands.close()