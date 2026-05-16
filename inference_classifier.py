import pickle
import cv2
import mediapipe as mp
import numpy as np

model_dict = pickle.load(open('./model.p', 'rb'))
model = model_dict['model']

cap = cv2.VideoCapture(0)

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.5
)

labels_dict = {
    'HELLO': 'HELLO',
    'YES': 'YES',
    'NO': 'NO'
}

while True:

    data_aux = []

    ret, frame = cap.read()

    H, W, _ = frame.shape

    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    results = hands.process(frame_rgb)

    if results.multi_hand_landmarks:

        for hand_landmarks in results.multi_hand_landmarks:

            mp_drawing.draw_landmarks(
                frame,
                hand_landmarks,
                mp_hands.HAND_CONNECTIONS
            )

            for landmark in hand_landmarks.landmark:

                data_aux.append(landmark.x)
                data_aux.append(landmark.y)

        prediction = model.predict([np.asarray(data_aux)])

        predicted_character = prediction[0]

        cv2.putText(
            frame,
            predicted_character,
            (50,50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.3,
            (0,255,0),
            3
        )

    cv2.imshow('frame', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()