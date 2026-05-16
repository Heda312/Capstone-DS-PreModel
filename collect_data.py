import os
import cv2

DATA_DIR = './data'
classes = ['HELLO', 'YES', 'NO']

num_samples = 300

if not os.path.exists(DATA_DIR):
    os.makedirs(DATA_DIR)

cap = cv2.VideoCapture(0)

for class_name in classes:

    class_path = os.path.join(DATA_DIR, class_name)

    if not os.path.exists(class_path):
        os.makedirs(class_path)

    print(f'Collecting data for {class_name}')

    counter = 0

    while counter < num_samples:

        ret, frame = cap.read()

        cv2.putText(
            frame,
            f'Collecting {class_name} : {counter}',
            (50,50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0,255,0),
            2
        )

        cv2.imshow('frame', frame)

        cv2.waitKey(25)

        cv2.imwrite(
            os.path.join(class_path, f'{counter}.jpg'),
            frame
        )

        counter += 1

cap.release()
cv2.destroyAllWindows()