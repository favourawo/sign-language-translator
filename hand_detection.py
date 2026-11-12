import cv2
import mediapipe as mp
import math
import json

from mediapipe.tasks import python
from mediapipe.tasks.python import vision

base_options = python.BaseOptions(model_asset_path="models/hand_landmarker.task")

options = vision.HandLandmarkerOptions(
    base_options=base_options, num_hands=2, running_mode=vision.RunningMode.VIDEO
)
detector = vision.HandLandmarker.create_from_options(options)

camera = cv2.VideoCapture(0)

timestamp = 0
frame_count = 0
samples_collected = 0
collecting = False
try:
    with open("data.json", "r") as file:
        data = json.load(file)
except FileNotFoundError:
    data = []

label = input("Enter sign label: ")


while True:
    frame_count += 1
    flat_landmarks = None
    success, frame = camera.read()

    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

    timestamp += 1

    result = detector.detect_for_video(mp_image, timestamp)
    height, width, _ = frame.shape

    connections = [
        (0, 1),
        (1, 2),
        (2, 3),
        (3, 4),
        (0, 5),
        (5, 6),
        (6, 7),
        (7, 8),
        (5, 9),
        (9, 10),
        (10, 11),
        (11, 12),
        (9, 13),
        (13, 14),
        (14, 15),
        (15, 16),
        (13, 17),
        (17, 18),
        (18, 19),
        (19, 20),
        (0, 17),
    ]
    if result.hand_landmarks:
        hand = result.hand_landmarks[0]
        wrist = hand[0]
        middle_base = hand[9]

        dx = middle_base.x - wrist.x
        dy = middle_base.y - wrist.y

        reference_distance = math.sqrt(dx**2 + dy**2)
        for landmark in hand:
            x = int(landmark.x * width)
            y = int(landmark.y * height)
            cv2.circle(frame, (x, y), 8, (0, 255, 0), -1)

        normalized_landmarks = []

        for landmark in hand:
            relative_x = landmark.x - wrist.x
            relative_y = landmark.y - wrist.y

            normalized_x = relative_x / reference_distance
            normalized_y = relative_y / reference_distance

            normalized_landmarks.append([normalized_x, normalized_y])

        flat_landmarks = []

        for pair in normalized_landmarks:
            flat_landmarks.extend(pair)
            

        for connection in connections:
            start, end = connection

            start_point = hand[start]
            end_point = hand[end]

            start_x = int(start_point.x * width)
            start_y = int(start_point.y * height)

            end_x = int(end_point.x * width)
            end_y = int(end_point.y * height)

            cv2.line(frame, (start_x, start_y), (end_x, end_y), (255, 0, 0), 2)

    #print(result)

    cv2.imshow("Hand Detection", frame)

    key = cv2.waitKey(1)

    # print("KEY:", key)

    if key == ord("q"):
        break
    if key == ord(" ") and not collecting:
        collecting = True
        print("Collection started!")

    if collecting and frame_count % 10 == 0 and flat_landmarks is not None:
        data.append({
        "sample": flat_landmarks,
        "label": label
        })
        samples_collected += 1
        print("Sample collected:", samples_collected)
        if samples_collected == 50:
            print("50 samples collected. Stopping!")
            break
    
print("Number of samples:", len(data))
#print("First sample:", data[0])

with open("data.json", "w") as file:
    json.dump(data, file, indent=4)

camera.release()
cv2.destroyAllWindows()
