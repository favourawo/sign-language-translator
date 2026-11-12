
import cv2
import mediapipe as mp
import joblib
import math

# Load the trained model
model = joblib.load("sign_model.pkl")
print("Sign recognition model loaded!")

# Set up MediaPipe
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

base_options = BaseOptions(
    model_asset_path="models/hand_landmarker.task"
)

options = HandLandmarkerOptions(
    base_options=base_options,
    running_mode=VisionRunningMode.VIDEO,
    num_hands=1
)

detector = HandLandmarker.create_from_options(options)

# Open the webcam
camera = cv2.VideoCapture(0)
timestamp = 0

try:
    while True:
        success, frame = camera.read()

        if not success:
            print("Could not read from webcam")
            break

        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb_frame
        )

        timestamp += 1
        result = detector.detect_for_video(mp_image, timestamp)

        predicted_sign = "No hand detected"

        if result.hand_landmarks:
            hand = result.hand_landmarks[0]

            wrist = hand[0]
            middle_base = hand[9]

            dx = middle_base.x - wrist.x
            dy = middle_base.y - wrist.y

            reference_distance = math.sqrt(dx**2 + dy**2)

            if reference_distance > 0:
                normalized_landmarks = []

                for point in hand:
                    x = (point.x - wrist.x) / reference_distance
                    y = (point.y - wrist.y) / reference_distance

                    normalized_landmarks.append([x, y])

                flat_landmarks = []

                for pair in normalized_landmarks:
                    flat_landmarks.extend(pair)

                # Find the nearest training examples
                distances, indices = model.kneighbors(
                    [flat_landmarks]
                )

                nearest_distance = distances[0][0]

                # Predict only if the hand is sufficiently familiar
                if nearest_distance < 0.5:
                    prediction = model.predict([flat_landmarks])
                    predicted_sign = prediction[0]
                else:
                    predicted_sign = "Unknown"

        cv2.putText(
            frame,
            f"Predicted sign: {predicted_sign}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        cv2.imshow("Live Sign Prediction", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break

finally:
    camera.release()
    cv2.destroyAllWindows()
    detector.close()
