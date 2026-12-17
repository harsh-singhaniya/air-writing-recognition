import time

import cv2
import mediapipe as mp

from app.predict import load_prediction_model, predict_image
from src.trajectory import trajectory_to_image

MODEL_PATH = "models/air_handwriting_cnn.keras"
HAND_MODEL_PATH = "hand_landmarker.task"


def main():
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        raise RuntimeError("Could not open webcam.")

    model = load_prediction_model()

    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=HAND_MODEL_PATH),
        running_mode=VisionRunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.7,
        min_tracking_confidence=0.7,
    )

    points = []
    prediction_text = "Prediction: -"
    start_time = time.perf_counter()

    print("Live recognizer started.")
    print("Draw a letter, press 'p' to predict.")
    print("Press 'c' to clear, 'q' to quit.")

    try:
        with HandLandmarker.create_from_options(options) as landmarker:
            while True:
                success, frame = camera.read()
                if not success:
                    break

                frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(
                    frame,
                    cv2.COLOR_BGR2RGB
                )
                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame
                )

                timestamp_ms = int((time.perf_counter() - start_time) * 1000)
                results = landmarker.detect_for_video(
                    mp_image,
                    timestamp_ms,
                )
                if results.hand_landmarks:
                    index_tip = results.hand_landmarks[0][8]

                    x = int(index_tip.x * frame.shape[1])
                    y = int(index_tip.y * frame.shape[0])

                    points.append((x, y))
                    cv2.circle(
                        frame,
                        (x, y),
                        6,
                        (0, 0, 255),
                        -1
                    )

                for i in range(1, len(points)):
                    cv2.line(
                        frame,
                        points[i - 1],
                        points[i],
                        (0, 255, 0),
                        2
                    )

                cv2.putText(
                    frame,
                    "p: predict | c: clear | q: quit",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (255, 255, 255),
                    2
                )
                cv2.putText(
                    frame,
                    prediction_text,
                    (10, 65),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 255),
                    2
                )
                cv2.imshow("Live Air-Writing Recognizer", frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("c"):
                    points.clear()
                    prediction_text = "Prediction: -"

                elif key == ord("p"):
                    if len(points) < 2:
                        prediction_text = "Draw a letter first."
                        continue

                    try:
                        image = trajectory_to_image(points)
                        predicted_label, confidence = predict_image(
                            model,
                            image
                        )
                        prediction_text = (
                            f"Prediction: {predicted_label} " f"({confidence:.1%})"
                        )
                        print(prediction_text)

                    except ValueError as error:
                        prediction_text = str(error)

                elif key == ord("q"):
                    break

    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
