import time

import cv2
import mediapipe as mp
import numpy as np


def main():
    camera = cv2.VideoCapture(0)

    if not camera.isOpened():
        raise RuntimeError("Could not open webcam.")

    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    VisionRunningMode = mp.tasks.vision.RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path="hand_landmarker.task"),
        running_mode=VisionRunningMode.VIDEO,
        num_hands=1,
        min_hand_detection_confidence=0.7,
        min_hand_presence_confidence=0.7,
        min_tracking_confidence=0.7,
    )

    points = []

    try:
        with HandLandmarker.create_from_options(options) as landmarker:
            while True:
                success, frame = camera.read()

                if not success:
                    break

                frame = cv2.flip(frame, 1)

                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

                mp_image = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=rgb_frame,
                )

                timestamp_ms = time.time_ns() // 1_000_000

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
                        -1,
                    )

                for i in range(1, len(points)):
                    cv2.line(
                        frame,
                        points[i - 1],
                        points[i],
                        (0, 255, 0),
                        2,
                    )

                cv2.putText(
                    frame,
                    "Press c to clear | q to quit",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (255, 255, 255),
                    2,
                )

                cv2.imshow("Air Writing Trace", frame)

                key = cv2.waitKey(1) & 0xFF

                if key == ord("c"):
                    points.clear()

                elif key == ord("q"):
                    break

    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
