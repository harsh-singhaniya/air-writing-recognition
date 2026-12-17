import time

import cv2
import mediapipe as mp
import numpy as np

from src.trajectory import trajectory_to_image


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
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
                timestamp_ms = time.time_ns() // 1_000_000

                results = landmarker.detect_for_video(mp_image, timestamp_ms)
                if results.hand_landmarks:
                    tip = results.hand_landmarks[0][8]
                    x = int(tip.x * frame.shape[1])
                    y = int(tip.y * frame.shape[0])
                    points.append((x, y))

                cv2.putText(
                    frame,
                    "Draw | c: clear | s: preview | q: quit",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                )

                for i in range(1, len(points)):
                    cv2.line(frame, points[i - 1], points[i], (0, 255, 0), 2)

                cv2.imshow("Air Writing", frame)
                key = cv2.waitKey(1) & 0xFF

                if key == ord("c"):
                    points.clear()

                elif key == ord("s"):
                    if len(points) >= 2:
                        try:
                            image = trajectory_to_image(points)
                            preview = cv2.resize(
                                image, (280, 280), interpolation=cv2.INTER_NEAREST
                            )
                            cv2.imshow("28x28 Input", preview)

                            # Save the processed 28x28 image
                            np.save("artifacts/trajectory.npy", image)

                            # Save the original X-Y fingertip coordinates
                            np.save(
                                "artifacts/trajectory_points.npy",
                                np.asarray(points, dtype=np.float32),
                            )

                            print("Saved: artifacts/trajectory.npy")
                            print("Saved: artifacts/trajectory_points.npy")

                        except ValueError as error:
                            print(f"Error: {error}")

                elif key == ord("q"):
                    break

    finally:
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
