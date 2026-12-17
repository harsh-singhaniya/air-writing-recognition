import cv2
import numpy as np


def trajectory_to_image(points, image_size=28, padding=3):
    if len(points) < 2:
        raise ValueError("Not enough points to create an image.")

    points = np.array(points, dtype=np.float32)

    min_x, min_y = points.min(axis=0)
    max_x, max_y = points.max(axis=0)

    width = max_x - min_x
    height = max_y - min_y

    if width == 0 or height == 0:
        raise ValueError("Trajectory has no meaningful movement.")

    # Normalize coordinates to a square while preserving aspect ratio.
    scale = min(
        (image_size - 2 * padding) / width,
        (image_size - 2 * padding) / height,
    )

    new_width = width * scale
    new_height = height * scale

    offset_x = (image_size - new_width) / 2
    offset_y = (image_size - new_height) / 2

    points[:, 0] = (points[:, 0] - min_x) * scale + offset_x
    points[:, 1] = (points[:, 1] - min_y) * scale + offset_y

    points = np.round(points).astype(np.int32)

    canvas = np.zeros(
        (image_size, image_size),
        dtype=np.uint8,
    )

    for i in range(1, len(points)):
        cv2.line(
            canvas,
            tuple(points[i - 1]),
            tuple(points[i]),
            255,
            1,
            cv2.LINE_AA,
        )

    return canvas.astype(np.float32) / 255.0