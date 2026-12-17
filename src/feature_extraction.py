import numpy as np


def extract_trajectory_features(points):
    points = np.asarray(points, dtype=np.float32)

    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError("Points must have shape (n, 2).")

    if len(points) < 2:
        raise ValueError("At least two points are required.")

    differences = np.diff(points, axis=0)

    # Distance between consecutive points
    distances = np.linalg.norm(differences, axis=1)

    # Total trajectory length
    trajectory_length = np.sum(distances)

    # Overall displacement
    displacement = np.linalg.norm(points[-1] - points[0])

    # Bounding box
    min_x, max_x = points[:, 0].min(), points[:, 0].max()
    min_y, max_y = points[:, 1].min(), points[:, 1].max()

    width = max_x - min_x
    height = max_y - min_y

    # Writing direction for each segment
    directions = np.arctan2(
        differences[:, 1],
        differences[:, 0],
    )

    # Change in direction between consecutive segments
    direction_changes = np.arctan2(
        np.sin(np.diff(directions)),
        np.cos(np.diff(directions)),
    )

    # Approximate curvature
    if len(direction_changes) > 0:
        segment_distances = distances[1:]
        safe_distances = np.maximum(segment_distances, 1e-6)

        curvature = direction_changes / safe_distances

        mean_curvature = np.mean(np.abs(curvature))
        max_curvature = np.max(np.abs(curvature))
    else:
        mean_curvature = 0.0
        max_curvature = 0.0

    # Spatial median point
    median_x = np.median(points[:, 0])
    median_y = np.median(points[:, 1])

    median_point = np.array([median_x, median_y], dtype=np.float32)

    # Vectors from the median point to each trajectory point
    relative_points = points - median_point

    # Angles relative to the spatial median point
    spatial_median_angles = np.arctan2(relative_points[:, 1], relative_points[:, 0])

    return {
        "number_of_points": len(points),
        "bounding_box_width": float(width),
        "bounding_box_height": float(height),
        "trajectory_length": float(trajectory_length),
        "displacement": float(displacement),
        "writing_directions": directions,
        "direction_changes": direction_changes,
        "mean_curvature": float(mean_curvature),
        "max_curvature": float(max_curvature),
        "median_point": median_point,
        "spatial_median_angles": spatial_median_angles,
    }
