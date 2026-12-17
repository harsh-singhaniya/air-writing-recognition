from pathlib import Path

import numpy as np

from src.feature_extraction import extract_trajectory_features


def main():
    points_path = Path("artifacts/trajectory_points.npy")
    if not points_path.exists():
        raise FileNotFoundError(
            "Trajectory points not found. " "Save a trajectory first."
        )

    points = np.load(points_path)
    features = extract_trajectory_features(points)

    print("\nTrajectory Features")
    print("-" * 30)

    for name, value in features.items():
        if isinstance(value, np.ndarray):
            print(f"{name}:")
            print(value)
        else:
            print(f"{name}: {value}")


if __name__ == "__main__":
    main()
