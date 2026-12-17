from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.feature_extraction import extract_trajectory_features


def main():
    points_path = Path("artifacts/trajectory_points.npy")

    if not points_path.exists():
        raise FileNotFoundError(
            "Trajectory points not found. Save a trajectory first."
        )

    points = np.load(points_path)
    features = extract_trajectory_features(points)

    median_point = features["median_point"]

    fig, ax = plt.subplots(figsize=(7, 7))

    # Plot the writing trajectory
    ax.plot(
        points[:, 0],
        points[:, 1],
        linewidth=2,
        marker=".",
        markersize=3,
        label="Trajectory",
    )

    # Plot the spatial median point
    ax.scatter(
        median_point[0],
        median_point[1],
        s=150,
        marker="X",
        label="Spatial median",
    )

    # Select approximately 10 evenly distributed points
    indices = np.linspace(
        0,
        len(points) - 1,
        min(10, len(points)),
        dtype=int,
    )

    # Draw lines from median point to selected points
    for index in indices:
        point = points[index]

        ax.plot(
            [median_point[0], point[0]],
            [median_point[1], point[1]],
            linestyle="--",
            linewidth=0.8,
            alpha=0.6,
        )

    ax.set_title("Spatial Median Angle Analysis")
    ax.set_xlabel("X coordinate (pixels)")
    ax.set_ylabel("Y coordinate (pixels)")

    # Preserve camera coordinate orientation
    ax.invert_yaxis()

    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.tight_layout()

    output_path = Path("artifacts/spatial_median_angle.png")
    fig.savefig(output_path, dpi=150, bbox_inches="tight")

    print(f"Plot saved to: {output_path}")

    plt.show()


if __name__ == "__main__":
    main()