from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.feature_extraction import extract_trajectory_features


def main():
    points_path = Path("artifacts/trajectory_points.npy")

    if not points_path.exists():
        raise FileNotFoundError("Trajectory points not found. Save a trajectory first.")

    points = np.load(points_path)
    features = extract_trajectory_features(points)

    curvature = features["direction_changes"]

    if len(curvature) == 0:
        print("Not enough points to calculate curvature.")
        return

    plt.figure(figsize=(10, 5))

    plt.plot(
        range(len(curvature)),
        curvature,
        marker=".",
        markersize=3,
    )

    plt.axhline(0, linewidth=1)

    plt.title("Direction Change Along Writing Trajectory")
    plt.xlabel("Trajectory segment")
    plt.ylabel("Direction change (radians)")
    plt.grid(True, alpha=0.3)

    plt.tight_layout()

    output_path = Path("artifacts/curvature_plot.png")
    plt.savefig(output_path, dpi=150, bbox_inches="tight")

    print(f"Curvature plot saved to: {output_path}")

    plt.show()


if __name__ == "__main__":
    main()
