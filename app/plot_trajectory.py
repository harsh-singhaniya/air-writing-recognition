from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from src.trajectory_plot import plot_xy_trajectory


def main():
    points_path = Path("artifacts/trajectory_points.npy")
    output_path = Path("artifacts/xy_trajectory.png")

    if not points_path.exists():
        raise FileNotFoundError(
            "Trajectory points not found. "
            "Run trajectory_preview.py and save a trajectory first."
        )

    points = np.load(points_path)
    plot_xy_trajectory(points, save_path=output_path)
    print(f"X-Y plot saved to: {output_path}")
    plt.show()


if __name__ == "__main__":
    main()
