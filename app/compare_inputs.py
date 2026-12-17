import matplotlib.pyplot as plt
import numpy as np

from src.data_loader import load_dataset
from src.preprocessing import preprocess_data


def main():
    X, y, classes = load_dataset()
    X = preprocess_data(X)

    webcam_image = np.load("artifacts/trajectory.npy")

    fig, axes = plt.subplots(1, 2, figsize=(8, 4))

    axes[0].imshow(X[0].squeeze(), cmap="gray")
    axes[0].set_title(f"Training image ({classes[y[0]]})")
    axes[0].axis("off")

    axes[1].imshow(webcam_image, cmap="gray")
    axes[1].set_title("Webcam trajectory")
    axes[1].axis("off")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
