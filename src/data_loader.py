from pathlib import Path

import numpy as np

DATA_DIR = Path("data")


def load_dataset():
    X = []
    y = []
    classes = sorted(
        folder.name
        for folder in DATA_DIR.iterdir()
        if folder.is_dir() and len(folder.name) == 1
    )

    label_map = {char: index for index, char in enumerate(classes)}

    for char in classes:
        class_dir = DATA_DIR / char

        for file_path in sorted(class_dir.glob("*.npy")):
            X.append(np.load(file_path))
            y.append(label_map[char])

    return np.array(X), np.array(y), classes


if __name__ == "__main__":
    X, y, classes = load_dataset()

    print("Classes:", classes)
    print("X shape:", X.shape)
    print("y shape:", y.shape)
    print("Number of classes:", len(classes))
