import numpy as np


def preprocess_data(X):
    X = X.astype(np.float32)
    X_min = X.min()
    X_max = X.max()
    X = (X - X_min) / (X_max - X_min)
    # Add channel dimension for CNN
    X = X[..., np.newaxis]
    return X
