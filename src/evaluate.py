from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from tensorflow.keras.models import load_model

from .prepare_data import prepare_data
from .visualization import plot_sample_predictions

MODEL_PATH = Path("models/air_handwriting_cnn.keras")


def evaluate_model():
    _, X_test, _, y_test, classes = prepare_data()

    model = load_model(MODEL_PATH)

    test_loss, test_accuracy = model.evaluate(X_test, y_test, verbose=0)

    print("Test loss:", test_loss)
    print("Test accuracy:", test_accuracy)

    predictions = model.predict(X_test, verbose=0)
    y_pred = np.argmax(predictions, axis=1)

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=classes,
    )

    fig, ax = plt.subplots(figsize=(12, 12))
    display.plot(ax=ax, xticks_rotation="vertical", colorbar=False)

    plt.title("Confusion Matrix")
    plt.tight_layout()

    # Sample predictions
    plot_sample_predictions(
        model,
        X_test,
        y_test,
        classes,
        num_samples=10,
    )

    # Display all figures together
    plt.show()


if __name__ == "__main__":
    evaluate_model()
