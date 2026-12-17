from pathlib import Path

import numpy as np
from tensorflow.keras.models import load_model

MODEL_PATH = Path("models/air_handwriting_cnn.keras")

CLASSES = list("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


def load_prediction_model():
    return load_model(MODEL_PATH)


def predict_image(model, image):
    """
    Predict the letter represented by a preprocessed 28x28 image.

    Expected input:
        image: NumPy array with shape (28, 28) or (28, 28, 1)
               and values normalized between 0 and 1.
    """

    image = np.asarray(image, dtype=np.float32)

    if image.shape == (28, 28):
        image = image[..., np.newaxis]

    if image.shape != (28, 28, 1):
        raise ValueError(
            f"Expected image shape (28, 28) or (28, 28, 1), " f"got {image.shape}"
        )

    image = np.expand_dims(image, axis=0)

    probabilities = model.predict(image, verbose=0)[0]

    predicted_index = int(np.argmax(probabilities))
    predicted_class = CLASSES[predicted_index]
    confidence = float(probabilities[predicted_index])

    return predicted_class, confidence


if __name__ == "__main__":
    model = load_prediction_model()

    print("Model loaded successfully.")
