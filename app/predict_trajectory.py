import numpy as np

from app.predict import load_prediction_model, predict_image


def main():
    image = np.load("artifacts/trajectory.npy")
    model = load_prediction_model()
    predicted_label, confidence = predict_image(model, image)
    print(f"Predicted letter: {predicted_label}")
    print(f"Confidence: {confidence:.2%}")


if __name__ == "__main__":
    main()
