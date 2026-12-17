from src.data_loader import load_dataset
from src.preprocessing import preprocess_data

from .predict import load_prediction_model, predict_image


def main():
    X, y, classes = load_dataset()

    # Preprocess the dataset using our existing pipeline
    X = preprocess_data(X)

    model = load_prediction_model()

    # Test the first sample
    image = X[0]
    actual_label = classes[y[0]]

    predicted_label, confidence = predict_image(model, image)

    print("Actual label:", actual_label)
    print("Predicted label:", predicted_label)
    print(f"Confidence: {confidence:.2%}")


if __name__ == "__main__":
    main()
