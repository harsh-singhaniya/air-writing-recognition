import matplotlib.pyplot as plt
import numpy as np


def plot_training_history(history):
    # Accuracy
    plt.figure(figsize=(8, 5))

    plt.plot(history.history["accuracy"], label="Training Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")

    plt.title("Training and Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)
    plt.show()

    # Loss
    plt.figure(figsize=(8, 5))

    plt.plot(history.history["loss"], label="Training Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")

    plt.title("Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)


def plot_sample_predictions(model, X_test, y_test, classes, num_samples=10):
    predictions = model.predict(X_test[:num_samples], verbose=0)
    predicted_labels = np.argmax(predictions, axis=1)

    fig, axes = plt.subplots(2, 5, figsize=(12, 5))
    axes = axes.flatten()

    for index, ax in enumerate(axes):
        image = X_test[index].squeeze()

        ax.imshow(image, cmap="gray")
        ax.set_title(
            f"Actual: {classes[y_test[index]]}\n"
            f"Predicted: {classes[predicted_labels[index]]}"
        )
        ax.axis("off")

    plt.tight_layout()
