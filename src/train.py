from pathlib import Path

from tensorflow.keras.callbacks import EarlyStopping

from .compile_model import compile_model
from .prepare_data import prepare_data
from .visualization import plot_training_history


def train_model():
    X_train, X_test, y_train, y_test, classes = prepare_data()

    model = compile_model()

    early_stop = EarlyStopping(
        monitor="val_loss",
        patience=5,
        restore_best_weights=True,
    )

    history = model.fit(
        X_train,
        y_train,
        epochs=30,
        batch_size=32,
        validation_split=0.2,
        callbacks=[early_stop],
    )

    return model, history, X_test, y_test, classes


if __name__ == "__main__":
    model, history, X_test, y_test, classes = train_model()

    test_loss, test_accuracy = model.evaluate(X_test, y_test)

    print("Test loss:", test_loss)
    print("Test accuracy:", test_accuracy)
    plot_training_history(history)

    model_path = Path("models/air_handwriting_cnn.keras")
    model.save(model_path)
    print(f"Model saved to: {model_path}")
