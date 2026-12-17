from src.data_loader import load_dataset
from src.data_split import split_data
from src.preprocessing import preprocess_data


def prepare_data():
    X, y, classes = load_dataset()
    X = preprocess_data(X)
    X_train, X_test, y_train, y_test = split_data(X, y)
    return X_train, X_test, y_train, y_test, classes


if __name__ == "__main__":
    X_train, X_test, y_train, y_test, classes = prepare_data()

    print("Classes:", classes)
    print("X_train shape:", X_train.shape)
    print("X_test shape:", X_test.shape)
    print("y_train shape:", y_train.shape)
    print("y_test shape:", y_test.shape)
    print("Data type:", X_train.dtype)
    print("Minimum value:", X_train.min())
    print("Maximum value:", X_train.max())
