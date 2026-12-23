import os
import cv2
import numpy as np


def load_MNIST_dataset(dataset, path):
    dataset_dir = os.path.join(path, dataset)
    labels = sorted(os.listdir(dataset_dir))

    X = []
    y = []

    for label in labels:
        label_dir = os.path.join(dataset_dir, label)
        for file in sorted(os.listdir(label_dir)):
            image = cv2.imread(os.path.join(label_dir, file), cv2.IMREAD_UNCHANGED)
            if image is None:
                continue
            X.append(image)
            y.append(label)

    return np.asarray(X), np.asarray(y, dtype=np.uint8)


def create_data_MNIST(path):
    X_train, y_train = load_MNIST_dataset("train", path)
    X_test, y_test = load_MNIST_dataset("test", path)
    return X_train, y_train, X_test, y_test


def scale(X, min_val=-1.0, max_val=1.0):
    X = np.asarray(X, dtype=np.float32)
    return (X / 255.0) * (max_val - min_val) + min_val


def flatten(X):
    X = np.asarray(X)
    return X.reshape((X.shape[0], -1))


def shuffle(X, y):
    X = np.asarray(X)
    y = np.asarray(y)
    idx = np.random.permutation(len(X))
    return X[idx], y[idx]
