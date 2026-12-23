"""
K-Nearest Neighbors (KNN) Library
==============================================================
Implemented purely with NumPy and explicit loops for educational transparency:

Core intuition of KNN:
    To predict an unknown query point, examine the K closest samples in the
    training dataset:
      - Classification: Neighbors VOTE, the class with the most votes wins.
      - Regression    : Compute the AVERAGE target value among neighbors.

Usage:
    from upgrade import knn_upgrade as knn
    y_pred = knn.knn_classify(X_train, y_train, X_test, k=5)
    y_pred = knn.knn_regression(X_train, y_train, X_test, k=5)
"""

import numpy as np


def euclidean_distance(x1, x2):
    """
    Compute Euclidean distance between two points:
        d = sqrt( (x1_0 - x2_0)^2 + (x1_1 - x2_1)^2 + ... )

    Parameters
    ----------
    x1, x2 : array-like
        Coordinate vectors of the same dimension (feature count).

    Returns
    -------
    dist : float
        Non-negative Euclidean distance.
    """
    return np.sqrt(np.sum((x1 - x2) ** 2))


def find_k_nearest(point_considered, X_train, k):
    """
    Find indices of the K training samples closest to `point_considered`.

    Step-by-step procedure:
      Step 1: Compute distance from the query point to EACH training sample j.
      Step 2: Iterate K times, each time finding the minimum distance among
              samples NOT YET selected, then flag the selected index.

    Returns
    -------
    index : ndarray of shape (k,)
        Indices of the K nearest neighbors, ordered from closest to farthest.
    """
    N_total = len(X_train)

    # Step 1: Measure distance to each training point j
    distance = np.zeros(N_total)
    for j in range(N_total):
        distance[j] = euclidean_distance(point_considered, X_train[j])

    # Step 2: Select K smallest distance points
    index = np.zeros(k, dtype=int)         # Array to store indices of K neighbors
    already_picked = np.zeros(N_total)     # 0 = unselected, 1 = selected

    for step in range(k):
        min_val = float("inf")             # Initialize with infinity
        min_idx = -1
        for j in range(N_total):
            # Inspect only unselected points smaller than current minimum
            if distance[j] < min_val and already_picked[j] == 0:
                min_val = distance[j]
                min_idx = j
        already_picked[min_idx] = 1        # Flag point so it won't be picked again
        index[step] = min_idx

    return index


def _check_input(X_train, y_train, X_test, k):
    """Convert inputs to NumPy arrays and validate dimensions early."""
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train).ravel()          # Flatten (n, 1) -> (n,)
    X_test = np.asarray(X_test, dtype=float)

    if k <= 0:
        raise ValueError(f"`k` must be a positive integer, got: {k}")
    if len(X_train) < k:
        raise ValueError(f"Number of training samples ({len(X_train)}) must be >= k ({k})")
    if len(X_train) != len(y_train):
        raise ValueError("X_train and y_train must have the same number of samples")
    if X_train.shape[1] != X_test.shape[1]:
        raise ValueError("X_train and X_test must have the same number of features")
    return X_train, y_train, X_test


def knn_regression(X_train, y_train, X_test, k=10):
    """
    K-Nearest Neighbors for continuous target prediction (Regression).

    Parameters
    ----------
    X_train : array-like of shape (N, d)
        Training feature matrix.
    y_train : array-like of shape (N,) or (N, 1)
        Target continuous values.
    X_test : array-like of shape (M, d)
        Query samples to predict.
    k : int, default=10
        Number of nearest neighbors to consider.

    Returns
    -------
    predictions : ndarray of shape (M,)
        Predicted target values (mean of K nearest neighbors).
    """
    X_train, y_train, X_test = _check_input(X_train, y_train, X_test, k)
    y_train = y_train.astype(float)
    predictions = []

    for i in range(len(X_test)):
        # Step 1: Extract the i-th query point
        point_considered = X_test[i]

        # Step 2: Find K closest neighbors (measure distance + pick minimums)
        index = find_k_nearest(point_considered, X_train, k)

        # Step 3: Retrieve target values of the K neighbors
        neighbors_values = y_train[index]

        # Step 4: Prediction = arithmetic mean of neighbor values
        predictions.append(np.mean(neighbors_values))

    return np.array(predictions)


def knn_classify(X_train, y_train, X_test, k=5, n_classes=None):
    """
    K-Nearest Neighbors for discrete category prediction (Classification).

    Parameters
    ----------
    X_train : array-like of shape (N, d)
        Training feature matrix.
    y_train : array-like of shape (N,)
        Class labels (integers 0, 1, ..., n_classes-1).
    X_test : array-like of shape (M, d)
        Query samples to classify.
    k : int, default=5
        Number of nearest neighbors.
    n_classes : int or None, default=None
        Total number of classes. Inferred from unique values in y_train if None.

    Returns
    -------
    predictions : ndarray of shape (M,)
        Predicted class labels.
    """
    X_train, y_train, X_test = _check_input(X_train, y_train, X_test, k)
    y_train = y_train.astype(int)

    if n_classes is None:
        n_classes = len(np.unique(y_train))

    predictions = []

    for i in range(len(X_test)):
        # Step 1: Extract the i-th query point
        point_considered = X_test[i]

        # Step 2: Find K closest neighbors (measure distance + pick minimums)
        index = find_k_nearest(point_considered, X_train, k)

        # Step 3: Retrieve class labels of the K neighbors
        class_KNN = y_train[index]

        # Step 4: Count votes for each candidate class t
        point_class_NNN = np.zeros(n_classes)
        for t in range(n_classes):
            count = 0
            for step in range(k):
                if class_KNN[step] == t:
                    count += 1
            point_class_NNN[t] = count

        # Step 5: Majority voting: class with the most votes wins
        class_of_point_considered = np.argmax(point_class_NNN)
        predictions.append(class_of_point_considered)

    return np.array(predictions)
