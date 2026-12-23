"""
Gaussian Naive Bayes (GNB) Library
==============================================================
Implemented purely with NumPy and explicit formulas for educational transparency:

Core intuition of Naive Bayes:
    For a new data point X, calculate the posterior "belief" for each class C,
    then choose the class with the highest probability:

        P(C | X)  ~  P(C) * P(x_1 | C) * P(x_2 | C) * ... * P(x_d | C)

    - P(C)       : Prior probability = (number of samples in class C) / (total samples)
    - P(x_i | C) : Likelihood of feature x_i given class C, modeled as a Gaussian (Normal) distribution:

          P(x_i | C) = (1 / sqrt(2 * pi * var)) * exp( -(x_i - mean)^2 / (2 * var) )

    - "Naive" assumption: Features are assumed conditionally independent, allowing direct multiplication.
    - Multiplying many small probabilities causes numerical underflow to 0. Taking the logarithm
      converts multiplication into numerically stable addition:

          log P(C | X)  ~  log P(C) + log P(x_1 | C) + ... + log P(x_d | C)

Usage:
    from upgrade import nvb_upgrade as nvb
    means, vars, priors = nvb.train_naive_bayes(X_train, y_train)
    y_pred = nvb.predict_naive_bayes(X_test, means, vars, priors)
"""

import numpy as np


def gaussian_pdf(x, mean, var):
    """
    Gaussian probability density function (PDF):
        f(x) = (1 / sqrt(2 * pi * var)) * exp( -(x - mean)^2 / (2 * var) )

    Parameters
    ----------
    x : float or ndarray
        Feature value(s).
    mean : float or ndarray
        Mean of the feature within the given class.
    var : float or ndarray
        Variance of the feature within the given class (must be > 0).

    Returns
    -------
    pdf : float or ndarray
        Calculated probability density value(s).
    """
    return (1.0 / np.sqrt(2.0 * np.pi * var)) * np.exp(-((x - mean) ** 2) / (2.0 * var))


def log_gaussian_pdf(x, mean, var):
    """
    Direct logarithm of the Gaussian PDF (computed without exp to avoid underflow):

        log f(x) = -0.5 * log(2 * pi * var) - (x - mean)^2 / (2 * var)

    Mathematically identical to log(gaussian_pdf(x, mean, var)), but numerically stable.
    """
    return -0.5 * np.log(2.0 * np.pi * var) - ((x - mean) ** 2) / (2.0 * var)


def train_naive_bayes(X_train, y_train):
    """
    Train Naive Bayes by computing mean, variance per feature, and prior probability per class.

    Parameters
    ----------
    X_train : array-like of shape (N, d)
        Training feature matrix.
    y_train : array-like of shape (N,)
        Class labels for each training sample.

    Returns
    -------
    means : dict
        Mapping from class label c to mean vector of shape (d,).
    vars : dict
        Mapping from class label c to variance vector of shape (d,).
    priors : dict
        Mapping from class label c to prior probability scalar P(C = c).
    """
    X_train = np.asarray(X_train, dtype=float)
    y_train = np.asarray(y_train).ravel()
    if len(X_train) != len(y_train):
        raise ValueError("X_train and y_train must contain the same number of samples.")

    classes = np.unique(y_train)
    means = {}
    vars = {}
    priors = {}

    for c in classes:
        # Step 1: Filter training samples belonging to class c
        X_c = X_train[y_train == c]

        # Step 2: Compute mean and variance for each feature in class c
        means[c] = np.mean(X_c, axis=0)
        vars[c] = np.var(X_c, axis=0)
        if np.any(vars[c] == 0):
            # Constant feature within class => variance is 0, add small epsilon to prevent division by zero
            vars[c] = vars[c] + 1e-9

        # Step 3: Compute class prior probability P(C = c) = N_c / N
        priors[c] = X_c.shape[0] / X_train.shape[0]

    return means, vars, priors


def predict_naive_bayes(X, means, vars, priors):
    """
    Predict class labels for each sample in X using log posterior probabilities.

    Parameters
    ----------
    X : array-like of shape (M, d)
        Query samples to classify.
    means, vars, priors : dict
        Trained parameters obtained from train_naive_bayes.

    Returns
    -------
    predictions : ndarray of shape (M,)
        Predicted class labels.
    """
    X = np.asarray(X, dtype=float)
    classes = list(means.keys())
    if X.shape[1] != len(means[classes[0]]):
        raise ValueError("X must have the same number of features as the training data.")

    probs = []  # probs[k] = log-probability of class classes[k] for all query samples

    for c in classes:
        # Step 1: Initialize with log prior probability log(P(C = c))
        prob = np.log(priors[c])

        # Step 2: Add log-likelihood for each independent feature i
        for i in range(X.shape[1]):
            prob += log_gaussian_pdf(X[:, i], means[c][i], vars[c][i])

        probs.append(prob)

    # Step 3: Select the class with the highest log-posterior probability for each sample
    best = np.argmax(probs, axis=0)              # Index of winning class in `classes` list
    return np.array([classes[k] for k in best])    # Map index back to true class label


def generate_synthetic_data(n_points, n_classes, n_features):
    """
    Generate synthetic data: each class is a multivariate normal Gaussian cluster with identity covariance.

    Parameters
    ----------
    n_points : int
        Number of points per class.
    n_classes : int
        Number of classes.
    n_features : int
        Number of dimensions (features).

    Returns
    -------
    X : ndarray of shape (n_points * n_classes, n_features)
        Generated feature matrix.
    y : ndarray of shape (n_points * n_classes,)
        Generated label vector.
    """
    means = np.random.uniform(-10, 10, (n_classes, n_features))
    covs = np.array([np.eye(n_features) for _ in range(n_classes)])

    points = []
    labels = []
    for i in range(n_classes):
        class_points = np.random.multivariate_normal(means[i], covs[i], n_points)
        points.append(class_points)
        labels.append(np.full(n_points, i))

    return np.vstack(points), np.hstack(labels)
