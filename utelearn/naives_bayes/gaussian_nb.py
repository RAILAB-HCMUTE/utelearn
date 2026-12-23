"""
Gaussian Naive Bayes (GNB) Library
==============================================================
Implemented purely with NumPy and explicit formulas for educational transparency:

Core intuition of Gaussian Naive Bayes:
    For a continuous feature vector X, calculate the posterior probability for each class C,
    then choose the class with the highest probability using log-probabilities for numerical stability:

          log P(C | X)  ~  log P(C) + sum( log P(x_i | C) )

    - P(C)       : Prior probability = (number of samples in class C) / (total samples)
    - P(x_i | C) : Likelihood of continuous feature x_i given class C, modeled as a Gaussian distribution:

          log f(x_i) = -0.5 * log(2 * pi * var) - (x_i - mean)^2 / (2 * var)
"""

import numpy as np


def log_gaussian_pdf(x, mean, var):
    """Compute log of Gaussian Probability Density Function for numerical stability."""
    return -0.5 * np.log(2.0 * np.pi * var) - ((x - mean) ** 2) / (2.0 * var)


class GaussianNB:
    """Gaussian Naive Bayes classifier implemented from scratch using NumPy."""
    def __init__(self):
        self.means = {}
        self.vars = {}
        self.priors = {}
        self.classes = None

    def fit(self, X_train, y_train):
        X_train = np.asarray(X_train, dtype=float)
        y_train = np.asarray(y_train).ravel()
        self.classes = np.unique(y_train)

        for c in self.classes:
            X_c = X_train[y_train == c]
            self.means[c] = np.mean(X_c, axis=0)
            self.vars[c] = np.var(X_c, axis=0) + 1e-9  # Add epsilon to prevent division by zero
            self.priors[c] = X_c.shape[0] / X_train.shape[0]

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        probs = []

        for c in self.classes:
            prob = np.log(self.priors[c])
            for i in range(X.shape[1]):
                prob += log_gaussian_pdf(X[:, i], self.means[c][i], self.vars[c][i])
            probs.append(prob)

        best_idx = np.argmax(probs, axis=0)
        return np.array([self.classes[i] for i in best_idx])
