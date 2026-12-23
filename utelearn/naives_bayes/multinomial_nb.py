"""
Multinomial Naive Bayes (MNB) Library
==============================================================
Implemented purely with NumPy and explicit formulas for educational transparency:

Core intuition of Multinomial Naive Bayes:
    Designed for discrete count data (e.g., word counts in text classification).
    Uses Laplace smoothing (alpha) to handle zero-frequency features.

          P(x_i | C) = (count(x_i, C) + alpha) / (sum(count(x, C)) + alpha * n_features)
          log P(C | X) = log P(C) + sum( x_i * log P(x_i | C) )
"""

import numpy as np


class MultinomialNB:
    """Multinomial Naive Bayes classifier implemented from scratch using NumPy."""
    def __init__(self, alpha=1.0):
        self.alpha = alpha
        self.feature_log_probs = {}
        self.priors = {}
        self.classes = None

    def fit(self, X_train, y_train):
        X_train = np.asarray(X_train, dtype=float)
        y_train = np.asarray(y_train).ravel()
        self.classes = np.unique(y_train)
        n_features = X_train.shape[1]

        for c in self.classes:
            X_c = X_train[y_train == c]
            # Tổng số lần xuất hiện của các từ/đặc trưng trong lớp c
            word_counts = np.sum(X_c, axis=0)
            total_count = np.sum(word_counts)

            # Laplace smoothing
            smoothed_counts = word_counts + self.alpha
            smoothed_total = total_count + self.alpha * n_features

            # Log probability của từng đặc trưng trong lớp c
            self.feature_log_probs[c] = np.log(smoothed_counts / smoothed_total)
            # Prior probability của lớp c
            self.priors[c] = X_c.shape[0] / X_train.shape[0]

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        probs = []

        for c in self.classes:
            # log P(C) + X dot log P(X | C)
            prob = np.log(self.priors[c]) + np.dot(X, self.feature_log_probs[c])
            probs.append(prob)

        best_idx = np.argmax(probs, axis=0)
        return np.array([self.classes[i] for i in best_idx])
