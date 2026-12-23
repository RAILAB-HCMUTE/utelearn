import numpy as np
from utelearn import knn

print("--- Testing KNN Regression ---")
# Generate small sample training data for regression
X_train_reg = np.random.rand(50, 1)
y_train_reg = 4 * X_train_reg**2 + 3 * X_train_reg + 2
X_test_reg = np.linspace(0, 1, 5).reshape(-1, 1)

# Run regression
reg_preds = knn.knn_regression(X_train_reg, y_train_reg, X_test_reg, k=3)
print("Regression Predictions:", reg_preds)

print("\n--- Testing KNN Classification ---")
# Generate small sample training data for classification (3 classes)
X_train_clf = np.random.rand(50, 2)
y_train_clf = np.random.randint(0, 3, size=50)
X_test_clf = np.random.rand(5, 2)

# Run classification
clf_preds = knn.knn_classify(X_train_clf, y_train_clf, X_test_clf, k=3, n_classes=3)
print("Classification Predictions:", clf_preds)