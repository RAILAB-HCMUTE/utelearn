import numpy as np
import matplotlib.pyplot as plt
from utelearn.points import points as point
from utelearn import random_forest as rf

# -------------------- Generate Data ------------------------
n_generated_points = 1000
n_classes = 3
dimension = 2
N_total = n_generated_points * n_classes
Generated_Data = point.Spiral(n_generated_points, n_classes, dimension)
X_train = np.array(Generated_Data.P)
y_train = np.array(Generated_Data.L).astype(int)

Generated_Data_test = point.Spiral(100, n_classes, dimension)
X_test = np.array(Generated_Data_test.P)
y_test = np.array(Generated_Data_test.L).astype(int)

# -------------------- Train Random Forest -------------------
n_trees = 10
max_depth = 12
max_features = 2  # Random subspace

print("Building Forest ...")
forest = rf.train_random_forest(X_train, y_train, n_trees=n_trees, max_depth=max_depth, max_features=max_features)

#################### Result with training data ####################
y_pred_train = rf.predict_forest(X_train, forest)
train_accuracy = np.mean(y_pred_train == y_train)
print(f'Random Forest Accuracy for Training data: {train_accuracy * 100:.2f}%')

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
rf.Visualize(X_train, y_train, forest, boundary=False)
plt.title("Training Data") 

plt.subplot(1, 2, 2)
rf.Visualize(X_train, y_pred_train, forest, boundary=True)
plt.title("Prediction on Training Data")
plt.tight_layout()
plt.show()

#################### Result with test data #####################
y_pred_test = rf.predict_forest(X_test, forest)
test_accuracy = np.mean(y_pred_test == y_test)
print(f'Random Forest Accuracy for Test data: {test_accuracy * 100:.2f}%')

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
rf.Visualize(X_test, y_test, forest, boundary=False)
plt.title("Test Data") 

plt.subplot(1, 2, 2)
rf.Visualize(X_test, y_pred_test, forest, boundary=True)
plt.title("Prediction on Test Data") 
plt.tight_layout()
plt.show()

#################### Save Model #############################
filename = "RF_model.pkl"
rf.save_model(forest, filename)