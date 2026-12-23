import numpy as np
import matplotlib.pyplot as plt
from utelearn import points as point
from utelearn import random_forest as rf

# -------------------- Generate Test Data ------------------------
n_generated_points = 3000
n_classes = 3
dimension = 2
N_total = n_generated_points * n_classes

Generated_Data_test = point.Spiral(n_generated_points, n_classes, dimension)
X_test = np.array(Generated_Data_test.P)
y_test = np.array(Generated_Data_test.L).astype(int)

# -------------------- Load Model -------------------------------
print("Loading Forest ...")
filename = "RF_model.pkl"
forest = rf.load_model(filename)

# -------------------- Result with test data --------------------
y_pred = rf.predict_forest(X_test, forest)
accuracy = np.mean(y_pred == y_test)
print(f'Random Forest Accuracy for Test data: {accuracy * 100:.2f}%')

plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
plt.title("Test Data")
rf.Visualize(X_test, y_test, forest, boundary=False)

plt.subplot(1, 2, 2)
plt.title("Prediction on Test Data")
rf.Visualize(X_test, y_pred, forest, boundary=True)

plt.tight_layout()
plt.show()