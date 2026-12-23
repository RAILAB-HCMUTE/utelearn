"""
Multi-Class Support Vector Machine (SVM) Benchmark & Pedagogical Demonstration.
Part of the UTE-Learn Educational Machine Learning Library (HCMUTE).
"""

# Cập nhật đường dẫn import: 
# Lớp tạo dữ liệu nằm trong thư mục points
from utelearn.points.points import Spiral, Circle, Zone, Line 
# Lớp thuật toán SVM nằm trong thư mục svm
from utelearn.svm.svm import MultiClassSVM

# =====================================================================
# Configuration & Benchmark Presets
# =====================================================================
# Select benchmark dataset: "spiral" | "circle" | "zone" | "line"
DATASET_TYPE = "spiral"

# Dataset generation settings
N_POINTS_PER_CLASS = 1000  # Samples per class (Total N = N_POINTS_PER_CLASS * N_CLASSES)
N_CLASSES = 3              # Number of target classes
N_DIMENSIONS = 2           # 2D feature space

# Recommended hyperparameters per geometry (gamma: RBF spread, C: margin penalty)
BENCHMARK_PRESETS = {
    "spiral": {"generator": Spiral, "gamma": 25.0, "C": 10.0, "max_iter": 120},
    "circle": {"generator": Circle, "gamma": 1.5,  "C": 10.0, "max_iter": 100},
    "zone":   {"generator": Zone,   "gamma": 2.0,  "C": 10.0, "max_iter": 100},
    "line":   {"generator": Line,   "gamma": 0.08, "C": 10.0, "max_iter": 100},
}


# =====================================================================
# Main Execution Pipeline
# =====================================================================
if __name__ == "__main__":
    # 1. Resolve dataset configuration
    if DATASET_TYPE not in BENCHMARK_PRESETS:
        raise ValueError(f"Unknown DATASET_TYPE '{DATASET_TYPE}'. Choose from: {list(BENCHMARK_PRESETS.keys())}")

    cfg = BENCHMARK_PRESETS[DATASET_TYPE]
    DataGenerator = cfg["generator"]
    gamma, C, max_iter = cfg["gamma"], cfg["C"], cfg["max_iter"]

    # 2. Generate benchmark data
    total_samples = N_POINTS_PER_CLASS * N_CLASSES
    print(f"Generating 3-class '{DATASET_TYPE.upper()}' dataset ({total_samples} samples)...")
    data = DataGenerator(n_points=N_POINTS_PER_CLASS, n_classes=N_CLASSES, n_dimensions=N_DIMENSIONS)
    X, y = data.P, data.L

    # 3. Visualize raw training data (Figure 1)
    clf = MultiClassSVM(C=C, gamma=gamma, max_iter=max_iter)
    clf.plot_raw_data(X, y, title=f"Figure 1: Initial Training Data ('{DATASET_TYPE.upper()}')")

    # 4. Train multi-class SVM (One-vs-Rest)
    clf.fit(X, y)

    # 5. Evaluate classification accuracy
    acc = clf.score(X, y) * 100
    print(f"=== OVERALL ACCURACY [{DATASET_TYPE.upper()}]: {acc:.2f}% ===")

    # 6. Visualize decision boundaries & support vectors (Figure 2)
    clf.plot_ovr_boundary(X, y)