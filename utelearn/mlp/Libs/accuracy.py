import numpy as np

class Metric:
    def compute(self, y_pred, y_true):
        pass

class ClassificationAccuracy(Metric):
    def compute(self, y_pred, y_true):
        y_pred = np.asarray(y_pred)
        y_true = np.asarray(y_true)

        # Đưa đầu ra 2D (nhị phân hoặc nhiều lớp) về nhãn 1D
        if y_pred.ndim == 2:
            if y_pred.shape[1] == 1:
                y_pred = (y_pred > 0.5).astype(int).ravel()
            else:
                y_pred = np.argmax(y_pred, axis=1)

        if y_true.ndim == 2:
            if y_true.shape[1] == 1:
                y_true = y_true.ravel()
            else:
                y_true = np.argmax(y_true, axis=1)

        return np.mean(y_pred == y_true)

class RegressionAccuracy(Metric):
    def __init__(self, tol=None, rel_tol=0.05):
        self.tol = tol
        self.rel_tol = rel_tol

    def compute(self, y_pred, y_true):
        y_pred = np.asarray(y_pred).ravel()
        y_true = np.asarray(y_true).ravel()
        tol = self.tol if self.tol is not None else self.rel_tol * np.std(y_true)
        return np.mean(np.abs(y_pred - y_true) <= tol)

class R2Score(Metric):
    def compute(self, y_pred, y_true):
        y_pred = np.asarray(y_pred).ravel()
        y_true = np.asarray(y_true).ravel()
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        if ss_tot == 0:
            return 1.0 if ss_res == 0 else 0.0
        return 1.0 - ss_res / ss_tot
