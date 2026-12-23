import numpy as np

class Loss:
    def calculate(self, y_pred, y_true):
        losses = self.forward(y_pred, y_true)
        return np.mean(losses)

class CategoricalCrossEntropy(Loss):
    def forward(self, y_pred, y_true):
        y_pred = np.asarray(y_pred)
        y_true = np.asarray(y_true)
        n = len(y_pred)

        # Đưa nhãn cột (n, 1) về 1D để tránh hiểu nhầm là one-hot
        if y_true.ndim == 2 and y_true.shape[1] == 1 and y_pred.shape[1] > 1:
            y_true = y_true.ravel()

        # Lấy xác suất ở đúng lớp của nhãn
        if y_true.ndim == 1:  # nhãn số nguyên (1D)
            if not np.issubdtype(y_true.dtype, np.integer):
                y_true = y_true.astype(int)
            p = y_pred[np.arange(n), y_true]
        else:  # nhãn one-hot (2D)
            p = np.sum(y_pred * y_true, axis=1)

        # Chặn biên để tránh log(0)
        p = np.clip(p, 1e-7, 1 - 1e-7)
        return -np.log(p)

    def backward(self, y_pred, y_true):
        y_pred = np.asarray(y_pred)
        y_true = np.asarray(y_true)
        n = len(y_pred)
        n_classes = y_pred.shape[1]

        if y_true.ndim == 2 and y_true.shape[1] == 1 and n_classes > 1:
            y_true = y_true.ravel()

        # Chuyển nhãn số nguyên (1D) sang one-hot (2D)
        if y_true.ndim == 1:
            if not np.issubdtype(y_true.dtype, np.integer):
                y_true = y_true.astype(int)
            y_true = np.eye(n_classes)[y_true]

        # Chặn biên để tránh chia cho 0
        y_pred = np.clip(y_pred, 1e-7, 1 - 1e-7)
        # Tính đạo hàm chuẩn hóa theo số mẫu
        self.dx = (-y_true / y_pred) / n
        return self.dx

class MeanSquaredError(Loss):
    def forward(self, y_pred, y_true):
        y_pred = np.asarray(y_pred)
        y_true = np.asarray(y_true)
        if y_pred.shape != y_true.shape:
            raise ValueError(f"Kích thước không khớp: y_pred {y_pred.shape} != y_true {y_true.shape}")

        diff_sq = (y_pred - y_true) ** 2
        # Tính sai số bình phương trung bình trên từng mẫu (hỗ trợ cả 1D và 2D)
        if y_pred.ndim == 1:
            return diff_sq
        return np.mean(diff_sq, axis=-1)

    def backward(self, y_pred, y_true):
        y_pred = np.asarray(y_pred)
        y_true = np.asarray(y_true)
        if y_pred.shape != y_true.shape:
            raise ValueError(f"Kích thước không khớp: y_pred {y_pred.shape} != y_true {y_true.shape}")

        n = len(y_pred)
        n_outputs = 1 if y_pred.ndim == 1 else y_pred.shape[-1]

        # Tính đạo hàm chuẩn hóa theo số mẫu và số ngõ ra
        self.dx = (2 * (y_pred - y_true) / n_outputs) / n
        return self.dx
