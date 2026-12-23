# Lưu vào file Activation.py
import numpy as np
import loss as loss

class Linear:
    def forward(self, x):
        self.output = x
        return self.output

    def backward(self, grad_out):
        self.dx = grad_out.copy()
        return self.dx


class Sigmoid:
    def forward(self, x):
        x_clip = np.clip(x, -500, 500)
        self.output = 1.0 / (1.0 + np.exp(-x_clip))
        return self.output

    def backward(self, grad_out):
        s = self.output
        self.dx = grad_out * s * (1.0 - s)
        return self.dx


class ReLU:
    def forward(self, x):
        self.x = x
        self.output = np.maximum(0.0, x)
        return self.output

    def backward(self, grad_out):
        self.dx = np.where(self.x > 0, grad_out, 0.0)
        return self.dx


class Softmax:
    def forward(self, x):
        shifted = x - np.max(x, axis=-1, keepdims=True)
        exp_x = np.exp(shifted)
        self.output = exp_x / np.sum(exp_x, axis=-1, keepdims=True)
        return self.output

    def backward(self, grad_out):
        s = self.output
        dot = np.sum(s * grad_out, axis=-1, keepdims=True)
        self.dx = s * (grad_out - dot)
        return self.dx


class Softmax_Loss_CCE:
    def __init__(self):
        self.activation = Softmax()
        self.loss = loss.CategoricalCrossEntropy()

    def forward(self, x, y_true):
        self.output = self.activation.forward(x)
        return self.loss.calculate(self.output, y_true)

    def backward(self, y_pred, y_true):
        y_pred = np.asarray(y_pred, dtype=float)
        y_true = np.asarray(y_true)
        n = len(y_pred)

        # Chuyển nhãn cột (n, 1) hoặc one-hot (2D) về nhãn số nguyên (1D)
        if y_true.ndim == 2:
            if y_true.shape[1] == 1 and y_pred.shape[1] > 1:
                y_true = y_true.ravel()
            else:
                y_true = np.argmax(y_true, axis=1)

        if not np.issubdtype(y_true.dtype, np.integer):
            y_true = y_true.astype(int)

        # Đạo hàm gộp Softmax + Cross-Entropy: (y_pred - y_true) / n
        self.dx = y_pred.copy()
        self.dx[np.arange(n), y_true] -= 1
        self.dx = self.dx / n
        return self.dx
