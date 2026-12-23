import math
import pickle
import sys
import numpy as np
from activation import Softmax, Softmax_Loss_CCE
from loss import CategoricalCrossEntropy


class Model:
    def __init__(self, layers=None):
        self.layers = layers if layers is not None else []

    def add(self, layer):
        self.layers.append(layer)

    def compile(self, loss, optimizer, metric=None):
        self.loss = loss
        self.optimizer = optimizer
        self.metric = metric

        # Lấy các tầng có trọng số W và bias b
        self.trainable_layers = []
        for layer in self.layers:
            if hasattr(layer, 'W') and hasattr(layer, 'b'):
                self.trainable_layers.append(layer)

        self.use_softmax_loss = isinstance(loss, Softmax_Loss_CCE)
        if self.use_softmax_loss and isinstance(self.layers[-1], Softmax):
            raise ValueError("Đã dùng Softmax_Loss_CCE thì bỏ tầng Softmax ở cuối")

        # Gộp Softmax + Cross-Entropy khi tính đạo hàm cho gọn và ổn định
        if isinstance(self.layers[-1], Softmax) and isinstance(loss, CategoricalCrossEntropy):
            self.softmax_cce = Softmax_Loss_CCE()
        else:
            self.softmax_cce = None

    def reg_loss(self):
        total = 0.0
        for layer in self.trainable_layers:
            if hasattr(layer, 'reg_loss'):
                total += layer.reg_loss()
        return total

    def forward(self, X, training=True):
        out = np.asarray(X)
        for layer in self.layers:
            if hasattr(layer, 'keep_prob'):  # tầng Dropout
                out = layer.forward(out, training=training)
            else:
                out = layer.forward(out)
        return out

    def backward(self, out, y):
        if self.softmax_cce is not None:
            grad = self.softmax_cce.backward(out, y)
            for layer in reversed(self.layers[:-1]):
                grad = layer.backward(grad)
        elif self.use_softmax_loss:
            probs = self.loss.activation.forward(out)
            grad = self.loss.backward(probs, y)
            for layer in reversed(self.layers):
                grad = layer.backward(grad)
        else:
            grad = self.loss.backward(out, y)
            for layer in reversed(self.layers):
                grad = layer.backward(grad)

    def predict(self, X, batch_size=None):
        X = np.asarray(X)
        if batch_size is None:
            out = self.forward(X, training=False)
            return self.loss.activation.forward(out) if self.use_softmax_loss else out

        all_preds = []
        for start in range(0, len(X), batch_size):
            out = self.forward(X[start:start + batch_size], training=False)
            if self.use_softmax_loss:
                out = self.loss.activation.forward(out)
            all_preds.append(out)
        return np.concatenate(all_preds, axis=0)

    def evaluate(self, X, y, batch_size=None):
        X = np.asarray(X)
        y = np.asarray(y)
        n = len(X)
        step_size = batch_size if batch_size is not None else n

        total_loss = 0.0
        all_preds = []

        for start in range(0, n, step_size):
            batch_X = X[start:start + step_size]
            batch_y = y[start:start + step_size]

            out = self.forward(batch_X, training=False)
            if self.use_softmax_loss:
                loss_val = self.loss.forward(out, batch_y)
                preds = self.loss.output
            else:
                loss_val = self.loss.calculate(out, batch_y)
                preds = out

            total_loss += loss_val * len(batch_X)
            all_preds.append(preds)

        mean_loss = float(total_loss / n)
        if self.metric is not None:
            score = self.metric.compute(np.concatenate(all_preds, axis=0), y)
        else:
            score = None
        return mean_loss, score

    def fit(self, X, y, val_data=None, epochs=1, batch_size=None, shuffle=True, log_every=1):
        X = np.asarray(X)
        y = np.asarray(y)
        n = len(X)
        step_size = batch_size if batch_size is not None else n
        n_steps = math.ceil(n / step_size)

        if val_data is not None:
            X_val, y_val = val_data if isinstance(val_data, tuple) else (val_data.P, val_data.L)

        for epoch in range(1, epochs + 1):
            # Xáo trộn dữ liệu mỗi epoch khi huấn luyện theo mini-batch
            if batch_size is not None and shuffle:
                idx = np.random.permutation(n)
                X_epoch, y_epoch = X[idx], y[idx]
            else:
                X_epoch, y_epoch = X, y

            total_data_loss = 0.0
            all_preds = []
            show_log = bool(log_every and epoch % log_every == 0)

            for step, start in enumerate(range(0, n, step_size), 1):
                batch_X = X_epoch[start:start + step_size]
                batch_y = y_epoch[start:start + step_size]

                out = self.forward(batch_X, training=True)

                if self.use_softmax_loss:
                    data_loss = self.loss.forward(out, batch_y)
                    preds = self.loss.output
                else:
                    data_loss = self.loss.calculate(out, batch_y)
                    preds = out

                total_data_loss += data_loss * len(batch_X)
                all_preds.append(preds)

                self.backward(out, batch_y)

                for layer in self.trainable_layers:
                    self.optimizer.update(layer)
                if hasattr(self.optimizer, 'next_step'):
                    self.optimizer.next_step()

                # Hiển thị thanh tiến trình khi huấn luyện theo batch
                if show_log and batch_size is not None:
                    lr = getattr(self.optimizer, 'current_lr', self.optimizer.learning_rate)
                    done = int(step / n_steps * 20)
                    bar = "[" + "=" * done + " " * (20 - done) + "]"
                    print(f"\rEpoch {epoch}/{epochs} {bar} - step {step}/{n_steps} - lr: {lr:.5f}", end="")
                    sys.stdout.flush()

            if show_log:
                epoch_loss = total_data_loss / n + self.reg_loss()
                epoch_score = (
                    self.metric.compute(np.concatenate(all_preds, axis=0), y_epoch)
                    if self.metric is not None else None
                )
                lr = getattr(self.optimizer, 'current_lr', self.optimizer.learning_rate)

                prefix = f"\rEpoch {epoch}/{epochs} [====================]" if batch_size is not None else f"Epoch {epoch}/{epochs}"
                msg = f"{prefix} | loss: {epoch_loss:.4f}"
                if epoch_score is not None:
                    msg += f" | score: {epoch_score:.4f}"

                if val_data is not None:
                    val_loss, val_score = self.evaluate(X_val, y_val, batch_size=batch_size)
                    msg += f" | val_loss: {val_loss:.4f}"
                    if val_score is not None:
                        msg += f" | val_score: {val_score:.4f}"

                print(f"{msg} | lr: {lr:.5f}")

    def save_parameters(self, path):
        params = {}
        for i, layer in enumerate(self.trainable_layers):
            params[f'W_{i}'] = layer.W
            params[f'b_{i}'] = layer.b
        np.savez(path, **params)

    def load_parameters(self, path):
        with np.load(path) as data:
            if len(data.files) != 2 * len(self.trainable_layers):
                raise ValueError("Số tầng trong file không khớp")
            for i, layer in enumerate(self.trainable_layers):
                W, b = data[f'W_{i}'], data[f'b_{i}']
                if W.shape != layer.W.shape or b.shape != layer.b.shape:
                    raise ValueError(f"Kích thước tầng {i} không khớp")
                layer.W = W.copy()
                layer.b = b.copy()

    def save_model(self, path):
        with open(path, 'wb') as f:
            pickle.dump(self, f)

    @staticmethod
    def load_model(path):
        with open(path, 'rb') as f:
            return pickle.load(f)
