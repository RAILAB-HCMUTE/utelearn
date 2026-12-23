"""
Support Vector Machine (SVM) Module with Radial Basis Function (RBF) Kernel.
Part of the UTE-Learn Educational Machine Learning Library.
Provides explicit, pedagogical implementations of Dual Quadratic Optimization,
Momentum-Accelerated Projected Gradient Ascent, and KKT Karush-Kuhn-Tucker Conditions.
"""

import time
import numpy as np 
import matplotlib.pyplot as plt 


class SVM:
    """
    Support Vector Machine classifier using the Radial Basis Function (RBF) Kernel.

    Attributes
    ----------
    loss_history : list of float
        Tracks the Dual Objective function values across optimization iterations.
    """

    def __init__(self):
        self.loss_history = []

    def rbf_kernel(self, X1, X2, gamma=1.0): 
        """
        Compute the Radial Basis Function (Gaussian) Kernel matrix between two sets of vectors.

        K(x_i, x_j) = exp(-gamma * ||x_i - x_j||^2)

        Parameters
        ----------
        X1 : ndarray of shape (n_samples_1, n_features)
            First input dataset.
        X2 : ndarray of shape (n_samples_2, n_features)
            Second input dataset.
        gamma : float, default=1.0
            Kernel coefficient controlling the spread of the Gaussian radial profile.

        Returns
        -------
        K : ndarray of shape (n_samples_1, n_samples_2)
            Gram matrix containing pairwise kernel evaluations.
        """
        # Vectorized Euclidean distance matrix: ||x_i - x_j||^2 = ||x_i||^2 + ||x_j||^2 - 2*(x_i @ x_j.T)
        sq_dists = np.sum(X1**2, axis=1).reshape(-1, 1) + np.sum(X2**2, axis=1) - 2 * np.dot(X1, X2.T) 
        sq_dists = np.maximum(0.0, sq_dists)  # Prevent negative distance artifacts from floating-point noise
        return np.exp(-gamma * sq_dists) 
 
    def svm_rbf(self, X, y, C=1.0, gamma=1.0, max_iter=120, eta=0.005, beta=0.8, tol=1e-5, K=None): 
        """
        Train binary SVM using Momentum-Accelerated Projected Gradient Ascent on the Dual objective.

        Dual Formulation:
            maximize L(alpha) = sum(alpha_i) - 0.5 * sum_{i,j} alpha_i * alpha_j * y_i * y_j * K(x_i, x_j)
            subject to box constraints: 0 <= alpha_i <= C for all i.
        """
        n_samples = X.shape[0]
        if K is None:
            K = self.rbf_kernel(X, X, gamma)
     
        alpha = np.zeros(n_samples) 
        velocity = np.zeros(n_samples)
        self.loss_history = []
     
        # Optimization loop: Momentum-Accelerated Projected Gradient Ascent
        for k in range(max_iter): 
            # Dual gradient: dL/d(alpha) = 1 - y * (K @ (alpha * y))
            decision_function = np.dot(K, alpha * y) 
            grad = 1.0 - y * decision_function 
         
            # Momentum update
            velocity = beta * velocity + eta * grad
            alpha += velocity
         
            # Box-constraint projection: 0 <= alpha_i <= C
            alpha = np.clip(alpha, 0, C) 
         
            # Track dual objective value L(alpha)
            dual_obj = np.sum(alpha) - 0.5 * np.dot(alpha * y, decision_function)
            self.loss_history.append(dual_obj)
         
            # Convergence check
            if np.linalg.norm(grad) < tol: 
                break 
     
        return alpha 
 
    def calculate_bias(self, X, y, alpha, gamma=1.0, C=None, K=None): 
        """
        Calculate the bias term b using KKT Complementary Slackness (b = y_i - f(x_i)).
        """
        if C is None:
            C = np.max(alpha) if np.max(alpha) > 0 else 1.0

        # KKT conditions: 0 < alpha_i < C indicates margin Support Vectors (y_i * (f(x_i) + b) = 1)
        margin_sv = (alpha > 1e-4) & (alpha < (C - 1e-4))
        all_sv = alpha > 1e-4
     
        if np.sum(margin_sv) > 0:
            dual_coef = alpha[all_sv] * y[all_sv]
            K_margin = K[margin_sv][:, all_sv] if K is not None else self.rbf_kernel(X[margin_sv], X[all_sv], gamma)
            b = np.mean(y[margin_sv] - np.dot(K_margin, dual_coef))
        else:
            dual_coef = alpha[all_sv] * y[all_sv]
            K_sv = K[all_sv][:, all_sv] if K is not None else self.rbf_kernel(X[all_sv], X[all_sv], gamma)
            b = np.mean(y[all_sv] - np.dot(K_sv, dual_coef))
            
        return b 
 
    def decision_function(self, X, X_sv, alpha_sv=None, y_sv=None, b=0.0, gamma=1.0, dual_coef=None): 
        """
        Evaluate the signed distance to the separating hyperplane.

        f(x) = sum_{i in SV} alpha_i * y_i * K(x_i, x) + b

        Parameters
        ----------
        X : ndarray of shape (n_queries, n_features)
            Query feature vectors.
        X_sv : ndarray of shape (n_sv, n_features)
            Support vector coordinates.
        alpha_sv : ndarray of shape (n_sv,), optional
            Lagrange multipliers of support vectors.
        y_sv : ndarray of shape (n_sv,), optional
            Labels of support vectors.
        b : float, default=0.0
            Intercept term.
        gamma : float, default=1.0
            RBF kernel coefficient.
        dual_coef : ndarray of shape (n_sv,), optional
            Precomputed dual coefficients (alpha_i * y_i).

        Returns
        -------
        scores : ndarray of shape (n_queries,)
            Decision function evaluations.
        """
        if dual_coef is None:
            dual_coef = alpha_sv * y_sv

        # Memory-safe batching for large query sets (e.g., dense meshgrids) to prevent RAM exhaustion
        if X.shape[0] > 10000:
            scores = np.empty(X.shape[0])
            batch_size = 5000
            for start in range(0, X.shape[0], batch_size):
                end = start + batch_size
                K_b = self.rbf_kernel(X[start:end], X_sv, gamma)
                scores[start:end] = np.dot(K_b, dual_coef) + b
            return scores

        K = self.rbf_kernel(X, X_sv, gamma) 
        return np.dot(K, dual_coef) + b 
 
    def plot_decision_boundary(self, X, y, X_sv, alpha_sv, y_sv, b, gamma=1.0, grid_resolution=160): 
        """
        Visualize the binary decision surface, margin boundaries, and active Support Vectors.
        """
        pad_x = (X[:, 0].max() - X[:, 0].min()) * 0.05
        pad_y = (X[:, 1].max() - X[:, 1].min()) * 0.05
        x_min, x_max = X[:, 0].min() - pad_x, X[:, 0].max() + pad_x 
        y_min, y_max = X[:, 1].min() - pad_y, X[:, 1].max() + pad_y 
        xx, yy = np.meshgrid(np.linspace(x_min, x_max, grid_resolution), np.linspace(y_min, y_max, grid_resolution)) 
     
        Z = self.decision_function(np.c_[xx.ravel(), yy.ravel()], X_sv, alpha_sv, y_sv, b, gamma).reshape(xx.shape) 
     
        plt.contourf(xx, yy, Z, levels=np.linspace(Z.min(), 0, 7), cmap=plt.cm.Blues, alpha=0.8) 
        plt.contour(
            xx, yy, Z, levels=[-1, 0, 1], colors=['gray', 'k', 'gray'], 
            linestyles=['--', '-', '--'], linewidths=[1, 2, 1]
        ) 
 
        plt.scatter(
            X_sv[:, 0], X_sv[:, 1], c='r', s=80, marker='o', 
            facecolors='none', edgecolors='r', label="Support Vectors"
        ) 
 
        plt.scatter(X[:, 0], X[:, 1], c=y, cmap=plt.cm.RdYlBu, s=30, edgecolors='k', label="Training Data") 
        plt.title("SVM with RBF Kernel - Decision Boundary & Margins") 
        plt.legend() 
        plt.show()


class MultiClassSVM:
    """
    Multi-Class Support Vector Machine Classifier using One-vs-Rest (OvR) Strategy.
    Encapsulates binary SVM instances while maintaining complete algorithmic transparency.

    Parameters
    ----------
    C : float, default=10.0
        Regularization parameter penalizing margin violations.
    gamma : float, default=25.0
        Kernel coefficient for the Radial Basis Function (RBF) Kernel.
    max_iter : int, default=120
        Maximum optimization iterations per binary classifier.
    eta : float, default=0.005
        Learning rate step size for Momentum-Accelerated Gradient Ascent.
    beta : float, default=0.8
        Momentum decay factor for accelerated convergence.
    """

    def __init__(self, C=10.0, gamma=25.0, max_iter=120, eta=0.005, beta=0.8):
        self.C = C
        self.gamma = gamma
        self.max_iter = max_iter
        self.eta = eta
        self.beta = beta
        self.models = []
        self.classes_ = None
        self.svm_base = SVM()

    def fit(self, X, y):
        """
        Train multi-class SVM using the One-vs-Rest (OvR) decomposition strategy.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Training feature vectors.
        y : ndarray of shape (n_samples,)
            Target class labels.

        Returns
        -------
        self : MultiClassSVM
            Fitted classifier instance.
        """
        self.classes_ = np.unique(y)
        n_samples = X.shape[0]
        self.models = []

        print("=== STARTING SVM TRAINING (ONE-VS-REST DECOMPOSITION) ===")
        start_train_time = time.time()

        # Precompute shared Gram matrix once for all OvR sub-problems
        K_shared = self.svm_base.rbf_kernel(X, X, gamma=self.gamma)

        for i, cls in enumerate(self.classes_):
            # One-vs-Rest binary mapping: target class (+1) vs rest (-1)
            y_binary = np.where(y == cls, 1, -1)

            svm = SVM()
            alpha = svm.svm_rbf(
                X, y_binary, C=self.C, gamma=self.gamma,
                max_iter=self.max_iter, eta=self.eta, beta=self.beta, K=K_shared
            )
            b = svm.calculate_bias(X, y_binary, alpha, gamma=self.gamma, C=self.C, K=K_shared)

            # Extract active support vectors (alpha > 1e-4)
            support_vectors = alpha > 1e-4
            n_sv = np.sum(support_vectors)
            sv_ratio = (n_sv / n_samples) * 100
            print(f"Classifier [Class {cls} vs. Rest]: Identified {n_sv}/{n_samples} Support Vectors ({sv_ratio:.1f}%)")

            # Precompute dual weights (alpha_i * y_i) for fast inference
            dual_coef = alpha[support_vectors] * y_binary[support_vectors]

            self.models.append({
                'class': cls,
                'X_sv': X[support_vectors],
                'dual_coef': dual_coef,
                'alpha_sv': alpha[support_vectors],
                'y_sv': y_binary[support_vectors],
                'b': b
            })

        training_duration = time.time() - start_train_time
        print(f"=== TRAINING COMPLETED IN {training_duration:.2f} SECONDS ===")
        return self

    def decision_function(self, X):
        """
        Evaluate confidence scores for each class.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Input feature matrix.

        Returns
        -------
        scores : ndarray of shape (n_samples, n_classes)
            Confidence scores per class.
        """
        if not self.models:
            raise RuntimeError("Estimator not fitted. Call 'fit' before predicting.")
        scores = []
        for model in self.models:
            score = self.svm_base.decision_function(
                X, model['X_sv'], b=model['b'], gamma=self.gamma, dual_coef=model['dual_coef']
            )
            scores.append(score)
        return np.column_stack(scores)

    def predict(self, X):
        """
        Predict multi-class labels using argmax of decision scores.

        Parameters
        ----------
        X : ndarray of shape (n_samples, n_features)
            Input feature matrix.

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            Predicted labels.
        """
        scores = self.decision_function(X)
        class_indices = np.argmax(scores, axis=1)
        return self.classes_[class_indices]

    def score(self, X, y):
        """
        Return the mean classification accuracy.
        """
        return np.mean(self.predict(X) == y)

    @staticmethod
    def plot_raw_data(X, y, figsize=(8, 7), s=12, title=None):
        """
        Render Figure 1: Scatter plot of raw, unclassified training data with auto-adaptive scaling.
        Enables visual inspection of non-linear geometry prior to SVM training.

        Parameters
        ----------
        X : ndarray of shape (n_samples, 2)
            Input 2D feature matrix.
        y : ndarray of shape (n_samples,)
            Class labels.
        figsize : tuple, default=(8, 7)
            Figure dimensions.
        s : int, default=12
            Base scatter marker size.
        title : str, optional
            Custom figure title.
        """
        if X.shape[1] != 2:
            raise ValueError(
                f"plot_raw_data requires 2D features, but received X with shape {X.shape}. "
                "For high-dimensional datasets, use PCA or t-SNE to project to 2D first."
            )

        from matplotlib.colors import ListedColormap

        classes = np.unique(y)
        n_classes = len(classes)
        pt_colors = ['#E63946', '#2A9D8F', '#457B9D', '#E76F51', '#9B5DE5'][:n_classes]
        cmap_pt = ListedColormap(pt_colors)

        fig, ax = plt.subplots(figsize=figsize, layout='constrained')
        scatter = ax.scatter(X[:, 0], X[:, 1], c=y, cmap=cmap_pt, s=s, alpha=0.85, edgecolors='none')

        if title is None:
            title = f"Figure 1: Initial Training Data ({n_classes} Classes, {len(X)} Samples)"
        title_obj = ax.set_title(title, fontsize=12, fontweight='bold', pad=10)
        ax.set_xlabel("Feature Dimension $x_1$", fontsize=10.5, labelpad=4)
        ax.set_ylabel("Feature Dimension $x_2$", fontsize=10.5, labelpad=4)
        ax.grid(True, linestyle='--', alpha=0.5)

        # Legend handles with custom class labels
        handles, _ = scatter.legend_elements()
        class_labels = [f"Class {cls}" for cls in classes]
        legend_obj = ax.legend(handles, class_labels, title="Classes", loc='upper right', framealpha=0.9)

        base_dpi = fig.dpi
        base_w, base_h = fig.get_size_inches() * base_dpi

        def on_resize(event):
            if event.width is None or event.height is None or event.width <= 0 or event.height <= 0:
                return
            scale = max(0.55, min(1.8, ((event.width * event.height) / (base_w * base_h)) ** 0.5))
            title_obj.set_fontsize(max(8.0, 12 * scale))
            ax.xaxis.label.set_fontsize(max(7.0, 10.5 * scale))
            ax.yaxis.label.set_fontsize(max(7.0, 10.5 * scale))
            ax.tick_params(labelsize=max(6.5, 9.0 * scale))
            for txt in legend_obj.get_texts():
                txt.set_fontsize(max(6.5, 9.0 * scale))
            scatter.set_sizes(np.full(len(X), max(3.0, s * (scale ** 1.3))))
            fig.canvas.draw_idle()

        fig.canvas.mpl_connect('resize_event', on_resize)
        plt.show()

    def plot_ovr_boundary(self, X, y, grid_resolution=160):
        """
        Render 4-panel comprehensive decision surface visualization with auto-adaptive scaling:
        - Subplots 1-(K): Individual One-vs-Rest decision surfaces with margins and Support Vectors.
        - Final Subplot: Unified multi-class ensemble boundary with synchronized color palette.
        - Dynamically rescales font sizes, axis labels, legends, and scatter markers on window resize.
        """
        if X.shape[1] != 2:
            raise ValueError(
                f"plot_ovr_boundary requires 2D features, but received X with shape {X.shape}. "
                "For high-dimensional datasets, use PCA or t-SNE to project to 2D before visualizing."
            )

        from matplotlib.colors import ListedColormap

        n_classes = len(self.classes_)
        pt_colors = ['#E63946', '#2A9D8F', '#457B9D', '#E76F51', '#9B5DE5'][:n_classes]
        bg_colors = ['#FFD6D9', '#D8F3DC', '#D0E1FD', '#FDE2D8', '#EBD8FD'][:n_classes]
        cmap_pt = ListedColormap(pt_colors)
        cmap_bg = ListedColormap(bg_colors)

        # Use modern layout="constrained" to dynamically maintain non-overlapping margins
        fig, axes = plt.subplots(2, 2, figsize=(12, 10.5), layout='constrained')
        axes = axes.flatten()

        # Adaptive padding proportional to feature spread
        pad_x = (X[:, 0].max() - X[:, 0].min()) * 0.05
        pad_y = (X[:, 1].max() - X[:, 1].min()) * 0.05
        x_min, x_max = X[:, 0].min() - pad_x, X[:, 0].max() + pad_x
        y_min, y_max = X[:, 1].min() - pad_y, X[:, 1].max() + pad_y

        # Adaptive grid resolution prevents RAM spikes regardless of spatial range
        xx, yy = np.meshgrid(
            np.linspace(x_min, x_max, grid_resolution),
            np.linspace(y_min, y_max, grid_resolution)
        )
        mesh_points = np.c_[xx.ravel(), yy.ravel()]

        # Compute decision scores across all mesh grid points
        all_scores = self.decision_function(mesh_points)

        scatter_points = []
        scatter_svs = []
        title_objs = []
        legend_objs = []

        base_pt_size = 9
        base_sv_size = 24
        base_title_size = 10.5
        base_label_size = 9.5
        base_tick_size = 8.5
        base_legend_size = 8.5

        for i, cls in enumerate(self.classes_):
            Z = all_scores[:, i].reshape(xx.shape)

            axes[i].contourf(xx, yy, Z, levels=[-100, 0, 100], colors=['#F8F9FA', bg_colors[i]], alpha=0.6)
            axes[i].contour(
                xx, yy, Z, levels=[-1, 0, 1], colors=['#888888', '#111111', '#888888'],
                linestyles=['--', '-', '--'], linewidths=[1.0, 1.8, 1.0]
            )
            scat_pt = axes[i].scatter(X[:, 0], X[:, 1], c=y, cmap=cmap_pt, s=base_pt_size, alpha=0.7)
            scatter_points.append(scat_pt)

            X_sv = self.models[i]['X_sv']
            scat_sv = axes[i].scatter(
                X_sv[:, 0], X_sv[:, 1], facecolors='none', edgecolors='#D62828',
                s=base_sv_size, linewidths=0.8, alpha=0.75, label='Support Vectors'
            )
            scatter_svs.append(scat_sv)

            t = axes[i].set_title(
                f"Subplot {i+1}: Class {cls} vs. Rest\n(Margins & Support Vectors)",
                fontsize=base_title_size, fontweight='semibold', pad=6
            )
            title_objs.append(t)
            axes[i].set_xlabel("Feature $x_1$", fontsize=base_label_size, labelpad=3)
            axes[i].set_ylabel("Feature $x_2$", fontsize=base_label_size, labelpad=3)
            axes[i].tick_params(labelsize=base_tick_size)

            leg = axes[i].legend(loc='upper right', fontsize=base_legend_size, framealpha=0.85, borderpad=0.3)
            legend_objs.append(leg)

        Z_final = np.argmax(all_scores, axis=1).reshape(xx.shape)
        levels = np.arange(-0.5, n_classes + 0.5, 1.0)
        axes[3].contourf(xx, yy, Z_final, levels=levels, cmap=cmap_bg, alpha=0.8)
        contour_levels = np.arange(0.5, n_classes - 0.5, 1.0)
        if len(contour_levels) > 0:
            axes[3].contour(xx, yy, Z_final, levels=contour_levels, colors=['#222222'] * len(contour_levels), linewidths=1.5)
        scat_final = axes[3].scatter(X[:, 0], X[:, 1], c=y, cmap=cmap_pt, s=base_pt_size, alpha=0.85)
        scatter_points.append(scat_final)

        acc = self.score(X, y) * 100
        t_final = axes[3].set_title(
            f"Subplot 4: Final Ensembled Boundary\n(Overall Accuracy: {acc:.2f}%)",
            fontsize=base_title_size, fontweight='semibold', pad=6
        )
        title_objs.append(t_final)
        axes[3].set_xlabel("Feature $x_1$", fontsize=base_label_size, labelpad=3)
        axes[3].set_ylabel("Feature $x_2$", fontsize=base_label_size, labelpad=3)
        axes[3].tick_params(labelsize=base_tick_size)

        # Adaptive scaling handler on window resize
        base_dpi = fig.dpi
        base_w, base_h = fig.get_size_inches() * base_dpi

        def on_resize(event):
            if event.width is None or event.height is None or event.width <= 0 or event.height <= 0:
                return
            scale = max(0.55, min(1.8, ((event.width * event.height) / (base_w * base_h)) ** 0.5))

            # Dynamically scale titles
            for t in title_objs:
                t.set_fontsize(max(7.5, base_title_size * scale))

            # Dynamically scale axis labels and ticks
            for ax in axes:
                ax.xaxis.label.set_fontsize(max(6.5, base_label_size * scale))
                ax.yaxis.label.set_fontsize(max(6.5, base_label_size * scale))
                ax.tick_params(labelsize=max(6.0, base_tick_size * scale))

            # Dynamically scale legend text
            for leg in legend_objs:
                for txt in leg.get_texts():
                    txt.set_fontsize(max(6.0, base_legend_size * scale))

            # Dynamically scale scatter point sizes
            for scat in scatter_points:
                scat.set_sizes(np.full(len(scat.get_offsets()), max(2.5, base_pt_size * (scale ** 1.3))))

            for scat_sv in scatter_svs:
                scat_sv.set_sizes(np.full(len(scat_sv.get_offsets()), max(6.0, base_sv_size * (scale ** 1.3))))
                scat_sv.set_linewidths(max(0.4, 0.8 * scale))

            fig.canvas.draw_idle()

        fig.canvas.mpl_connect('resize_event', on_resize)
        plt.show()