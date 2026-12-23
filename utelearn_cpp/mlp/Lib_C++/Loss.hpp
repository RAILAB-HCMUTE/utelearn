#pragma once
#include "Matrix.hpp"
#include "Convolution.hpp"
#include <numeric>
#include <algorithm>
#include <vector>
#include <cmath>
#include <utility>

#if defined(USE_CUDA) && defined(__CUDACC__)
__global__ void k_yolo_loss_grad(const float* logits, const float* target,
                                 float* d_logits, float* cell_loss,
                                 int* cell_tp, int* cell_fp, int* cell_fn,
                                 int B, int S, int num_classes,
                                 float lambda_coord, float lambda_noobj) {
    int cell_idx = blockIdx.x * blockDim.x + threadIdx.x;
    int SS = S * S;
    int total_cells = B * SS;
    if (cell_idx >= total_cells) return;

    int n = cell_idx / SS;
    int rem = cell_idx % SS;
    int r = rem / S;
    int c = rem % S;
    int Cout = 5 + num_classes;

    const float* t_row = target + cell_idx * Cout;
    float obj = t_row[4];
    float noobj = 1.0f - obj;
    float eps = 1e-7f;
    float inv_B = 1.0f / static_cast<float>(B);

    auto get_idx = [&](int k) { return ((n * Cout + k) * S + r) * S + c; };
    auto bce = [&](float p, float y) {
        float pc = fminf(fmaxf(p, eps), 1.0f - eps);
        return -(y * logf(pc) + (1.0f - y) * logf(1.0f - pc));
    };

    float loss = 0.0f;

    for (int k = 0; k < 4; ++k) {
        int li = get_idx(k);
        float p = 1.0f / (1.0f + expf(-logits[li]));
        float tv = (k >= 2) ? sqrtf(fmaxf(t_row[k], 0.0f)) : t_row[k];
        loss += lambda_coord * obj * bce(p, tv);
        if (d_logits) d_logits[li] = lambda_coord * obj * (p - tv) * inv_B;
    }

    {
        int li = get_idx(4);
        float z = logits[li];
        float p = 1.0f / (1.0f + expf(-z));
        float w_conf = obj + lambda_noobj * noobj;
        loss += w_conf * bce(p, obj);
        if (d_logits) d_logits[li] = w_conf * (p - obj) * inv_B;

        int pred_obj = (z > 0.0f) ? 1 : 0;
        int true_obj = (obj > 0.5f) ? 1 : 0;
        cell_tp[cell_idx] = (pred_obj && true_obj) ? 1 : 0;
        cell_fp[cell_idx] = (pred_obj && !true_obj) ? 1 : 0;
        cell_fn[cell_idx] = (!pred_obj && true_obj) ? 1 : 0;
    }

    for (int k = 5; k < Cout; ++k) {
        int li = get_idx(k);
        float p = 1.0f / (1.0f + expf(-logits[li]));
        float y = t_row[k];
        loss += obj * bce(p, y);
        if (d_logits) d_logits[li] = obj * (p - y) * inv_B;
    }

    cell_loss[cell_idx] = loss;
}
#endif

class Loss {
public:
    std::vector<void*> trainable_layers;

    template<typename T>
    void remember_trainable_layers(const std::vector<T*>& layers) {
        trainable_layers.clear();
        for (auto layer : layers) {
            trainable_layers.push_back(static_cast<void*>(layer));
        }
    }

    double regularization_loss() const { return 0.0; }

    virtual double forward(const Matrix& y_pred, const std::vector<int>& y_true) = 0;
    virtual std::vector<double> forward_samples(const Matrix& output, const std::vector<int>& y_true) = 0;

    double calculate(const Matrix& output, const std::vector<int>& y_true, bool include_regularization = false) {
        std::vector<double> sample_losses = forward_samples(output, y_true);
        double sum = std::accumulate(sample_losses.begin(), sample_losses.end(), 0.0);
        return sum / sample_losses.size();
    }
};

class Loss_CategoricalCrossentropy : public Loss {
public:
    std::vector<double> forward_samples(const Matrix& y_pred, const std::vector<int>& y_true) override {
        int samples = y_pred.rows;
        std::vector<double> losses(samples);
        for (int i = 0; i < samples; ++i) {
            double conf = y_pred.at(i, y_true[i]);
            conf = std::min(std::max(conf, 1e-7), 1.0 - 1e-7);
            losses[i] = -std::log(conf);
        }
        return losses;
    }

    double forward(const Matrix& y_pred, const std::vector<int>& y_true) override {
        auto losses = forward_samples(y_pred, y_true);
        double sum = std::accumulate(losses.begin(), losses.end(), 0.0);
        return sum / losses.size();
    }

    void backward(const Matrix& dvalues, const std::vector<int>& y_true) {}
};

class Loss_YOLODetection {
public:
    int grid_size;
    int num_classes;
    float lambda_coord;
    float lambda_noobj;
    Tensor4D dinputs;

    long long last_tp = 0;
    long long last_fp = 0;
    long long last_fn = 0;

#ifdef USE_CUDA
    float* d_target = nullptr;
    float* d_cell_loss = nullptr;
    int* d_tp = nullptr;
    int* d_fp = nullptr;
    int* d_fn = nullptr;
    size_t gpu_cell_cap = 0;
#endif

    Loss_YOLODetection(int S = 8, int num_classes = 2, float lambda_coord = 5.0f, float lambda_noobj = 0.5f)
        : grid_size(S), num_classes(num_classes), lambda_coord(lambda_coord), lambda_noobj(lambda_noobj) {}

    ~Loss_YOLODetection() {
#ifdef USE_CUDA
        if (d_target) cudaFree(d_target);
        if (d_cell_loss) cudaFree(d_cell_loss);
        if (d_tp) cudaFree(d_tp);
        if (d_fp) cudaFree(d_fp);
        if (d_fn) cudaFree(d_fn);
#endif
    }

    Loss_YOLODetection(const Loss_YOLODetection&) = delete;
    Loss_YOLODetection& operator=(const Loss_YOLODetection&) = delete;

    double forward_backward(const Tensor4D& logits, const float* target_nhwc, bool compute_grad, bool use_gpu) {
        int B = logits.n;
        int S = grid_size;
        int SS = S * S;
        int Cout = 5 + num_classes;
        int total_cells = B * SS;

        last_tp = 0;
        last_fp = 0;
        last_fn = 0;

#if defined(USE_CUDA) && defined(__CUDACC__)
        if (use_gpu) {
            if (static_cast<size_t>(total_cells) > gpu_cell_cap) {
                if (d_target) cudaFree(d_target);
                if (d_cell_loss) cudaFree(d_cell_loss);
                if (d_tp) cudaFree(d_tp);
                if (d_fp) cudaFree(d_fp);
                if (d_fn) cudaFree(d_fn);
                size_t cap = static_cast<size_t>(total_cells);
                CUDA_CHECK(cudaMalloc(&d_target, cap * Cout * sizeof(float)));
                CUDA_CHECK(cudaMalloc(&d_cell_loss, cap * sizeof(float)));
                CUDA_CHECK(cudaMalloc(&d_tp, cap * sizeof(int)));
                CUDA_CHECK(cudaMalloc(&d_fp, cap * sizeof(int)));
                CUDA_CHECK(cudaMalloc(&d_fn, cap * sizeof(int)));
                gpu_cell_cap = cap;
            }

            CUDA_CHECK(cudaMemcpy(d_target, target_nhwc, static_cast<size_t>(total_cells) * Cout * sizeof(float), cudaMemcpyHostToDevice));

            float* d_grad_ptr = nullptr;
            if (compute_grad) {
                dinputs.resize_gpu(B, Cout, S, S);
                d_grad_ptr = dinputs.d_data;
            }

            k_yolo_loss_grad<<<cuda_grid_size(total_cells), 256>>>(
                logits.d_data, d_target, d_grad_ptr, d_cell_loss, d_tp, d_fp, d_fn,
                B, S, num_classes, lambda_coord, lambda_noobj
            );

            std::vector<float> h_loss(total_cells);
            std::vector<int> h_tp(total_cells), h_fp(total_cells), h_fn(total_cells);
            CUDA_CHECK(cudaMemcpy(h_loss.data(), d_cell_loss, total_cells * sizeof(float), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_tp.data(), d_tp, total_cells * sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_fp.data(), d_fp, total_cells * sizeof(int), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_fn.data(), d_fn, total_cells * sizeof(int), cudaMemcpyDeviceToHost));

            double sum_loss = 0.0;
            for (int i = 0; i < total_cells; ++i) {
                sum_loss += h_loss[i];
                last_tp += h_tp[i];
                last_fp += h_fp[i];
                last_fn += h_fn[i];
            }
            return sum_loss;
        }
#endif

        if (compute_grad) {
            dinputs.resize_cpu(B, Cout, S, S, 0.0f);
        }
        float eps = 1e-7f;
        float inv_B = 1.0f / static_cast<float>(B);
        auto bce = [&](float p, float y) {
            float pc = std::min(std::max(p, eps), 1.0f - eps);
            return -(y * std::log(pc) + (1.0f - y) * std::log(1.0f - pc));
        };

        double sum_loss = 0.0;
        for (int cell_idx = 0; cell_idx < total_cells; ++cell_idx) {
            int n = cell_idx / SS;
            int rem = cell_idx % SS;
            int r = rem / S;
            int c = rem % S;
            const float* t_row = target_nhwc + cell_idx * Cout;
            float obj = t_row[4];
            float noobj = 1.0f - obj;

            for (int k = 0; k < 4; ++k) {
                float z = logits.at(n, k, r, c);
                float p = 1.0f / (1.0f + std::exp(-z));
                float tv = (k >= 2) ? std::sqrt(std::max(t_row[k], 0.0f)) : t_row[k];
                sum_loss += lambda_coord * obj * bce(p, tv);
                if (compute_grad) dinputs.at(n, k, r, c) = lambda_coord * obj * (p - tv) * inv_B;
            }

            {
                float z = logits.at(n, 4, r, c);
                float p = 1.0f / (1.0f + std::exp(-z));
                float w_conf = obj + lambda_noobj * noobj;
                sum_loss += w_conf * bce(p, obj);
                if (compute_grad) dinputs.at(n, 4, r, c) = w_conf * (p - obj) * inv_B;

                bool pred_obj = (z > 0.0f);
                bool true_obj = (obj > 0.5f);
                if (pred_obj && true_obj) last_tp++;
                else if (pred_obj && !true_obj) last_fp++;
                else if (!pred_obj && true_obj) last_fn++;
            }

            for (int k = 5; k < Cout; ++k) {
                float z = logits.at(n, k, r, c);
                float p = 1.0f / (1.0f + std::exp(-z));
                float y = t_row[k];
                sum_loss += obj * bce(p, y);
                if (compute_grad) dinputs.at(n, k, r, c) = obj * (p - y) * inv_B;
            }
        }
        return sum_loss;
    }
};