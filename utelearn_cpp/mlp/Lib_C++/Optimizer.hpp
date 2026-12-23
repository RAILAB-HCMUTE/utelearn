#pragma once
#include "Matrix.hpp"
#include "Dense.hpp"
#include "Convolution.hpp"
#include <unordered_map>
#include <vector>
#include <cmath>

#if defined(USE_CUDA) && defined(__CUDACC__)
__global__ void k_adam_update_fp32(float* p, const float* g, float* m, float* v,
                                   int n, float lr, float b1, float b2,
                                   float b1_t, float b2_t, float eps) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float gi = g[i];
    float mi = b1 * m[i] + (1.0f - b1) * gi;
    float vi = b2 * v[i] + (1.0f - b2) * gi * gi;
    m[i] = mi;
    v[i] = vi;
    float m_hat = mi / (1.0f - b1_t);
    float v_hat = vi / (1.0f - b2_t);
    p[i] -= lr * m_hat / (sqrtf(v_hat) + eps);
}
#endif

struct AdamBufferFP32 {
    int size = 0;
    std::vector<float> h_m;
    std::vector<float> h_v;
#ifdef USE_CUDA
    float* d_m = nullptr;
    float* d_v = nullptr;
#endif

    void ensure(int n, bool use_gpu) {
        if (size == n) return;
        size = n;
#ifdef USE_CUDA
        if (use_gpu) {
            if (d_m) cudaFree(d_m);
            if (d_v) cudaFree(d_v);
            CUDA_CHECK(cudaMalloc(&d_m, n * sizeof(float)));
            CUDA_CHECK(cudaMalloc(&d_v, n * sizeof(float)));
            CUDA_CHECK(cudaMemset(d_m, 0, n * sizeof(float)));
            CUDA_CHECK(cudaMemset(d_v, 0, n * sizeof(float)));
            return;
        }
#endif
        h_m.assign(n, 0.0f);
        h_v.assign(n, 0.0f);
    }

    ~AdamBufferFP32() {
#ifdef USE_CUDA
        if (d_m) cudaFree(d_m);
        if (d_v) cudaFree(d_v);
#endif
    }
};

////////////////////////////////////////////////////////////////////////////////
/////////////////////////////////////// SGD ////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////

class Optimizer_SGD {
public:
    double learning_rate;

    Optimizer_SGD(double lr = 1.0) : learning_rate(lr) {}

    void pre_update_params() {}

    void update_params(Dense& layer) {
        Eigen::Map<Eigen::MatrixXd> mapWeights(layer.weights.data.data(), layer.weights.rows, layer.weights.cols);
        Eigen::Map<const Eigen::MatrixXd> mapDweights(layer.dweights.data.data(), layer.dweights.rows, layer.dweights.cols);
        mapWeights.array() -= learning_rate * mapDweights.array();

        Eigen::Map<Eigen::MatrixXd> mapBiases(layer.biases.data.data(), layer.biases.rows, layer.biases.cols);
        Eigen::Map<const Eigen::MatrixXd> mapDbiases(layer.dbiases.data.data(), layer.dbiases.rows, layer.dbiases.cols);
        mapBiases.array() -= learning_rate * mapDbiases.array();
    }

    void post_update_params() {}
};

class Optimizer_SGD_Decay_Momentum {
public:
    double learning_rate;
    double current_learning_rate;
    double decay;
    double momentum;
    int step;
    std::unordered_map<const Dense*, Matrix> weights_momentums;
    std::unordered_map<const Dense*, Matrix> biases_momentums;

    Optimizer_SGD_Decay_Momentum(double lr = 1.0, double dec = 0.0, double mom = 0.0)
        : learning_rate(lr), current_learning_rate(lr), decay(dec), momentum(mom), step(0) {}

    void pre_update_params() {
        if (decay > 0.0) {
            current_learning_rate = learning_rate * (1.0 / (1.0 + decay * step));
        }
    }

    void update_params(Dense& layer) {
        Eigen::Map<Eigen::MatrixXd> mapWeights(layer.weights.data.data(), layer.weights.rows, layer.weights.cols);
        Eigen::Map<const Eigen::MatrixXd> mapDweights(layer.dweights.data.data(), layer.dweights.rows, layer.dweights.cols);
        Eigen::Map<Eigen::MatrixXd> mapBiases(layer.biases.data.data(), layer.biases.rows, layer.biases.cols);
        Eigen::Map<const Eigen::MatrixXd> mapDbiases(layer.dbiases.data.data(), layer.dbiases.rows, layer.dbiases.cols);

        if (momentum > 0.0) {
            if (weights_momentums.find(&layer) == weights_momentums.end()) {
                weights_momentums[&layer] = Matrix(layer.weights.rows, layer.weights.cols, 0.0);
                biases_momentums[&layer] = Matrix(layer.biases.rows, layer.biases.cols, 0.0);
            }

            Matrix& w_mom = weights_momentums[&layer];
            Matrix& b_mom = biases_momentums[&layer];

            Eigen::Map<Eigen::MatrixXd> mapWMom(w_mom.data.data(), w_mom.rows, w_mom.cols);
            Eigen::Map<Eigen::MatrixXd> mapBMom(b_mom.data.data(), b_mom.rows, b_mom.cols);

            mapWMom = momentum * mapWMom.array() - current_learning_rate * mapDweights.array();
            mapBMom = momentum * mapBMom.array() - current_learning_rate * mapDbiases.array();

            mapWeights += mapWMom;
            mapBiases += mapBMom;
        } else {
            mapWeights.array() -= current_learning_rate * mapDweights.array();
            mapBiases.array() -= current_learning_rate * mapDbiases.array();
        }
    }

    void post_update_params() {
        step++;
    }
};

////////////////////////////////////////////////////////////////////////////////
///////////////////////////////////// RMSProp //////////////////////////////////
////////////////////////////////////////////////////////////////////////////////

class Optimizer_RMSProp {
public:
    double learning_rate;
    double current_learning_rate;
    double decay;
    double epsilon;
    double rho;
    int step;
    std::unordered_map<const Dense*, Matrix> weights_cache;
    std::unordered_map<const Dense*, Matrix> biases_cache;

    Optimizer_RMSProp(double lr = 0.1, double dec = 0.0, double eps = 1e-7, double r = 0.5)
        : learning_rate(lr), current_learning_rate(lr), decay(dec), epsilon(eps), rho(r), step(0) {}

    void pre_update_params() {
        if (decay > 0.0) {
            current_learning_rate = learning_rate * (1.0 / (1.0 + decay * step));
        }
    }

    void update_params(Dense& layer) {
        if (weights_cache.find(&layer) == weights_cache.end()) {
            weights_cache[&layer] = Matrix(layer.weights.rows, layer.weights.cols, 0.0);
            biases_cache[&layer] = Matrix(layer.biases.rows, layer.biases.cols, 0.0);
        }

        Matrix& w_cache = weights_cache[&layer];
        Matrix& b_cache = biases_cache[&layer];

        Eigen::Map<Eigen::MatrixXd> mapWeights(layer.weights.data.data(), layer.weights.rows, layer.weights.cols);
        Eigen::Map<const Eigen::MatrixXd> mapDweights(layer.dweights.data.data(), layer.dweights.rows, layer.dweights.cols);
        Eigen::Map<Eigen::MatrixXd> mapBiases(layer.biases.data.data(), layer.biases.rows, layer.biases.cols);
        Eigen::Map<const Eigen::MatrixXd> mapDbiases(layer.dbiases.data.data(), layer.dbiases.rows, layer.dbiases.cols);

        Eigen::Map<Eigen::MatrixXd> mapWCache(w_cache.data.data(), w_cache.rows, w_cache.cols);
        Eigen::Map<Eigen::MatrixXd> mapBCache(b_cache.data.data(), b_cache.rows, b_cache.cols);

        mapWCache = rho * mapWCache.array() + (1.0 - rho) * mapDweights.array().square();
        mapBCache = rho * mapBCache.array() + (1.0 - rho) * mapDbiases.array().square();

        mapWeights.array() -= current_learning_rate * mapDweights.array() / (mapWCache.array().sqrt() + epsilon);
        mapBiases.array() -= current_learning_rate * mapDbiases.array() / (mapBCache.array().sqrt() + epsilon);
    }

    void post_update_params() {
        step++;
    }
};

////////////////////////////////////////////////////////////////////////////////
///////////////////////////////////// ADAM /////////////////////////////////////
////////////////////////////////////////////////////////////////////////////////

class Optimizer_Adam {
public:
    double learning_rate;
    double current_learning_rate;
    double decay;
    double epsilon;
    double beta1;
    double beta2;
    int step;

    std::unordered_map<const Dense*, Matrix> weights_momentum;
    std::unordered_map<const Dense*, Matrix> weights_cache;
    std::unordered_map<const Dense*, Matrix> biases_momentum;
    std::unordered_map<const Dense*, Matrix> biases_cache;

    std::unordered_map<const void*, AdamBufferFP32> fp32_states;

    Optimizer_Adam(double lr = 0.0005, double dec = 1e-3, double eps = 1e-7, double b1 = 0.9, double b2 = 0.999)
        : learning_rate(lr), current_learning_rate(lr), decay(dec), epsilon(eps), beta1(b1), beta2(b2), step(0) {}

    void pre_update_params() {
        if (decay > 0.0) {
            current_learning_rate = learning_rate * (1.0 / (1.0 + decay * step));
        } else {
            current_learning_rate = learning_rate;
        }
    }

    void update_params(Dense& layer) {
        if (weights_momentum.find(&layer) == weights_momentum.end()) {
            weights_momentum[&layer] = Matrix(layer.weights.rows, layer.weights.cols, 0.0);
            weights_cache[&layer] = Matrix(layer.weights.rows, layer.weights.cols, 0.0);
            biases_momentum[&layer] = Matrix(layer.biases.rows, layer.biases.cols, 0.0);
            biases_cache[&layer] = Matrix(layer.biases.rows, layer.biases.cols, 0.0);
        }

        Matrix& w_mom = weights_momentum[&layer];
        Matrix& w_cac = weights_cache[&layer];
        Matrix& b_mom = biases_momentum[&layer];
        Matrix& b_cac = biases_cache[&layer];

        Eigen::Map<Eigen::MatrixXd> mapWeights(layer.weights.data.data(), layer.weights.rows, layer.weights.cols);
        Eigen::Map<const Eigen::MatrixXd> mapDweights(layer.dweights.data.data(), layer.dweights.rows, layer.dweights.cols);
        Eigen::Map<Eigen::MatrixXd> mapBiases(layer.biases.data.data(), layer.biases.rows, layer.biases.cols);
        Eigen::Map<const Eigen::MatrixXd> mapDbiases(layer.dbiases.data.data(), layer.dbiases.rows, layer.dbiases.cols);

        Eigen::Map<Eigen::MatrixXd> mapWMom(w_mom.data.data(), w_mom.rows, w_mom.cols);
        Eigen::Map<Eigen::MatrixXd> mapWCac(w_cac.data.data(), w_cac.rows, w_cac.cols);
        Eigen::Map<Eigen::MatrixXd> mapBMom(b_mom.data.data(), b_mom.rows, b_mom.cols);
        Eigen::Map<Eigen::MatrixXd> mapBCac(b_cac.data.data(), b_cac.rows, b_cac.cols);

        mapWMom = beta1 * mapWMom.array() + (1.0 - beta1) * mapDweights.array();
        mapBMom = beta1 * mapBMom.array() + (1.0 - beta1) * mapDbiases.array();

        double correction1 = 1.0 - std::pow(beta1, step + 1);
        Eigen::MatrixXd weights_momentum_corrected = mapWMom / correction1;
        Eigen::MatrixXd biases_momentum_corrected = mapBMom / correction1;

        mapWCac = beta2 * mapWCac.array() + (1.0 - beta2) * mapDweights.array().square();
        mapBCac = beta2 * mapBCac.array() + (1.0 - beta2) * mapDbiases.array().square();

        double correction2 = 1.0 - std::pow(beta2, step + 1);
        Eigen::MatrixXd weights_cache_corrected = mapWCac / correction2;
        Eigen::MatrixXd biases_cache_corrected = mapBCac / correction2;

        mapWeights.array() -= current_learning_rate * weights_momentum_corrected.array() / (weights_cache_corrected.array().sqrt() + epsilon);
        mapBiases.array() -= current_learning_rate * biases_momentum_corrected.array() / (biases_cache_corrected.array().sqrt() + epsilon);
    }

    void step_fp32_buffer(const void* key, float* h_p, const float* h_g,
                          float* d_p, const float* d_g, int n, bool use_gpu) {
        AdamBufferFP32& st = fp32_states[key];
        st.ensure(n, use_gpu);
        float lr = static_cast<float>(current_learning_rate);
        float b1 = static_cast<float>(beta1);
        float b2 = static_cast<float>(beta2);
        float eps = static_cast<float>(epsilon);
        float b1_t = std::pow(b1, static_cast<float>(step + 1));
        float b2_t = std::pow(b2, static_cast<float>(step + 1));

#if defined(USE_CUDA) && defined(__CUDACC__)
        if (use_gpu) {
            k_adam_update_fp32<<<cuda_grid_size(n), 256>>>(
                d_p, d_g, st.d_m, st.d_v, n, lr, b1, b2, b1_t, b2_t, eps
            );
            return;
        }
#endif
        for (int i = 0; i < n; ++i) {
            float gi = h_g[i];
            st.h_m[i] = b1 * st.h_m[i] + (1.0f - b1) * gi;
            st.h_v[i] = b2 * st.h_v[i] + (1.0f - b2) * gi * gi;
            float m_hat = st.h_m[i] / (1.0f - b1_t);
            float v_hat = st.h_v[i] / (1.0f - b2_t);
            h_p[i] -= lr * m_hat / (std::sqrt(v_hat) + eps);
        }
    }

    void update_params(Layer_Convolution& layer, bool use_gpu = false) {
        int w_n = static_cast<int>(layer.weights.numel());
        int b_n = static_cast<int>(layer.biases.size());
#ifdef USE_CUDA
        step_fp32_buffer(&layer.weights, layer.weights.data.data(), layer.dweights.data.data(),
                         layer.d_weights, layer.d_dweights, w_n, use_gpu);
        step_fp32_buffer(&layer.biases, layer.biases.data(), layer.dbiases.data(),
                         layer.d_biases, layer.d_dbiases, b_n, use_gpu);
#else
        step_fp32_buffer(&layer.weights, layer.weights.data.data(), layer.dweights.data.data(),
                         nullptr, nullptr, w_n, false);
        step_fp32_buffer(&layer.biases, layer.biases.data(), layer.dbiases.data(),
                         nullptr, nullptr, b_n, false);
#endif
    }

    void update_params(Layer_BatchNormalization4D& layer, bool use_gpu = false) {
        int c_n = layer.channels;
#ifdef USE_CUDA
        step_fp32_buffer(&layer.weights, layer.weights.data(), layer.dweights.data(),
                         layer.d_weights, layer.d_dweights, c_n, use_gpu);
        step_fp32_buffer(&layer.biases, layer.biases.data(), layer.dbiases.data(),
                         layer.d_biases, layer.d_dbiases, c_n, use_gpu);
#else
        step_fp32_buffer(&layer.weights, layer.weights.data(), layer.dweights.data(),
                         nullptr, nullptr, c_n, false);
        step_fp32_buffer(&layer.biases, layer.biases.data(), layer.dbiases.data(),
                         nullptr, nullptr, c_n, false);
#endif
    }

    void post_update_params() {
        step++;
    }
};