#pragma once
#include "Matrix.hpp"
#include <vector>
#include <cmath>
#include <random>
#include <algorithm>
#include <stdexcept>
#include <iostream>

#if defined(USE_CUDA) && defined(__CUDACC__)
#include <device_launch_parameters.h>

__global__ void k_conv2d_forward(const float* x, const float* w, const float* b, float* y,
                                 int B, int Cin, int H, int W, int Cout, int Hout, int Wout,
                                 int K, int stride, int pad) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * Cout * Hout * Wout;
    if (idx >= total) return;

    int ow = idx % Wout;
    int tmp = idx / Wout;
    int oh = tmp % Hout;
    tmp /= Hout;
    int oc = tmp % Cout;
    int n = tmp / Cout;

    float sum = b[oc];
    int KK = K * K;
    for (int ic = 0; ic < Cin; ++ic) {
        int x_base = (n * Cin + ic) * H;
        int w_base = (oc * Cin + ic) * KK;
        for (int kh = 0; kh < K; ++kh) {
            int ih = oh * stride + kh - pad;
            if (ih < 0 || ih >= H) continue;
            for (int kw = 0; kw < K; ++kw) {
                int iw = ow * stride + kw - pad;
                if (iw < 0 || iw >= W) continue;
                sum += x[(x_base + ih) * W + iw] * w[w_base + kh * K + kw];
            }
        }
    }
    y[idx] = sum;
}

__global__ void k_conv2d_backward_weights(const float* x, const float* dy, float* dw,
                                          int B, int Cin, int H, int W, int Cout, int Hout, int Wout,
                                          int K, int stride, int pad) {
    int KK = K * K;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = Cout * Cin * KK;
    if (idx >= total) return;

    int kw = idx % K;
    int tmp = idx / K;
    int kh = tmp % K;
    tmp /= K;
    int ic = tmp % Cin;
    int oc = tmp / Cin;

    float sum = 0.0f;
    for (int n = 0; n < B; ++n) {
        int x_base = (n * Cin + ic) * H;
        int y_base = (n * Cout + oc) * Hout;
        for (int oh = 0; oh < Hout; ++oh) {
            int ih = oh * stride + kh - pad;
            if (ih < 0 || ih >= H) continue;
            for (int ow = 0; ow < Wout; ++ow) {
                int iw = ow * stride + kw - pad;
                if (iw < 0 || iw >= W) continue;
                sum += dy[(y_base + oh) * Wout + ow] * x[(x_base + ih) * W + iw];
            }
        }
    }
    dw[idx] = sum;
}

__global__ void k_conv2d_backward_bias(const float* dy, float* db, int B, int Cout, int Hout, int Wout) {
    int oc = blockIdx.x;
    if (oc >= Cout) return;
    __shared__ float sdata[256];
    int tid = threadIdx.x;
    int HW = Hout * Wout;
    int total = B * HW;
    float sum = 0.0f;
    for (int i = tid; i < total; i += blockDim.x) {
        int n = i / HW;
        int hw = i % HW;
        sum += dy[(n * Cout + oc) * HW + hw];
    }
    sdata[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) db[oc] = sdata[0];
}

__global__ void k_conv2d_backward_input(const float* dy, const float* w, float* dx,
                                        int B, int Cin, int H, int W, int Cout, int Hout, int Wout,
                                        int K, int stride, int pad) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * Cin * H * W;
    if (idx >= total) return;

    int iw = idx % W;
    int tmp = idx / W;
    int ih = tmp % H;
    tmp /= H;
    int ic = tmp % Cin;
    int n = tmp / Cin;

    float sum = 0.0f;
    int KK = K * K;
    for (int oc = 0; oc < Cout; ++oc) {
        int y_base = (n * Cout + oc) * Hout;
        int w_base = (oc * Cin + ic) * KK;
        for (int kh = 0; kh < K; ++kh) {
            int oh_num = ih + pad - kh;
            if (oh_num < 0 || oh_num % stride != 0) continue;
            int oh = oh_num / stride;
            if (oh >= Hout) continue;
            for (int kw = 0; kw < K; ++kw) {
                int ow_num = iw + pad - kw;
                if (ow_num < 0 || ow_num % stride != 0) continue;
                int ow = ow_num / stride;
                if (ow >= Wout) continue;
                sum += dy[(y_base + oh) * Wout + ow] * w[w_base + kh * K + kw];
            }
        }
    }
    dx[idx] = sum;
}

__global__ void k_maxpool_forward(const float* x, float* y, int* argmax,
                                  int B, int C, int H, int W, int Hout, int Wout,
                                  int pool_size, int stride) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = B * C * Hout * Wout;
    if (idx >= total) return;

    int ow = idx % Wout;
    int tmp = idx / Wout;
    int oh = tmp % Hout;
    tmp /= Hout;
    int c = tmp % C;
    int n = tmp / C;

    int base = (n * C + c) * H * W;
    int r_start = oh * stride;
    int c_start = ow * stride;

    float best_v = -1e30f;
    int best_i = base + r_start * W + c_start;
    for (int pr = 0; pr < pool_size; ++pr) {
        for (int pc = 0; pc < pool_size; ++pc) {
            int cur_i = base + (r_start + pr) * W + (c_start + pc);
            float v = x[cur_i];
            if (v > best_v) {
                best_v = v;
                best_i = cur_i;
            }
        }
    }
    y[idx] = best_v;
    argmax[idx] = best_i;
}

__global__ void k_maxpool_backward(const float* dy, const int* argmax, float* dx, int total_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < total_out) {
        atomicAdd(&dx[argmax[idx]], dy[idx]);
    }
}

__global__ void k_bn4d_stats(const float* x, float* b_mean, float* b_var,
                             float* r_mean, float* r_var,
                             int B, int C, int H, int W, float momentum) {
    int c = blockIdx.x;
    if (c >= C) return;
    __shared__ float s_sum[256];
    __shared__ float s_sq[256];

    int tid = threadIdx.x;
    int HW = H * W;
    int N = B * HW;

    float sum = 0.0f, sq = 0.0f;
    for (int i = tid; i < N; i += blockDim.x) {
        int n = i / HW;
        int hw = i % HW;
        float v = x[(n * C + c) * HW + hw];
        sum += v;
        sq += v * v;
    }
    s_sum[tid] = sum;
    s_sq[tid] = sq;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_sum[tid] += s_sum[tid + s];
            s_sq[tid] += s_sq[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        float mean = s_sum[0] / N;
        float var = fmaxf(s_sq[0] / N - mean * mean, 0.0f);
        b_mean[c] = mean;
        b_var[c] = var;
        r_mean[c] = momentum * r_mean[c] + (1.0f - momentum) * mean;
        r_var[c] = momentum * r_var[c] + (1.0f - momentum) * var;
    }
}

__global__ void k_bn4d_forward_apply(const float* x, const float* gamma, const float* beta,
                                   const float* mean, const float* var,
                                   float* x_norm, float* y,
                                   int B, int C, int H, int W, float eps) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int HW = H * W;
    int total = B * C * HW;
    if (idx >= total) return;

    int c = (idx / HW) % C;
    float xn = (x[idx] - mean[c]) / sqrtf(var[c] + eps);
    x_norm[idx] = xn;
    y[idx] = gamma[c] * xn + beta[c];
}

__global__ void k_bn4d_backward_params(const float* dy, const float* x_norm,
                                       float* dgamma, float* dbeta,
                                       int B, int C, int H, int W) {
    int c = blockIdx.x;
    if (c >= C) return;
    __shared__ float s_dg[256];
    __shared__ float s_db[256];

    int tid = threadIdx.x;
    int HW = H * W;
    int N = B * HW;
    float dg = 0.0f, db = 0.0f;
    for (int i = tid; i < N; i += blockDim.x) {
        int n = i / HW;
        int hw = i % HW;
        int idx = (n * C + c) * HW + hw;
        dg += dy[idx] * x_norm[idx];
        db += dy[idx];
    }
    s_dg[tid] = dg;
    s_db[tid] = db;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            s_dg[tid] += s_dg[tid + s];
            s_db[tid] += s_db[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        dgamma[c] = s_dg[0];
        dbeta[c] = s_db[0];
    }
}

__global__ void k_bn4d_backward_input(const float* dy, const float* x_norm,
                                      const float* gamma, const float* var,
                                      const float* dgamma, const float* dbeta,
                                      float* dx, int B, int C, int H, int W, float eps) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int HW = H * W;
    int total = B * C * HW;
    if (idx >= total) return;

    int c = (idx / HW) % C;
    float N = static_cast<float>(B * HW);
    float inv_std = 1.0f / sqrtf(var[c] + eps);
    dx[idx] = (gamma[c] * inv_std / N) * (N * dy[idx] - dbeta[c] - x_norm[idx] * dgamma[c]);
}
#endif

struct Tensor4D {
    int n = 0, c = 0, h = 0, w = 0;
    std::vector<float> data;

#ifdef USE_CUDA
    float* d_data = nullptr;
    size_t d_capacity = 0;
#endif

    Tensor4D() = default;
    Tensor4D(int n_, int c_, int h_, int w_, float val = 0.0f)
        : n(n_), c(c_), h(h_), w(w_), data(static_cast<size_t>(n_) * c_ * h_ * w_, val) {}

    ~Tensor4D() {
#ifdef USE_CUDA
        if (d_data) {
            cudaFree(d_data);
            d_data = nullptr;
            d_capacity = 0;
        }
#endif
    }

    Tensor4D(const Tensor4D& other)
        : n(other.n), c(other.c), h(other.h), w(other.w), data(other.data) {
#ifdef USE_CUDA
        size_t elems = other.numel();
        if (other.d_data && elems > 0) {
            ensure_gpu(elems);
            CUDA_CHECK(cudaMemcpy(d_data, other.d_data, elems * sizeof(float), cudaMemcpyDeviceToDevice));
        }
#endif
    }

    Tensor4D& operator=(const Tensor4D& other) {
        if (this == &other) return *this;
        n = other.n; c = other.c; h = other.h; w = other.w;
        data = other.data;
#ifdef USE_CUDA
        size_t elems = other.numel();
        if (other.d_data && elems > 0) {
            ensure_gpu(elems);
            CUDA_CHECK(cudaMemcpy(d_data, other.d_data, elems * sizeof(float), cudaMemcpyDeviceToDevice));
        }
#endif
        return *this;
    }

    inline size_t numel() const {
        return static_cast<size_t>(n) * c * h * w;
    }

    inline float& at(int i, int j, int k, int l) {
        return data[((i * c + j) * h + k) * w + l];
    }

    inline const float& at(int i, int j, int k, int l) const {
        return data[((i * c + j) * h + k) * w + l];
    }

    void resize_cpu(int n_, int c_, int h_, int w_, float val = 0.0f) {
        n = n_; c = c_; h = h_; w = w_;
        data.assign(numel(), val);
    }

    void ensure_gpu(size_t elements) {
#ifdef USE_CUDA
        if (elements == 0) return;
        if (!d_data || d_capacity < elements) {
            if (d_data) cudaFree(d_data);
            CUDA_CHECK(cudaMalloc(&d_data, elements * sizeof(float)));
            d_capacity = elements;
        }
#endif
    }

    void resize_gpu(int n_, int c_, int h_, int w_) {
        n = n_; c = c_; h = h_; w = w_;
        ensure_gpu(numel());
    }

    void load_batch_from_host(const float* host_ptr, int n_, int c_, int h_, int w_, bool use_gpu) {
        n = n_; c = c_; h = h_; w = w_;
        size_t elems = numel();
#ifdef USE_CUDA
        if (use_gpu) {
            ensure_gpu(elems);
            CUDA_CHECK(cudaMemcpy(d_data, host_ptr, elems * sizeof(float), cudaMemcpyHostToDevice));
            return;
        }
#endif
        data.assign(host_ptr, host_ptr + elems);
    }

    void to_gpu() {
#ifdef USE_CUDA
        size_t elems = numel();
        if (elems == 0) return;
        ensure_gpu(elems);
        if (data.size() < elems) data.resize(elems, 0.0f);
        CUDA_CHECK(cudaMemcpy(d_data, data.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
#endif
    }

    void to_cpu() {
#ifdef USE_CUDA
        size_t elems = numel();
        if (d_data && elems > 0) {
            if (data.size() < elems) data.resize(elems, 0.0f);
            CUDA_CHECK(cudaMemcpy(data.data(), d_data, elems * sizeof(float), cudaMemcpyDeviceToHost));
        }
#endif
    }
};

inline Tensor4D matrix_to_tensor(const Matrix& m, size_t batch, size_t channels, size_t height, size_t width) {
    Tensor4D t(static_cast<int>(batch), static_cast<int>(channels), static_cast<int>(height), static_cast<int>(width));
    size_t total_elements = batch * channels * height * width;
    for (size_t i = 0; i < total_elements; ++i) {
        t.data[i] = static_cast<float>(m.data[i]);
    }
    return t;
}

class Layer_Convolution {
public:
    int n_filters, filter_size, channels, stride, padding;
    Tensor4D weights;
    std::vector<float> biases;
    Tensor4D inputs, inputs_padded, output;
    Tensor4D dweights, dinputs;
    std::vector<float> dbiases;

#ifdef USE_CUDA
    const float* d_in_ptr = nullptr;
    float* d_weights = nullptr;
    float* d_biases = nullptr;
    float* d_dweights = nullptr;
    float* d_dbiases = nullptr;
#endif

    Layer_Convolution(int n_filters, int filter_size, int channels, int stride = 1, int padding = 0, unsigned int seed = 42)
        : n_filters(n_filters), filter_size(filter_size), channels(channels),
          stride(stride), padding(padding),
          weights(n_filters, channels, filter_size, filter_size),
          biases(n_filters, 0.0f),
          dweights(n_filters, channels, filter_size, filter_size),
          dbiases(n_filters, 0.0f) {

        float stddev = std::sqrt(2.0f / static_cast<float>(channels * filter_size * filter_size));
        std::mt19937 gen(seed);
        std::normal_distribution<float> dist(0.0f, stddev);
        for (auto& w : weights.data) w = dist(gen);

#ifdef USE_CUDA
        size_t w_bytes = weights.numel() * sizeof(float);
        size_t b_bytes = static_cast<size_t>(n_filters) * sizeof(float);
        CUDA_CHECK(cudaMalloc(&d_weights, w_bytes));
        CUDA_CHECK(cudaMalloc(&d_biases, b_bytes));
        CUDA_CHECK(cudaMalloc(&d_dweights, w_bytes));
        CUDA_CHECK(cudaMalloc(&d_dbiases, b_bytes));
        sync_weights_to_gpu();
#endif
    }

    ~Layer_Convolution() {
#ifdef USE_CUDA
        if (d_weights) cudaFree(d_weights);
        if (d_biases) cudaFree(d_biases);
        if (d_dweights) cudaFree(d_dweights);
        if (d_dbiases) cudaFree(d_dbiases);
#endif
    }

    Layer_Convolution(const Layer_Convolution&) = delete;
    Layer_Convolution& operator=(const Layer_Convolution&) = delete;

    void sync_weights_to_gpu() {
#ifdef USE_CUDA
        CUDA_CHECK(cudaMemcpy(d_weights, weights.data.data(), weights.numel() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_biases, biases.data(), n_filters * sizeof(float), cudaMemcpyHostToDevice));
#endif
    }

    void sync_weights_to_cpu() {
#ifdef USE_CUDA
        CUDA_CHECK(cudaMemcpy(weights.data.data(), d_weights, weights.numel() * sizeof(float), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(biases.data(), d_biases, n_filters * sizeof(float), cudaMemcpyDeviceToHost));
#endif
    }

    void forward(const Tensor4D& in, bool use_gpu = false) {
        int batch_size = in.n, h_in = in.h, w_in = in.w;
        int h_out = (h_in - filter_size + 2 * padding) / stride + 1;
        int w_out = (w_in - filter_size + 2 * padding) / stride + 1;

#if defined(USE_CUDA) && defined(__CUDACC__)
        if (use_gpu) {
            d_in_ptr = in.d_data;
            inputs.n = in.n; inputs.c = in.c; inputs.h = in.h; inputs.w = in.w;
            output.resize_gpu(batch_size, n_filters, h_out, w_out);
            int total = batch_size * n_filters * h_out * w_out;
            k_conv2d_forward<<<cuda_grid_size(total), 256>>>(
                d_in_ptr, d_weights, d_biases, output.d_data,
                batch_size, channels, h_in, w_in, n_filters, h_out, w_out,
                filter_size, stride, padding
            );
            return;
        }
#endif

        inputs = in;
        if (padding > 0) {
            inputs_padded = Tensor4D(batch_size, channels, h_in + 2 * padding, w_in + 2 * padding, 0.0f);
            for (int b = 0; b < batch_size; ++b)
                for (int ch = 0; ch < channels; ++ch)
                    for (int r = 0; r < h_in; ++r)
                        for (int c = 0; c < w_in; ++c)
                            inputs_padded.at(b, ch, r + padding, c + padding) = in.at(b, ch, r, c);
        } else {
            inputs_padded = in;
        }

        output = Tensor4D(batch_size, n_filters, h_out, w_out, 0.0f);
        for (int b = 0; b < batch_size; ++b) {
            for (int f = 0; f < n_filters; ++f) {
                float bias = biases[f];
                for (int i = 0; i < h_out; ++i) {
                    int r_start = i * stride;
                    for (int j = 0; j < w_out; ++j) {
                        int c_start = j * stride;
                        float sum = bias;
                        for (int ch = 0; ch < channels; ++ch) {
                            for (int kr = 0; kr < filter_size; ++kr) {
                                for (int kc = 0; kc < filter_size; ++kc) {
                                    sum += inputs_padded.at(b, ch, r_start + kr, c_start + kc) *
                                           weights.at(f, ch, kr, kc);
                                }
                            }
                        }
                        output.at(b, f, i, j) = sum;
                    }
                }
            }
        }
    }

    void backward(const Tensor4D& dvalues, bool use_gpu = false, bool compute_dinputs = true) {
        int batch_size = dvalues.n, h_out = dvalues.h, w_out = dvalues.w;

#if defined(USE_CUDA) && defined(__CUDACC__)
        if (use_gpu) {
            int w_total = n_filters * channels * filter_size * filter_size;
            k_conv2d_backward_weights<<<cuda_grid_size(w_total), 256>>>(
                d_in_ptr, dvalues.d_data, d_dweights,
                batch_size, channels, inputs.h, inputs.w, n_filters, h_out, w_out,
                filter_size, stride, padding
            );
            k_conv2d_backward_bias<<<n_filters, 256>>>(
                dvalues.d_data, d_dbiases, batch_size, n_filters, h_out, w_out
            );
            if (compute_dinputs) {
                dinputs.resize_gpu(batch_size, channels, inputs.h, inputs.w);
                int in_total = batch_size * channels * inputs.h * inputs.w;
                k_conv2d_backward_input<<<cuda_grid_size(in_total), 256>>>(
                    dvalues.d_data, d_weights, dinputs.d_data,
                    batch_size, channels, inputs.h, inputs.w, n_filters, h_out, w_out,
                    filter_size, stride, padding
                );
            }
            return;
        }
#endif

        std::fill(dbiases.begin(), dbiases.end(), 0.0f);
        std::fill(dweights.data.begin(), dweights.data.end(), 0.0f);
        Tensor4D dinputs_padded(batch_size, channels, inputs_padded.h, inputs_padded.w, 0.0f);

        for (int b = 0; b < batch_size; ++b) {
            for (int f = 0; f < n_filters; ++f) {
                for (int i = 0; i < h_out; ++i) {
                    int r_start = i * stride;
                    for (int j = 0; j < w_out; ++j) {
                        int c_start = j * stride;
                        float dv = dvalues.at(b, f, i, j);
                        dbiases[f] += dv;
                        for (int ch = 0; ch < channels; ++ch) {
                            for (int kr = 0; kr < filter_size; ++kr) {
                                for (int kc = 0; kc < filter_size; ++kc) {
                                    dweights.at(f, ch, kr, kc) += inputs_padded.at(b, ch, r_start + kr, c_start + kc) * dv;
                                    if (compute_dinputs) {
                                        dinputs_padded.at(b, ch, r_start + kr, c_start + kc) += weights.at(f, ch, kr, kc) * dv;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        if (!compute_dinputs) return;
        if (padding > 0) {
            dinputs = Tensor4D(batch_size, channels, inputs.h, inputs.w, 0.0f);
            for (int b = 0; b < batch_size; ++b)
                for (int ch = 0; ch < channels; ++ch)
                    for (int r = 0; r < inputs.h; ++r)
                        for (int c = 0; c < inputs.w; ++c)
                            dinputs.at(b, ch, r, c) = dinputs_padded.at(b, ch, r + padding, c + padding);
        } else {
            dinputs = dinputs_padded;
        }
    }
};

class Layer_MaxPooling {
public:
    int pool_size, stride;
    Tensor4D inputs, output, dinputs;
    std::vector<int> max_indices;

#ifdef USE_CUDA
    int* d_max_indices = nullptr;
    size_t d_max_cap = 0;
#endif

    Layer_MaxPooling(int pool_size = 2, int stride = 2) : pool_size(pool_size), stride(stride) {}

    ~Layer_MaxPooling() {
#ifdef USE_CUDA
        if (d_max_indices) cudaFree(d_max_indices);
#endif
    }

    Layer_MaxPooling(const Layer_MaxPooling&) = delete;
    Layer_MaxPooling& operator=(const Layer_MaxPooling&) = delete;

    void forward(const Tensor4D& in, bool use_gpu = false) {
        int batch_size = in.n, channels = in.c;
        int h_out = (in.h - pool_size) / stride + 1;
        int w_out = (in.w - pool_size) / stride + 1;

#if defined(USE_CUDA) && defined(__CUDACC__)
        if (use_gpu) {
            inputs.n = in.n; inputs.c = in.c; inputs.h = in.h; inputs.w = in.w;
            output.resize_gpu(batch_size, channels, h_out, w_out);
            size_t total = static_cast<size_t>(batch_size) * channels * h_out * w_out;
            if (!d_max_indices || d_max_cap < total) {
                if (d_max_indices) cudaFree(d_max_indices);
                CUDA_CHECK(cudaMalloc(&d_max_indices, total * sizeof(int)));
                d_max_cap = total;
            }
            k_maxpool_forward<<<cuda_grid_size(static_cast<int>(total)), 256>>>(
                in.d_data, output.d_data, d_max_indices,
                batch_size, channels, in.h, in.w, h_out, w_out, pool_size, stride
            );
            return;
        }
#endif

        inputs = in;
        output = Tensor4D(batch_size, channels, h_out, w_out, 0.0f);
        max_indices.assign(batch_size * channels * h_out * w_out, 0);

        for (int b = 0; b < batch_size; ++b) {
            for (int ch = 0; ch < channels; ++ch) {
                for (int i = 0; i < h_out; ++i) {
                    int r_start = i * stride;
                    for (int j = 0; j < w_out; ++j) {
                        int c_start = j * stride;
                        float max_v = -1e30f;
                        int max_idx = 0;
                        for (int pr = 0; pr < pool_size; ++pr) {
                            for (int pc = 0; pc < pool_size; ++pc) {
                                int cur_r = r_start + pr, cur_c = c_start + pc;
                                float v = in.at(b, ch, cur_r, cur_c);
                                if (v > max_v) { max_v = v; max_idx = cur_r * in.w + cur_c; }
                            }
                        }
                        output.at(b, ch, i, j) = max_v;
                        max_indices[((b * channels + ch) * h_out + i) * w_out + j] = max_idx;
                    }
                }
            }
        }
    }

    void backward(const Tensor4D& dvalues, bool use_gpu = false) {
#if defined(USE_CUDA) && defined(__CUDACC__)
        if (use_gpu) {
            dinputs.resize_gpu(inputs.n, inputs.c, inputs.h, inputs.w);
            CUDA_CHECK(cudaMemset(dinputs.d_data, 0, dinputs.numel() * sizeof(float)));
            int total_out = static_cast<int>(dvalues.numel());
            k_maxpool_backward<<<cuda_grid_size(total_out), 256>>>(
                dvalues.d_data, d_max_indices, dinputs.d_data, total_out
            );
            return;
        }
#endif

        dinputs = Tensor4D(inputs.n, inputs.c, inputs.h, inputs.w, 0.0f);
        for (int b = 0; b < dvalues.n; ++b) {
            for (int ch = 0; ch < dvalues.c; ++ch) {
                for (int i = 0; i < dvalues.h; ++i) {
                    for (int j = 0; j < dvalues.w; ++j) {
                        int out_idx = ((b * dvalues.c + ch) * dvalues.h + i) * dvalues.w + j;
                        int flat_in_idx = max_indices[out_idx];
                        dinputs.at(b, ch, flat_in_idx / inputs.w, flat_in_idx % inputs.w) += dvalues.at(b, ch, i, j);
                    }
                }
            }
        }
    }
};

class Layer_Flatten {
public:
    Tensor4D in_shape;
    Matrix output;
    Tensor4D dinputs;

    void forward(const Tensor4D& in) {
        in_shape = in;
        output = Matrix(in.n, in.c * in.h * in.w);
        for (size_t i = 0; i < in.data.size(); ++i) {
            output.data[i] = static_cast<double>(in.data[i]);
        }
    }

    void backward(const Matrix& dvalues) {
        dinputs = Tensor4D(in_shape.n, in_shape.c, in_shape.h, in_shape.w);
        for (size_t i = 0; i < dvalues.data.size(); ++i) {
            dinputs.data[i] = static_cast<float>(dvalues.data[i]);
        }
    }
};

class Layer_BatchNormalization4D {
public:
    int channels;
    float momentum, epsilon;
    std::vector<float> weights, biases, running_mean, running_var, dweights, dbiases, batch_mean, batch_var;
    Tensor4D output, inputs, x_norm, dinputs;

#ifdef USE_CUDA
    float *d_weights = nullptr, *d_biases = nullptr;
    float *d_running_mean = nullptr, *d_running_var = nullptr;
    float *d_dweights = nullptr, *d_dbiases = nullptr;
    float *d_batch_mean = nullptr, *d_batch_var = nullptr;
#endif

    Layer_BatchNormalization4D(int channels, float momentum = 0.9f, float epsilon = 1e-5f)
        : channels(channels), momentum(momentum), epsilon(epsilon),
          weights(channels, 1.0f), biases(channels, 0.0f),
          running_mean(channels, 0.0f), running_var(channels, 1.0f),
          dweights(channels, 0.0f), dbiases(channels, 0.0f),
          batch_mean(channels, 0.0f), batch_var(channels, 0.0f) {
#ifdef USE_CUDA
        size_t bytes = static_cast<size_t>(channels) * sizeof(float);
        CUDA_CHECK(cudaMalloc(&d_weights, bytes));
        CUDA_CHECK(cudaMalloc(&d_biases, bytes));
        CUDA_CHECK(cudaMalloc(&d_running_mean, bytes));
        CUDA_CHECK(cudaMalloc(&d_running_var, bytes));
        CUDA_CHECK(cudaMalloc(&d_dweights, bytes));
        CUDA_CHECK(cudaMalloc(&d_dbiases, bytes));
        CUDA_CHECK(cudaMalloc(&d_batch_mean, bytes));
        CUDA_CHECK(cudaMalloc(&d_batch_var, bytes));
        sync_to_gpu();
#endif
    }

    ~Layer_BatchNormalization4D() {
#ifdef USE_CUDA
        if (d_weights) cudaFree(d_weights);
        if (d_biases) cudaFree(d_biases);
        if (d_running_mean) cudaFree(d_running_mean);
        if (d_running_var) cudaFree(d_running_var);
        if (d_dweights) cudaFree(d_dweights);
        if (d_dbiases) cudaFree(d_dbiases);
        if (d_batch_mean) cudaFree(d_batch_mean);
        if (d_batch_var) cudaFree(d_batch_var);
#endif
    }

    Layer_BatchNormalization4D(const Layer_BatchNormalization4D&) = delete;
    Layer_BatchNormalization4D& operator=(const Layer_BatchNormalization4D&) = delete;

    void sync_to_gpu() {
#ifdef USE_CUDA
        size_t bytes = static_cast<size_t>(channels) * sizeof(float);
        CUDA_CHECK(cudaMemcpy(d_weights, weights.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_biases, biases.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_running_mean, running_mean.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_running_var, running_var.data(), bytes, cudaMemcpyHostToDevice));
#endif
    }

    void sync_to_cpu() {
#ifdef USE_CUDA
        size_t bytes = static_cast<size_t>(channels) * sizeof(float);
        CUDA_CHECK(cudaMemcpy(weights.data(), d_weights, bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(biases.data(), d_biases, bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(running_mean.data(), d_running_mean, bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(running_var.data(), d_running_var, bytes, cudaMemcpyDeviceToHost));
#endif
    }

    void forward(const Tensor4D& in, bool training = true, bool use_gpu = false) {
#if defined(USE_CUDA) && defined(__CUDACC__)
        if (use_gpu) {
            inputs.n = in.n; inputs.c = in.c; inputs.h = in.h; inputs.w = in.w;
            output.resize_gpu(in.n, in.c, in.h, in.w);
            x_norm.resize_gpu(in.n, in.c, in.h, in.w);
            int total = static_cast<int>(in.numel());
            if (training) {
                k_bn4d_stats<<<channels, 256>>>(
                    in.d_data, d_batch_mean, d_batch_var, d_running_mean, d_running_var,
                    in.n, in.c, in.h, in.w, momentum
                );
                k_bn4d_forward_apply<<<cuda_grid_size(total), 256>>>(
                    in.d_data, d_weights, d_biases, d_batch_mean, d_batch_var,
                    x_norm.d_data, output.d_data, in.n, in.c, in.h, in.w, epsilon
                );
            } else {
                k_bn4d_forward_apply<<<cuda_grid_size(total), 256>>>(
                    in.d_data, d_weights, d_biases, d_running_mean, d_running_var,
                    x_norm.d_data, output.d_data, in.n, in.c, in.h, in.w, epsilon
                );
            }
            return;
        }
#endif

        inputs = in;
        int N = in.n * in.h * in.w;
        output = Tensor4D(in.n, in.c, in.h, in.w);
        x_norm = Tensor4D(in.n, in.c, in.h, in.w);

        for (int ch = 0; ch < channels; ++ch) {
            float mean = 0.0f, var = 0.0f;
            if (training) {
                float sum = 0.0f;
                for (int b = 0; b < in.n; ++b)
                    for (int i = 0; i < in.h; ++i)
                        for (int j = 0; j < in.w; ++j)
                            sum += in.at(b, ch, i, j);
                mean = sum / N;

                float var_sum = 0.0f;
                for (int b = 0; b < in.n; ++b)
                    for (int i = 0; i < in.h; ++i)
                        for (int j = 0; j < in.w; ++j) {
                            float diff = in.at(b, ch, i, j) - mean;
                            var_sum += diff * diff;
                        }
                var = var_sum / N;

                running_mean[ch] = momentum * running_mean[ch] + (1.0f - momentum) * mean;
                running_var[ch] = momentum * running_var[ch] + (1.0f - momentum) * var;
                batch_mean[ch] = mean;
                batch_var[ch] = var;
            } else {
                mean = running_mean[ch];
                var = running_var[ch];
            }

            float inv_std = 1.0f / std::sqrt(var + epsilon);
            float gamma = weights[ch], beta = biases[ch];

            for (int b = 0; b < in.n; ++b)
                for (int i = 0; i < in.h; ++i)
                    for (int j = 0; j < in.w; ++j) {
                        float norm = (in.at(b, ch, i, j) - mean) * inv_std;
                        x_norm.at(b, ch, i, j) = norm;
                        output.at(b, ch, i, j) = gamma * norm + beta;
                    }
        }
    }

    void backward(const Tensor4D& dvalues, bool use_gpu = false) {
#if defined(USE_CUDA) && defined(__CUDACC__)
        if (use_gpu) {
            dinputs.resize_gpu(dvalues.n, dvalues.c, dvalues.h, dvalues.w);
            int total = static_cast<int>(dvalues.numel());
            k_bn4d_backward_params<<<channels, 256>>>(
                dvalues.d_data, x_norm.d_data, d_dweights, d_dbiases,
                dvalues.n, dvalues.c, dvalues.h, dvalues.w
            );
            k_bn4d_backward_input<<<cuda_grid_size(total), 256>>>(
                dvalues.d_data, x_norm.d_data, d_weights, d_batch_var,
                d_dweights, d_dbiases, dinputs.d_data,
                dvalues.n, dvalues.c, dvalues.h, dvalues.w, epsilon
            );
            return;
        }
#endif

        int N = dvalues.n * dvalues.h * dvalues.w;
        dinputs = Tensor4D(dvalues.n, dvalues.c, dvalues.h, dvalues.w);
        for (int ch = 0; ch < channels; ++ch) {
            float dgamma = 0.0f, dbeta = 0.0f;
            for (int b = 0; b < dvalues.n; ++b)
                for (int i = 0; i < dvalues.h; ++i)
                    for (int j = 0; j < dvalues.w; ++j) {
                        dgamma += dvalues.at(b, ch, i, j) * x_norm.at(b, ch, i, j);
                        dbeta += dvalues.at(b, ch, i, j);
                    }
            dweights[ch] = dgamma;
            dbiases[ch] = dbeta;

            float inv_std = 1.0f / std::sqrt(batch_var[ch] + epsilon);
            float gamma = weights[ch];

            for (int b = 0; b < dvalues.n; ++b)
                for (int i = 0; i < dvalues.h; ++i)
                    for (int j = 0; j < dvalues.w; ++j) {
                        float dv = dvalues.at(b, ch, i, j);
                        float x_hat = x_norm.at(b, ch, i, j);
                        dinputs.at(b, ch, i, j) = (gamma * inv_std / N) * (N * dv - dbeta - x_hat * dgamma);
                    }
        }
    }
};