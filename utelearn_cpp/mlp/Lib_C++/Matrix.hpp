#pragma once

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#endif

#include "Eigen/Dense"
#include <vector>
#include <stdexcept>
#include <iostream>
#include <cstdlib>

#ifdef USE_CUDA
#include <cuda_runtime.h>
#include <cublas_v2.h>

#ifndef CUDA_CHECK
#define CUDA_CHECK(call) do { \
    cudaError_t err = call; \
    if (err != cudaSuccess) { \
        std::cerr << "[CUDA ERROR] " << cudaGetErrorString(err) \
                  << " at " << __FILE__ << ":" << __LINE__ << std::endl; \
        std::exit(1); \
    } \
} while (0)
#endif

inline int cuda_grid_size(int n, int threads = 256) {
    return (n + threads - 1) / threads;
}
#endif

class Matrix {
public:
    int rows;
    int cols;
    std::vector<double> data;

#ifdef USE_CUDA
    double* d_data = nullptr;
    size_t d_capacity = 0;
#endif

    Matrix() : rows(0), cols(0) {}

    Matrix(int r, int c, double val = 0.0) : rows(r), cols(c), data(r * c, val) {}

    ~Matrix() {
#ifdef USE_CUDA
        if (d_data) {
            cudaFree(d_data);
            d_data = nullptr;
            d_capacity = 0;
        }
#endif
    }

    Matrix(const Matrix& other) : rows(other.rows), cols(other.cols), data(other.data) {}

    Matrix& operator=(const Matrix& other) {
        if (this == &other) return *this;
        rows = other.rows;
        cols = other.cols;
        data = other.data;
        return *this;
    }

    inline double& at(int r, int c) { return data[r * cols + c]; }
    inline const double& at(int r, int c) const { return data[r * cols + c]; }

    void to_gpu() {
#ifdef USE_CUDA
        size_t bytes = static_cast<size_t>(rows) * cols * sizeof(double);
        if (bytes == 0) return;
        if (!d_data || d_capacity < bytes) {
            if (d_data) cudaFree(d_data);
            CUDA_CHECK(cudaMalloc(&d_data, bytes));
            d_capacity = bytes;
        }
        CUDA_CHECK(cudaMemcpy(d_data, data.data(), bytes, cudaMemcpyHostToDevice));
#endif
    }

    void to_cpu() {
#ifdef USE_CUDA
        size_t bytes = static_cast<size_t>(rows) * cols * sizeof(double);
        if (d_data && bytes > 0) {
            CUDA_CHECK(cudaMemcpy(data.data(), d_data, bytes, cudaMemcpyDeviceToHost));
        }
#endif
    }

    Matrix transpose() const {
        Matrix result(cols, rows);
        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> a_map(data.data(), rows, cols);
        Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> res_map(result.data.data(), cols, rows);
        res_map = a_map.transpose();
        return result;
    }

#ifdef USE_CUDA
    static cublasHandle_t get_cublas_handle() {
        static cublasHandle_t handle = nullptr;
        if (!handle) {
            cublasCreate(&handle);
        }
        return handle;
    }
#endif

    static Matrix matmul(const Matrix& A, const Matrix& B, bool use_gpu = false) {
        if (A.cols != B.rows) {
            throw std::runtime_error("Matrix dimension mismatch for multiplication.");
        }
        Matrix result(A.rows, B.cols, 0.0);

#ifdef USE_CUDA
        if (use_gpu) {
            const_cast<Matrix&>(A).to_gpu();
            const_cast<Matrix&>(B).to_gpu();
            result.to_gpu();

            double alpha = 1.0;
            double beta = 0.0;
            cublasDgemm(get_cublas_handle(), CUBLAS_OP_N, CUBLAS_OP_N,
                        B.cols, A.rows, A.cols,
                        &alpha,
                        B.d_data, B.cols,
                        A.d_data, A.cols,
                        &beta,
                        result.d_data, B.cols);

            result.to_cpu();
            return result;
        }
#endif

        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapA(A.data.data(), A.rows, A.cols);
        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapB(B.data.data(), B.rows, B.cols);
        Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapRes(result.data.data(), result.rows, result.cols);

        mapRes = mapA * mapB;
        return result;
    }
};