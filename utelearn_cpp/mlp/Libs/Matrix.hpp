#pragma once
#include "Eigen/Dense"
#include <vector>
#include <stdexcept>

class Matrix {
public:
    int rows;
    int cols;
    std::vector<double> data; // Kept as std::vector for flat .data[i] compatibility with Dense.hpp[cite: 6]

    Matrix() : rows(0), cols(0) {}
    
    Matrix(int r, int c, double val = 0.0) : rows(r), cols(c), data(r * c, val) {}

    inline double& at(int r, int c) { return data[r * cols + c]; }
    inline const double& at(int r, int c) const { return data[r * cols + c]; }

    Matrix transpose() const {
        Matrix result(cols, rows);
        // Explicitly specify RowMajor storage order to match std::vector[cite: 6]
        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> a_map(data.data(), rows, cols);
        Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> res_map(result.data.data(), cols, rows);
        res_map = a_map.transpose();
        return result;
    }

    static Matrix matmul(const Matrix& A, const Matrix& B) {
        if (A.cols != B.rows) {
            throw std::runtime_error("Matrix dimension mismatch for multiplication.");
        }
        Matrix result(A.rows, B.cols, 0.0);
        
        // Explicitly specify RowMajor for zero-copy mapping with correct layout[cite: 6]
        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapA(A.data.data(), A.rows, A.cols);
        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapB(B.data.data(), B.rows, B.cols);
        Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapRes(result.data.data(), result.rows, result.cols);

        mapRes = mapA * mapB;
        return result;
    }
};