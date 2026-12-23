#pragma once
#include "Matrix.hpp"
#include <random>
#include <utility>

class Dense {
public:
    Matrix weights;
    Matrix biases;
    Matrix inputs;
    Matrix output;
    Matrix dweights;
    Matrix dbiases;
    Matrix dinputs;
    bool use_gpu;

    Dense(int n_inputs, int n_neurons, bool gpu = false) 
        : weights(n_inputs, n_neurons), biases(1, n_neurons), use_gpu(gpu) {
        std::default_random_engine generator(42);
        std::normal_distribution<double> distribution(0.0, 1.0);
        
        for (int i = 0; i < weights.rows; ++i) {
            for (int j = 0; j < weights.cols; ++j) {
                weights.at(i, j) = 0.01 * distribution(generator);
            }
        }
    }

    void forward(const Matrix& inp) {
        inputs = inp;
        output = Matrix::matmul(inputs, weights, use_gpu);
        
        Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapOut(output.data.data(), output.rows, output.cols);
        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapBiases(biases.data.data(), biases.rows, biases.cols);
        mapOut.rowwise() += mapBiases.row(0);
    }

    void backward(const Matrix& dvalues) {
        dweights = Matrix::matmul(inputs.transpose(), dvalues, use_gpu);
        
        dbiases = Matrix(1, dvalues.cols, 0.0);
        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapDvals(dvalues.data.data(), dvalues.rows, dvalues.cols);
        Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapDbiases(dbiases.data.data(), dbiases.rows, dbiases.cols);
        mapDbiases.row(0) = mapDvals.colwise().sum();

        dinputs = Matrix::matmul(dvalues, weights.transpose(), use_gpu);
    }
};