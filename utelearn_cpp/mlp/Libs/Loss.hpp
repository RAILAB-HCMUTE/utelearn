#pragma once
#include "Matrix.hpp"
#include <numeric>
#include <algorithm>
#include <vector>
#include <cmath>
#include <utility>

class Loss {
public:
    std::vector<void*> trainable_layers;

    // Set Remember Trainable Layer
    template<typename T>
    void remember_trainable_layers(const std::vector<T*>& layers) {
        trainable_layers.clear();
        for (auto layer : layers) {
            trainable_layers.push_back(static_cast<void*>(layer));
        }
    }

    // Regularization loss calculation
    double regularization_loss() const {
        double regularization_loss = 0.0;

        for (auto ptr : trainable_layers) {
            auto layer = static_cast<Layer_Dense_Regularization*>(ptr);

            Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapWeights(layer->weights.data.data(), layer->weights.rows, layer->weights.cols);
            // L1 regularization for weights
            if (layer->weights_regularizer_l1 > 0) {
                regularization_loss += layer->weights_regularizer_l1 * mapWeights.cwiseAbs().sum();
            }

            // L2 regularization for weights
            if (layer->weights_regularizer_l2 > 0) {
                regularization_loss += layer->weights_regularizer_l2 * mapWeights.array().square().sum();
            }

            Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapBiases(layer->biases.data.data(), layer->biases.rows, layer->biases.cols);
            // L1 regularization for biases
            if (layer->biases_regularizer_l1 > 0) {
                regularization_loss += layer->biases_regularizer_l1 * mapBiases.cwiseAbs().sum();
            }

            // L2 regularization for biases
            if (layer->biases_regularizer_l2 > 0) {
                regularization_loss += layer->biases_regularizer_l2 * mapBiases.array().square().sum();
            }
        }

        return regularization_loss;
    }

    virtual double forward(const Matrix& y_pred, const std::vector<int>& y_true) = 0;
    virtual std::vector<double> forward_samples(const Matrix& output, const std::vector<int>& y_true) = 0;

    // Calculate method supporting include_regularization
    double calculate(const Matrix& output, const std::vector<int>& y_true, bool include_regularization = false) {
        std::vector<double> sample_losses = forward_samples(output, y_true);
        double sum = std::accumulate(sample_losses.begin(), sample_losses.end(), 0.0);
        double data_loss = sum / sample_losses.size();

        if (!include_regularization) {
            return data_loss;
        }
        
        return data_loss + regularization_loss();
    }
};

class Loss_CategoricalCrossentropy : public Loss {
public:
    std::vector<double> forward_samples(const Matrix& y_pred, const std::vector<int>& y_true) override {
        int samples = y_pred.rows;
        std::vector<double> losses(samples);
        for (int i = 0; i < samples; ++i) {
            double conf = y_pred.at(i, y_true[i]);
            conf = std::clamp(conf, 1e-7, 1.0 - 1e-7);
            losses[i] = -std::log(conf);
        }
        return losses;
    }

    double forward(const Matrix& y_pred, const std::vector<int>& y_true) override {
        auto losses = forward_samples(y_pred, y_true);
        double sum = std::accumulate(losses.begin(), losses.end(), 0.0);
        return sum / losses.size();
    }

    void backward(const Matrix& dvalues, const std::vector<int>& y_true) {
        int samples = dvalues.rows;
        int labels = dvalues.cols;

        // Xử lý gradient cho Categorical Crossentropy tương ứng với Python[cite: 34]
    }
};

class Loss_MeanSquaredError : public Loss {
public:
    Matrix dinputs;

    std::vector<double> forward_samples(const Matrix& y_pred, const std::vector<int>& y_true) override {
        int samples = y_pred.rows;
        std::vector<double> losses(samples, 0.0);
        return losses;
    }

    double forward(const Matrix& y_pred, const std::vector<int>& y_true) override {
        return 0.0;
    }

    // Forward pass riêng cho MSE với Matrix dự đoán và thực tế[cite: 34]
    Matrix forward_matrix(const Matrix& y_pred, const Matrix& y_true) {
        int samples = y_pred.rows;
        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapPred(y_pred.data.data(), y_pred.rows, y_pred.cols);
        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapTrue(y_true.data.data(), y_true.rows, y_true.cols);
        
        Matrix sample_losses(samples, 1);
        Eigen::Map<Eigen::MatrixXd> mapLosses(sample_losses.data.data(), samples, 1);
        mapLosses = (mapTrue - mapPred).array().square().rowwise().mean();
        return sample_losses;
    }

    double calculate_matrix(const Matrix& y_pred, const Matrix& y_true, bool include_regularization = false) {
        int samples = y_pred.rows;
        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapPred(y_pred.data.data(), y_pred.rows, y_pred.cols);
        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapTrue(y_true.data.data(), y_true.rows, y_true.cols);
        
        double data_loss = (mapTrue - mapPred).array().square().mean();

        if (!include_regularization) {
            return data_loss;
        }
        return data_loss + regularization_loss();
    }

    void backward(const Matrix& dvalues, const Matrix& y_true) {
        int samples = dvalues.rows;
        int outputs = dvalues.cols;
        dinputs = Matrix(dvalues.rows, dvalues.cols);
        
        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapDvals(dvalues.data.data(), dvalues.rows, dvalues.cols);
        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapTrue(y_true.data.data(), y_true.rows, y_true.cols);
        Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapDinputs(dinputs.data.data(), dinputs.rows, dinputs.cols);
        
        // Calculate gradient & normalize
        mapDinputs = -2.0 * (mapTrue - mapDvals) / outputs;
        mapDinputs /= samples;
    }
};