#pragma once
#include "Matrix.hpp"
#include "Loss.hpp"
#include <cmath>
#include <algorithm>
#include <vector>

class Activation_Linear {
public:
    Matrix inputs;
    Matrix output;
    Matrix dinputs;

    Matrix predictions(const Matrix& outputs) const {
        return outputs;
    }

    void forward(const Matrix& inp) {
        inputs = inp;
        output = inp;
    }

    void backward(const Matrix& dvalues) {
        dinputs = dvalues;
    }
};

class Activation_Sigmoid {
public:
    Matrix output;
    Matrix dinputs;

    void forward(const Matrix& inputs) {
        output = Matrix(inputs.rows, inputs.cols);
        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapInp(inputs.data.data(), inputs.rows, inputs.cols);
        Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapOut(output.data.data(), output.rows, output.cols);
        
        mapOut = 1.0 / (1.0 + (-mapInp).array().exp());
    }

    void backward(const Matrix& dvalues) {
        dinputs = Matrix(dvalues.rows, dvalues.cols);
        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapDvals(dvalues.data.data(), dvalues.rows, dvalues.cols);
        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapOut(output.data.data(), output.rows, output.cols);
        Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapDinputs(dinputs.data.data(), dinputs.rows, dinputs.cols);
        
        mapDinputs = mapDvals.array() * mapOut.array() * (1.0 - mapOut.array());
    }
};

class Activation_ReLU {
public:
    Matrix inputs;
    Matrix output;
    Matrix dinputs;

    Matrix predictions(const Matrix& outputs) const {
        return outputs;
    }

    void forward(const Matrix& inp) {
        inputs = inp;
        output = Matrix(inp.rows, inp.cols);
        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapInp(inputs.data.data(), inputs.rows, inputs.cols);
        Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapOut(output.data.data(), output.rows, output.cols);
        
        mapOut = mapInp.cwiseMax(0.0);
    }

    void backward(const Matrix& dvalues) {
        dinputs = dvalues;
        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapInp(inputs.data.data(), inputs.rows, inputs.cols);
        Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapDinputs(dinputs.data.data(), dinputs.rows, dinputs.cols);
        
        // Tránh lỗi lvalue read-only bằng cwiseProduct thay vì .select() trực tiếp trên Map
        mapDinputs = mapDinputs.array() * (mapInp.array() > 0.0).cast<double>();
    }
};

class Activation_SoftMax {
public:
    Matrix output;
    Matrix dinputs;

    std::vector<int> predictions(const Matrix& outputs) const {
        std::vector<int> preds(outputs.rows);
        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapOut(outputs.data.data(), outputs.rows, outputs.cols);
        for (int i = 0; i < outputs.rows; ++i) {
            Eigen::Index maxIndex;
            mapOut.row(i).maxCoeff(&maxIndex);
            preds[i] = static_cast<int>(maxIndex);
        }
        return preds;
    }

    void forward(const Matrix& inputs) {
        output = Matrix(inputs.rows, inputs.cols);
        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapInp(inputs.data.data(), inputs.rows, inputs.cols);
        Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapOut(output.data.data(), output.rows, output.cols);

        for (int i = 0; i < inputs.rows; ++i) {
            double max_val = mapInp.row(i).maxCoeff();
            mapOut.row(i) = (mapInp.row(i).array() - max_val).exp();
            double sum_exp = mapOut.row(i).sum();
            mapOut.row(i) /= sum_exp;
        }
    }

    void backward(const Matrix& dvalues) {
        dinputs = Matrix(dvalues.rows, dvalues.cols);
        for (int i = 0; i < dvalues.rows; ++i) {
            Eigen::Map<const Eigen::MatrixXd> single_output(output.data.data() + i * output.cols, output.cols, 1);
            Eigen::Map<const Eigen::MatrixXd> single_dvalues(dvalues.data.data() + i * dvalues.cols, dvalues.cols, 1);
            
            Eigen::MatrixXd diag_mat = single_output.asDiagonal();
            Eigen::MatrixXd outer_mat = single_output * single_output.transpose();
            Eigen::MatrixXd jacobian_matrix = diag_mat - outer_mat;
            
            Eigen::MatrixXd sample_dinputs = jacobian_matrix * single_dvalues;
            
            for (int j = 0; j < dvalues.cols; ++j) {
                dinputs.at(i, j) = sample_dinputs(j, 0);
            }
        }
    }
};

class Activation_Softmax_Loss_CategoricalCrossEntropy {
public:
    Activation_SoftMax activation;
    Loss_CategoricalCrossentropy loss;
    Matrix output;
    Matrix dinputs;
    std::vector<void*> trainable_layers;

    Matrix predictions(const Matrix& outputs) const {
        return outputs;
    }

    template<typename T>
    void remember_trainable_layers(const std::vector<T*>& layers) {
        trainable_layers.clear();
        for (auto layer : layers) {
            trainable_layers.push_back(static_cast<void*>(layer));
        }
        loss.remember_trainable_layers(layers);
    }

    double regularization_loss() const {
        double reg_loss = 0.0;
        for (auto ptr : trainable_layers) {
            auto layer = static_cast<Layer_Dense_Regularization*>(ptr);

            Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapWeights(layer->weights.data.data(), layer->weights.rows, layer->weights.cols);
            if (layer->weights_regularizer_l1 > 0) {
                reg_loss += layer->weights_regularizer_l1 * mapWeights.cwiseAbs().sum();
            }
            if (layer->weights_regularizer_l2 > 0) {
                reg_loss += layer->weights_regularizer_l2 * mapWeights.array().square().sum();
            }

            Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapBiases(layer->biases.data.data(), layer->biases.rows, layer->biases.cols);
            if (layer->biases_regularizer_l1 > 0) {
                reg_loss += layer->biases_regularizer_l1 * mapBiases.cwiseAbs().sum();
            }
            if (layer->biases_regularizer_l2 > 0) {
                reg_loss += layer->biases_regularizer_l2 * mapBiases.array().square().sum();
            }
        }
        return reg_loss;
    }

    double calculate(const Matrix& output_matrix, const std::vector<int>& y_true, bool include_regularization = false) {
        std::vector<double> sample_losses = loss.forward_samples(output_matrix, y_true);
        double sum = std::accumulate(sample_losses.begin(), sample_losses.end(), 0.0);
        double data_loss = sum / sample_losses.size();

        if (!include_regularization) {
            return data_loss;
        }
        return data_loss + regularization_loss();
    }

    double forward(const Matrix& inputs, const std::vector<int>& y_true) {
        activation.forward(inputs);
        output = activation.output;
        return loss.calculate(output, y_true);
    }

    void backward(const Matrix& dvalues, const std::vector<int>& y_true) {
        int samples = dvalues.rows;
        dinputs = output;
        for (int i = 0; i < samples; ++i) {
            dinputs.at(i, y_true[i]) -= 1.0;
        }
        
        Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapDinputs(dinputs.data.data(), dinputs.rows, dinputs.cols);
        mapDinputs /= samples;
    }
};