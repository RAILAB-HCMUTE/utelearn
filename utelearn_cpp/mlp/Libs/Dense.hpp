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

    Dense(int n_inputs, int n_neurons) 
        : weights(n_inputs, n_neurons), biases(1, n_neurons) {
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
        // Sử dụng Eigen matmul tối ưu
        output = Matrix::matmul(inputs, weights);
        
        // Cộng bias nhanh bằng cách broadcast hàng trong Eigen thay vì vòng lặp lồng nhau
        Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapOut(output.data.data(), output.rows, output.cols);
        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapBiases(biases.data.data(), biases.rows, biases.cols);
        mapOut.rowwise() += mapBiases.row(0);
    }

    void backward(const Matrix& dvalues) {
        // dweights = inputs^T * dvalues (Sử dụng Eigen transpose và matmul tối ưu)
        dweights = Matrix::matmul(inputs.transpose(), dvalues);
        
        // dbiases = tổng theo cột của dvalues
        dbiases = Matrix(1, dvalues.cols, 0.0);
        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapDvals(dvalues.data.data(), dvalues.rows, dvalues.cols);
        Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapDbiases(dbiases.data.data(), dbiases.rows, dbiases.cols);
        mapDbiases.row(0) = mapDvals.colwise().sum();

        // dinputs = dvalues * weights^T
        dinputs = Matrix::matmul(dvalues, weights.transpose());
    }

    // Bổ sung hàm get_parameters tương tự Python
    std::pair<Matrix, Matrix> get_parameters() const {
        return {weights, biases};
    }

    // Bổ sung hàm set_parameters tương tự Python
    void set_parameters(const Matrix& new_weights, const Matrix& new_biases) {
        weights = new_weights;
        biases = new_biases;
    }
};

/////////////////////////////////////////////////////////////////////////
////////////////## DENSE with REGULARIZATION L1 L2 ######################
/////////////////////////////////////////////////////////////////////////

class Layer_Dense_Regularization {
public:
    Matrix weights;
    Matrix biases;
    Matrix inputs;
    Matrix output;
    Matrix dweights;
    Matrix dbiases;
    Matrix dinputs;

    double weights_regularizer_l1;
    double weights_regularizer_l2;
    double biases_regularizer_l1;
    double biases_regularizer_l2;

    Layer_Dense_Regularization(int n_inputs, int n_neurons, 
                               double w_reg_l1 = 0.001, double w_reg_l2 = 0.001, 
                               double b_reg_l1 = 0.0, double b_reg_l2 = 0.0)
        : weights(n_inputs, n_neurons), biases(1, n_neurons),
          weights_regularizer_l1(w_reg_l1), weights_regularizer_l2(w_reg_l2),
          biases_regularizer_l1(b_reg_l1), biases_regularizer_l2(b_reg_l2) {
        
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
        output = Matrix::matmul(inputs, weights);
        
        Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapOut(output.data.data(), output.rows, output.cols);
        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapBiases(biases.data.data(), biases.rows, biases.cols);
        mapOut.rowwise() += mapBiases.row(0);
    }

    void backward(const Matrix& dvalues) {
        dweights = Matrix::matmul(inputs.transpose(), dvalues);
        
        dbiases = Matrix(1, dvalues.cols, 0.0);
        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapDvals(dvalues.data.data(), dvalues.rows, dvalues.cols);
        Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapDbiases(dbiases.data.data(), dbiases.rows, dbiases.cols);
        mapDbiases.row(0) = mapDvals.colwise().sum();

        // Xử lý chuẩn hóa L1/L2 cho weights bằng Eigen
        Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapDweights(dweights.data.data(), dweights.rows, dweights.cols);
        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapWeights(weights.data.data(), weights.rows, weights.cols);

        if (weights_regularizer_l1 > 0) {
            Eigen::MatrixXd dL1 = mapWeights.unaryExpr([](double v) { return v > 0 ? 1.0 : (v < 0 ? -1.0 : 0.0); });
            mapDweights += weights_regularizer_l1 * dL1;
        }
        if (weights_regularizer_l2 > 0) {
            mapDweights += 2.0 * weights_regularizer_l2 * mapWeights;
        }

        // Xử lý chuẩn hóa L1/L2 cho biases bằng Eigen
        Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapDbiasesReg(dbiases.data.data(), dbiases.rows, dbiases.cols);
        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapBiases(biases.data.data(), biases.rows, biases.cols);

        if (biases_regularizer_l1 > 0) {
            Eigen::MatrixXd bL1 = mapBiases.unaryExpr([](double v) { return v > 0 ? 1.0 : (v < 0 ? -1.0 : 0.0); });
            mapDbiasesReg += biases_regularizer_l1 * bL1;
        }
        if (biases_regularizer_l2 > 0) {
            mapDbiasesReg += 2.0 * biases_regularizer_l2 * mapBiases;
        }

        dinputs = Matrix::matmul(dvalues, weights.transpose());
    }

    std::pair<Matrix, Matrix> get_parameters() const {
        return {weights, biases};
    }
    
    void set_parameters(const Matrix& new_weights, const Matrix& new_biases) {
        weights = new_weights;
        biases = new_biases;
    }
};

/////////////////////////////////////////////////////////////////////////
////////////////////////////  DROP OUT Layer ############################
/////////////////////////////////////////////////////////////////////////

class Dense_Dropout {
public:
    double rate;
    Matrix inputs;
    Matrix output;
    Matrix binary_mask;
    Matrix dinputs;

    Dense_Dropout(double drop_rate) {
        rate = 1.0 - drop_rate; 
    }

    void forward(const Matrix& inp) {
        inputs = inp;
        output = Matrix(inp.rows, inp.cols);
        binary_mask = Matrix(inp.rows, inp.cols);

        std::random_device rd;
        std::mt19937 gen(rd());
        std::bernoulli_distribution dist(rate);

        for (size_t i = 0; i < inp.data.size(); ++i) {
            double mask_val = dist(gen) ? 1.0 : 0.0;
            binary_mask.data[i] = mask_val / rate;
            output.data[i] = inp.data[i] * binary_mask.data[i];
        }
    }

    void backward(const Matrix& dvalues) {
        dinputs = Matrix(dvalues.rows, dvalues.cols);
        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapDvals(dvalues.data.data(), dvalues.rows, dvalues.cols);
        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapMask(binary_mask.data.data(), binary_mask.rows, binary_mask.cols);
        Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapDinputs(dinputs.data.data(), dinputs.rows, dinputs.cols);
        
        mapDinputs = mapDvals.array() * mapMask.array();
    }
};