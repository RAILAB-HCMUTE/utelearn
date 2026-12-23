#pragma once
#include "Matrix.hpp"
#include "Loss.hpp"
#include "Convolution.hpp"
#include <cmath>
#include <algorithm>
#include <vector>
#include <numeric>

#if defined(USE_CUDA) && defined(__CUDACC__)
__global__ void k_relu_forward_4d(const float* in, float* out, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        float v = in[i];
        out[i] = (v > 0.0f) ? v : 0.0f;
    }
}

__global__ void k_relu_backward_4d(const float* dval, const float* in_or_out, float* din, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) {
        din[i] = (in_or_out[i] > 0.0f) ? dval[i] : 0.0f;
    }
}
#endif

class Activation_Linear {
public:
    Matrix inputs, output, dinputs;
    Matrix predictions(const Matrix& outputs) const { return outputs; }
    void forward(const Matrix& inp) { inputs = inp; output = inp; }
    void backward(const Matrix& dvalues) { dinputs = dvalues; }
};

class Activation_ReLU {
public:
    Matrix inputs, output, dinputs;
    Matrix predictions(const Matrix& outputs) const { return outputs; }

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
        mapDinputs = mapDinputs.array() * (mapInp.array() > 0.0).cast<double>();
    }

    Tensor4D inputs_tensor, output_tensor, dinputs_tensor;

    void forward(const Tensor4D& inp, bool use_gpu = false) {
#if defined(USE_CUDA) && defined(__CUDACC__)
        if (use_gpu) {
            output_tensor.resize_gpu(inp.n, inp.c, inp.h, inp.w);
            int total = static_cast<int>(inp.numel());
            k_relu_forward_4d<<<cuda_grid_size(total), 256>>>(inp.d_data, output_tensor.d_data, total);
            return;
        }
#endif
        inputs_tensor = inp;
        output_tensor = inp;
        for (size_t i = 0; i < output_tensor.data.size(); ++i) {
            if (output_tensor.data[i] < 0.0f) output_tensor.data[i] = 0.0f;
        }
    }

    void backward(const Tensor4D& dvalues, bool use_gpu = false) {
#if defined(USE_CUDA) && defined(__CUDACC__)
        if (use_gpu) {
            dinputs_tensor.resize_gpu(dvalues.n, dvalues.c, dvalues.h, dvalues.w);
            int total = static_cast<int>(dvalues.numel());
            k_relu_backward_4d<<<cuda_grid_size(total), 256>>>(
                dvalues.d_data, output_tensor.d_data, dinputs_tensor.d_data, total
            );
            return;
        }
#endif
        dinputs_tensor = dvalues;
        for (size_t i = 0; i < dinputs_tensor.data.size(); ++i) {
            if (inputs_tensor.data[i] <= 0.0f) dinputs_tensor.data[i] = 0.0f;
        }
    }
};

class Activation_SoftMax {
public:
    Matrix output, dinputs;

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
    Matrix output, dinputs;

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