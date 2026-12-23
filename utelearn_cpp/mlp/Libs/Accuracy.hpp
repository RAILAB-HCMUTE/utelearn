#pragma once
#include "Matrix.hpp"
#include <vector>
#include <cmath>
#include <numeric>
#include <stdexcept>
#include <algorithm>

class Accuracy {
public:
    virtual std::vector<bool> compare(const Matrix& predictions, const std::vector<int>& y) = 0;
    virtual std::vector<bool> compare(const Matrix& predictions, const Matrix& y) = 0;

    double calculate(const Matrix& predictions, const std::vector<int>& y) {
        std::vector<bool> comparisons = compare(predictions, y);
        if (comparisons.empty()) return 0.0;
        int correct = std::count(comparisons.begin(), comparisons.end(), true);
        return static_cast<double>(correct) / comparisons.size();
    }

    double calculate(const Matrix& predictions, const Matrix& y) {
        std::vector<bool> comparisons = compare(predictions, y);
        if (comparisons.empty()) return 0.0;
        int correct = std::count(comparisons.begin(), comparisons.end(), true);
        return static_cast<double>(correct) / comparisons.size();
    }

    virtual ~Accuracy() = default;
};

class Accuracy_Regression : public Accuracy {
public:
    double precision;
    bool precision_set;

    Accuracy_Regression() : precision(0.0), precision_set(false) {}

    void init(const Matrix& y, bool reinit = false) {
        if (!precision_set || reinit) {
            int total_elements = y.rows * y.cols;
            if (total_elements == 0) {
                precision = 0.0;
                precision_set = true;
                return;
            }
            
            Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapY(y.data.data(), y.rows, y.cols);
            
            // Tính độ lệch chuẩn (standard deviation) tương tự np.std(y)
            double mean = mapY.mean();
            double sq_sum = 0.0;
            for (double val : y.data) {
                sq_sum += (val - mean) * (val - mean);
            }
            double std_dev = std::sqrt(sq_sum / total_elements);
            
            precision = std_dev / 250.0;
            precision_set = true;
        }
    }

    std::vector<bool> compare(const Matrix& predictions, const std::vector<int>& y) override {
        throw std::runtime_error("Accuracy_Regression::compare expects Matrix for y, not std::vector<int>.");
    }

    std::vector<bool> compare(const Matrix& predictions, const Matrix& y) override {
        init(y, false);
        int rows = predictions.rows;
        int cols = predictions.cols;
        
        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapPred(predictions.data.data(), rows, cols);
        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapY(y.data.data(), y.rows, y.cols);

        std::vector<bool> comparisons(rows * cols);
        Eigen::MatrixXd diff = (mapPred - mapY).cwiseAbs();

        for (int i = 0; i < rows * cols; ++i) {
            comparisons[i] = (diff(i) < precision);
        }
        return comparisons;
    }
};

class Accuracy_Categorical : public Accuracy {
public:
    void init(const std::vector<int>& y) {}
    void init(const Matrix& y) {}

    std::vector<bool> compare(const Matrix& predictions, const std::vector<int>& y) override {
        int rows = predictions.rows;
        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapPred(predictions.data.data(), predictions.rows, predictions.cols);

        std::vector<bool> comparisons(rows);
        for (int i = 0; i < rows; ++i) {
            Eigen::Index maxIndex;
            mapPred.row(i).maxCoeff(&maxIndex);
            comparisons[i] = (static_cast<int>(maxIndex) == y[i]);
        }
        return comparisons;
    }

    std::vector<bool> compare(const Matrix& predictions, const Matrix& y) override {
        int rows = predictions.rows;
        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapPred(predictions.data.data(), predictions.rows, predictions.cols);
        Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>> mapY(y.data.data(), y.rows, y.cols);

        std::vector<bool> comparisons(rows);
        for (int i = 0; i < rows; ++i) {
            Eigen::Index predMaxIndex, yMaxIndex;
            mapPred.row(i).maxCoeff(&predMaxIndex);
            
            if (y.cols > 1) {
                mapY.row(i).maxCoeff(&yMaxIndex);
            } else {
                yMaxIndex = static_cast<Eigen::Index>(y.at(i, 0));
            }
            
            comparisons[i] = (predMaxIndex == yMaxIndex);
        }
        return comparisons;
    }
};