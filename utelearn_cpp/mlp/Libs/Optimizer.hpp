#pragma once
#include "Matrix.hpp"
#include "Dense.hpp"
#include <unordered_map>
#include <cmath>

////////////////////////////////////////////////////////////////////////////////##
/////////////////////////////////////// SGD ######################################
////////////////////////////////////////////////////////////////////////////////##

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

////////////////////////////////////////////////////////////////////////////////##
///////////////////////////////////// RMSProp ####################################
////////////////////////////////////////////////////////////////////////////////##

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

////////////////////////////////////////////////////////////////////////////////##
///////////////////////////////// ADAM ###########################################
////////////////////////////////////////////////////////////////////////////////##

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

    Optimizer_Adam(double lr = 0.1, double dec = 5e-3, double eps = 1e-7, double b1 = 0.9, double b2 = 0.9)
        : learning_rate(lr), current_learning_rate(lr), decay(dec), epsilon(eps), beta1(b1), beta2(b2), step(0) {}

    void pre_update_params() {
        if (decay > 0.0) {
            current_learning_rate = learning_rate * (1.0 / (1.0 + decay * step));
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

    void post_update_params() {
        step++;
    }
};