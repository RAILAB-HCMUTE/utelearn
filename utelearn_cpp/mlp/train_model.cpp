#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>
#include <random>

#include "Matrix.hpp"
#include "Dense.hpp"
#include "Activation.hpp"
#include "Loss.hpp"
#include "Optimizer.hpp"

void loadDataset(const std::string& filename, Matrix& X, std::vector<int>& y_true) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Error: Could not open file " << filename << std::endl;
        exit(1);
    }

    std::string line;
    std::vector<double> x_data;
    size_t rows = 0;

    while (std::getline(file, line)) {
        std::stringstream ss(line);
        std::string val;
        double x1, x2;
        int label;
        
        if (std::getline(ss, val, ',')) x1 = std::stod(val);
        if (std::getline(ss, val, ',')) x2 = std::stod(val);
        if (std::getline(ss, val, ',')) label = std::stoi(val);

        x_data.push_back(x1);
        x_data.push_back(x2);
        y_true.push_back(label);
        rows++;
    }

    X = Matrix(rows, 2);
    size_t idx = 0;
    for (size_t i = 0; i < rows; ++i) {
        for (int j = 0; j < 2; ++j) {
            X.data[i * 2 + j] = x_data[idx++];
        }
    }
}

int main(int argc, char* argv[]) {
    // Nhận tên file model từ tham số dòng lệnh (Python truyền sang), nếu không có dùng mặc định
    std::string model_filename = "Spiral_10_10_2026.parms";
    if (argc > 1) {
        model_filename = argv[1];
    }

    Matrix X_full;
    std::vector<int> y_full;
    loadDataset("spiral_data.csv", X_full, y_full);

    Dense dense1(2, 32);
    Activation_ReLU activation1;
    Dense dense2(32, 32);
    Activation_ReLU activation2;
    Dense dense3(32, 3);
    Activation_Softmax_Loss_CategoricalCrossEntropy loss_softmax;

    // Khởi tạo Optimizer_Adam với các tham số học tập chuẩn
    Optimizer_Adam optimizer(0.05, 5e-4, 1e-7, 0.9, 0.99); 

    const int epochs = 10000;
    size_t total_samples = y_full.size();
    size_t batch_size = 128;
    
    std::vector<size_t> indices(total_samples);
    for(size_t i = 0; i < total_samples; ++i) indices[i] = i;
    std::random_device rd;
    std::mt19937 g(rd());

    struct LogEntry {
        int epoch;
        double loss;
        double accuracy;
    };
    std::vector<LogEntry> logs;

    std::cout << "[C++] Starting high-speed training loop with Adam Optimizer..." << std::endl;

    // --- HIGH-SPEED TRAINING LOOP ---
    for (int epoch = 0; epoch <= epochs; epoch++) {
        std::shuffle(indices.begin(), indices.end(), g);
        size_t num_batches = (total_samples + batch_size - 1) / batch_size;

        optimizer.pre_update_params();

        for (size_t b = 0; b < num_batches; ++b) {
            size_t start_idx = b * batch_size;
            size_t current_batch_size = std::min(batch_size, total_samples - start_idx);

            Matrix X_batch(current_batch_size, 2);
            std::vector<int> y_batch(current_batch_size);

            for (size_t i = 0; i < current_batch_size; ++i) {
                size_t orig_idx = indices[start_idx + i];
                X_batch.at(i, 0) = X_full.at(orig_idx, 0);
                X_batch.at(i, 1) = X_full.at(orig_idx, 1);
                y_batch[i] = y_full[orig_idx];
            }

            // Forward
            dense1.forward(X_batch);
            activation1.forward(dense1.output);
            dense2.forward(activation1.output);
            activation2.forward(dense2.output);
            dense3.forward(activation2.output);
            
            loss_softmax.forward(dense3.output, y_batch);

            // Backward & Optimize
            loss_softmax.backward(loss_softmax.output, y_batch);
            dense3.backward(loss_softmax.dinputs);
            activation2.backward(dense3.dinputs);
            dense2.backward(activation2.dinputs);
            activation1.backward(dense2.dinputs);
            dense1.backward(activation1.dinputs);

            optimizer.update_params(dense1);
            optimizer.update_params(dense2);
            optimizer.update_params(dense3);
        }

        optimizer.post_update_params();

        // Save metrics internally every 10 epochs
        if (epoch % 10 == 0 || epoch == epochs) {
            dense1.forward(X_full);
            activation1.forward(dense1.output);
            dense2.forward(activation1.output);
            activation2.forward(dense2.output);
            dense3.forward(activation2.output);
            
            double total_loss = loss_softmax.forward(dense3.output, y_full);
            Matrix& preds = loss_softmax.output;
            int correct = 0;
            for (size_t i = 0; i < total_samples; i++) {
                int pred_cls = 0;
                double max_p = preds.at(i, 0);
                for (int j = 1; j < preds.cols; j++) {
                    if (preds.at(i, j) > max_p) {
                        max_p = preds.at(i, j);
                        pred_cls = j;
                    }
                }
                if (pred_cls == y_full[i]) correct++;
            }
            double accuracy = static_cast<double>(correct) / total_samples;
            logs.push_back({epoch, total_loss, accuracy});
        }
    }

    // --- EXPORT METRICS TO CSV ---
    std::ofstream metrics_file("training_metrics.csv");
    metrics_file << "epoch,loss,accuracy\n";
    for (const auto& log : logs) {
        metrics_file << log.epoch << "," << log.loss << "," << log.accuracy << "\n";
    }
    metrics_file.close();

    // --- EXPORT PREDICTIONS VIA BINARY ---
    dense1.forward(X_full);
    activation1.forward(dense1.output);
    dense2.forward(activation1.output);
    activation2.forward(dense2.output);
    dense3.forward(activation2.output);

    std::vector<int> final_predictions(total_samples);
    Matrix& final_preds = loss_softmax.output;
    for (size_t i = 0; i < total_samples; i++) {
        int predicted_class = 0;
        double max_prob = final_preds.at(i, 0);
        for (int j = 1; j < final_preds.cols; j++) {
            double val = final_preds.at(i, j);
            if (val > max_prob) {
                max_prob = val;
                predicted_class = j;
            }
        }
        final_predictions[i] = predicted_class;
    }

    std::ofstream preds_file("predictions.bin", std::ios::binary);
    preds_file.write(reinterpret_cast<const char*>(final_predictions.data()), total_samples * sizeof(int));
    preds_file.close();

    // --- LƯU TRỌNG SỐ MÔ HÌNH RA FILE ĐỘNG ---
    std::ofstream param_file(model_filename, std::ios::binary);
    if (param_file.is_open()) {
        std::vector<Dense*> trainable_layers = { &dense1, &dense2, &dense3 };
        size_t num_layers = trainable_layers.size();
        param_file.write(reinterpret_cast<const char*>(&num_layers), sizeof(num_layers));
        
        for (auto l : trainable_layers) {
            int rw = l->weights.rows, cw = l->weights.cols;
            param_file.write(reinterpret_cast<const char*>(&rw), sizeof(rw));
            param_file.write(reinterpret_cast<const char*>(&cw), sizeof(cw));
            param_file.write(reinterpret_cast<const char*>(l->weights.data.data()), rw * cw * sizeof(double));

            int rb = l->biases.rows, cb = l->biases.cols;
            param_file.write(reinterpret_cast<const char*>(&rb), sizeof(rb));
            param_file.write(reinterpret_cast<const char*>(&cb), sizeof(cb));
            param_file.write(reinterpret_cast<const char*>(l->biases.data.data()), rb * cb * sizeof(double));
        }
        param_file.close();
        std::cout << "[C++] Model parameters saved successfully to " << model_filename << std::endl;
    }

    std::cout << "[C++] Training with Adam complete. Results exported successfully." << std::endl;
    return 0;
}