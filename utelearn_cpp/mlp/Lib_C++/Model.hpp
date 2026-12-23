#pragma once
#include <vector>
#include <string>
#include <fstream>
#include <iostream>
#include <memory>
#include <cmath>
#include "Matrix.hpp"
#include "Dense.hpp"
#include "Convolution.hpp"
#include "Activation.hpp"
#include "Loss.hpp"
#include "Optimizer.hpp"
#include "Accuracy.hpp"

// Mô hình Grid Flower Detection CNN (6 Conv-BN-ReLU blocks + Conv 1x1 Detection Head)
class Model {
public:
    int num_classes;
    bool use_gpu;

    std::vector<std::unique_ptr<Layer_Convolution>> convs;
    std::vector<std::unique_ptr<Layer_BatchNormalization4D>> bns;
    std::vector<std::unique_ptr<Activation_ReLU>> relus;
    std::vector<std::unique_ptr<Layer_MaxPooling>> pools;
    std::vector<bool> has_pool;

    std::unique_ptr<Layer_Convolution> head_conv;

    Model(int num_classes, bool use_gpu = true, unsigned int seed = 42)
        : num_classes(num_classes), use_gpu(use_gpu) {

        const int cin_list[6]  = {3,   16,  32,  64,  128, 128};
        const int cout_list[6] = {16,  32,  64,  128, 128, 128};
        const bool pool_cfg[6] = {true, true, true, true, false, false};

        for (int i = 0; i < 6; ++i) {
            convs.push_back(std::make_unique<Layer_Convolution>(
                cout_list[i], 3, cin_list[i], 1, 1, seed + i * 17
            ));
            bns.push_back(std::make_unique<Layer_BatchNormalization4D>(cout_list[i], 0.9f, 1e-5f));
            relus.push_back(std::make_unique<Activation_ReLU>());
            has_pool.push_back(pool_cfg[i]);
            if (pool_cfg[i]) {
                pools.push_back(std::make_unique<Layer_MaxPooling>(2, 2));
            } else {
                pools.push_back(nullptr);
            }
        }

        int cout_head = 5 + num_classes;
        head_conv = std::make_unique<Layer_Convolution>(cout_head, 1, 128, 1, 0, seed + 999);

        // Khởi tạo prior objectness = 0.05 để tránh bùng nổ false-positive ở các epoch đầu
        head_conv->biases[4] = std::log(0.05f / 0.95f);
        head_conv->sync_weights_to_gpu();
    }

    const Tensor4D& forward(const Tensor4D& X, bool training = true) {
        const Tensor4D* cur = &X;
        for (size_t i = 0; i < convs.size(); ++i) {
            convs[i]->forward(*cur, use_gpu);
            bns[i]->forward(convs[i]->output, training, use_gpu);
            relus[i]->forward(bns[i]->output, use_gpu);
            if (has_pool[i]) {
                pools[i]->forward(relus[i]->output_tensor, use_gpu);
                cur = &pools[i]->output;
            } else {
                cur = &relus[i]->output_tensor;
            }
        }
        head_conv->forward(*cur, use_gpu);
        return head_conv->output;
    }

    void backward(const Tensor4D& d_logits) {
        head_conv->backward(d_logits, use_gpu, true);
        const Tensor4D* grad = &head_conv->dinputs;

        for (int i = static_cast<int>(convs.size()) - 1; i >= 0; --i) {
            if (has_pool[i]) {
                pools[i]->backward(*grad, use_gpu);
                relus[i]->backward(pools[i]->dinputs, use_gpu);
            } else {
                relus[i]->backward(*grad, use_gpu);
            }
            bns[i]->backward(relus[i]->dinputs_tensor, use_gpu);
            bool need_dinputs = (i > 0);
            convs[i]->backward(bns[i]->dinputs, use_gpu, need_dinputs);
            if (need_dinputs) {
                grad = &convs[i]->dinputs;
            }
        }
    }

    void update(Optimizer_Adam& optimizer) {
        optimizer.pre_update_params();
        for (size_t i = 0; i < convs.size(); ++i) {
            optimizer.update_params(*convs[i], use_gpu);
            optimizer.update_params(*bns[i], use_gpu);
        }
        optimizer.update_params(*head_conv, use_gpu);
        optimizer.post_update_params();
    }

    // Xuất trọng số float32 theo đúng định dạng để run_detection_gpu.py đóng gói sang .parms
    void save_weights(const std::string& filename) {
        std::ofstream f(filename, std::ios::binary);
        if (!f.is_open()) {
            std::cerr << "[Lib_C++] Không thể mở file để lưu trọng số: " << filename << std::endl;
            return;
        }

        auto write_vec = [&](const std::vector<float>& v) {
            f.write(reinterpret_cast<const char*>(v.data()), v.size() * sizeof(float));
        };

        for (size_t i = 0; i < convs.size(); ++i) {
            if (use_gpu) {
                convs[i]->sync_weights_to_cpu();
                bns[i]->sync_to_cpu();
            }
            write_vec(convs[i]->weights.data);
            write_vec(convs[i]->biases);
            write_vec(bns[i]->weights);
            write_vec(bns[i]->biases);
            write_vec(bns[i]->running_mean);
            write_vec(bns[i]->running_var);
        }

        if (use_gpu) {
            head_conv->sync_weights_to_cpu();
        }
        write_vec(head_conv->weights.data);
        write_vec(head_conv->biases);
        f.close();
    }

    void load_weights(const std::string& filename) {
        std::ifstream f(filename, std::ios::binary);
        if (!f.is_open()) {
            std::cerr << "[Lib_C++] Không thể mở file trọng số: " << filename << std::endl;
            return;
        }

        auto read_vec = [&](std::vector<float>& v) {
            f.read(reinterpret_cast<char*>(v.data()), v.size() * sizeof(float));
        };

        for (size_t i = 0; i < convs.size(); ++i) {
            read_vec(convs[i]->weights.data);
            read_vec(convs[i]->biases);
            read_vec(bns[i]->weights);
            read_vec(bns[i]->biases);
            read_vec(bns[i]->running_mean);
            read_vec(bns[i]->running_var);
            if (use_gpu) {
                convs[i]->sync_weights_to_gpu();
                bns[i]->sync_to_gpu();
            }
        }

        read_vec(head_conv->weights.data);
        read_vec(head_conv->biases);
        if (use_gpu) {
            head_conv->sync_weights_to_gpu();
        }
        f.close();
    }
};