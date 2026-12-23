#pragma once
#include "Matrix.hpp"
#include "Loss.hpp"
#include "Accuracy.hpp"
#include <vector>
#include <string>
#include <fstream>
#include <iostream>
#include <memory>

// Lớp Input Layer để thực hiện forward pass đầu vào[cite: 37]
class Input_Layer {
public:
    Matrix output;

    void forward(const Matrix& inputs) {
        output = inputs;
    }
};

// Giao diện cơ sở cho các Layer để hỗ trợ đa hình (polymorphism) trong Model
class Layer {
public:
    Matrix output;
    Matrix dinputs;
    Layer* previous = nullptr;
    Layer* next = nullptr;

    virtual void forward(const Matrix& inputs) = 0;
    virtual void backward(const Matrix& dvalues) = 0;
    virtual ~Layer() = default;
};

// Lớp Model quản lý toàn bộ mạng nơ-ron[cite: 37]
class Model {
public:
    Input_Layer input_layer;
    std::vector<Layer*> layers;
    std::vector<Layer*> trainable_layers;
    Layer* output_layer_activation = nullptr;

    Loss* loss_obj = nullptr;
    // Optimizer có thể là con trỏ hoặc đối tượng tùy thuộc vào kiểu bạn dùng (SGD, Adam, v.v.)
    // Ở đây ta dùng template hoặc quản lý linh hoạt qua con trỏ void* / base class nếu có.
    void* optimizer = nullptr; 
    Accuracy* accuracy_obj = nullptr;

    Model() = default;

    // Thêm layer vào mô hình[cite: 37]
    void add(Layer* layer) {
        layers.push_back(layer);
    }

    // Thiết lập loss, optimizer, accuracy[cite: 37]
    template<typename OptimizerType>
    void set(Loss* loss, OptimizerType* optimizer, Accuracy* accuracy) {
        loss_obj = loss;
        this->optimizer = static_cast<void*>(optimizer);
        accuracy_obj = accuracy;
    }

    // Hoàn thiện cấu trúc mạng, liên kết các layer với nhau[cite: 37]
    void finalize() {
        size_t layers_count = layers.size();
        trainable_layers.clear();

        for (size_t i = 0; i < layers_count; ++i) {
            if (i == 0) {
                layers[i]->previous = reinterpret_cast<Layer*>(&input_layer);
                layers[i]->next = layers[i + 1];
            } else if (i < layers_count - 1) {
                layers[i]->previous = layers[i - 1];
                layers[i]->next = layers[i + 1];
            } else {
                layers[i]->previous = layers[i - 1];
                // Layer cuối cùng liên kết với loss object (xử lý tùy thuộc vào thiết kế loss của bạn)
                output_layer_activation = layers[i];
            }

            // Kiểm tra xem layer có chứa weights hay không (ví dụ: Dense layers)
            // Trong C++, bạn có thể định nghĩa một hàm ảo hoặc kiểm tra dynamic_cast
            // Ở đây giả định các layer trainable có phương thức get_parameters/set_parameters
            trainable_layers.push_back(layers[i]);
        }

        if (loss_obj) {
            // loss_obj->remember_trainable_layers(trainable_layers);
        }
    }

    // Thực hiện quá trình Forward Pass[cite: 37]
    Matrix forward(const Matrix& X) {
        input_layer.forward(X);

        Layer* current = reinterpret_cast<Layer*>(input_layer.output.rows > 0 ? layers[0] : nullptr);
        // Duyệt qua các layer qua con trỏ 'next'
        for (auto layer : layers) {
            if (layer->previous == reinterpret_cast<Layer*>(&input_layer)) {
                layer->forward(input_layer.output);
            } else {
                layer->forward(layer->previous->output);
            }
        }
        return layers.back()->output;
    }

    // Thực hiện quá trình Backward Pass[cite: 37]
    void backward(const Matrix& output, const std::vector<int>& y) {
        // loss_obj->backward(output, y);

        for (auto it = layers.rbegin(); it != layers.rend(); ++it) {
            Layer* layer = *it;
            if (layer->next == nullptr) {
                // layer->backward(loss_obj->dinputs);
            } else {
                layer->backward(layer->next->dinputs);
            }
        }
    }

    // Vòng lặp huấn luyện chính[cite: 37]
    void train(const Matrix& X, const std::vector<int>& y, const Matrix& val_X, const std::vector<int>& val_y, int epochs = 1, int print_every = 1) {
        // accuracy_obj->init(y);

        for (int epoch = 1; epoch <= epochs; ++epoch) {
            Matrix output = forward(X);

            //double data_loss = loss_obj->calculate(output, y, true);
            //double loss = data_loss;

            // Matrix predictions = output_layer_activation->predictions(output);
            // double accuracy = accuracy_obj->calculate(predictions, y);

            // backward(output, y);

            // Cập nhật tham số qua optimizer
            // optimizer->pre_update_params();
            // for (auto layer : trainable_layers) {
            //     optimizer->update_params(*layer);
            // }
            // optimizer->post_update_params();

            if (print_every > 0 && epoch % print_every == 0) {
                std::cout << "epoch: " << epoch << std::endl;
            }
        }
    }
};