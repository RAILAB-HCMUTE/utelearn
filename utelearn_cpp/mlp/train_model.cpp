#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#endif

#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <cmath>
#include <algorithm>
#include <numeric>
#include <random>
#include <iomanip>

#include "Lib_C++/Matrix.hpp"
#include "Lib_C++/Dense.hpp"
#include "Lib_C++/Convolution.hpp"
#include "Lib_C++/Activation.hpp"
#include "Lib_C++/Loss.hpp"
#include "Lib_C++/Optimizer.hpp"
#include "Lib_C++/Accuracy.hpp"
#include "Lib_C++/Model.hpp"

void loadBinaryFloat32(const std::string& path, std::vector<float>& buf, size_t count) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::cerr << "[Lib_C++] Không thể mở file dữ liệu: " << path << std::endl;
        std::exit(1);
    }
    buf.resize(count);
    f.read(reinterpret_cast<char*>(buf.data()), count * sizeof(float));
}

int main(int argc, char* argv[]) {
#ifdef _WIN32
    SetConsoleOutputCP(65001);
#endif
    if (argc < 5) {
        std::cerr << "Usage: train_model <num_train> <num_val> <num_classes> <epochs>" << std::endl;
        return 1;
    }

    size_t num_train = std::stoull(argv[1]);
    size_t num_val   = std::stoull(argv[2]);
    int num_classes  = std::stoi(argv[3]);
    int epochs       = std::stoi(argv[4]);

    const int channels = 3;
    const int height   = 128;
    const int width    = 128;
    const int grid_S   = 8;
    const int cout_det = 5 + num_classes;

    const size_t img_size = static_cast<size_t>(channels) * height * width;
    const size_t tgt_size = static_cast<size_t>(grid_S) * grid_S * cout_det;

    std::vector<float> X_train, Y_train, X_val, Y_val;
    std::cout << "[Lib_C++] Đang nạp dữ liệu nhị phân Detection..." << std::endl;
    loadBinaryFloat32("X_train_det.bin", X_train, num_train * img_size);
    loadBinaryFloat32("Y_train_det.bin", Y_train, num_train * tgt_size);
    loadBinaryFloat32("X_val_det.bin",   X_val,   num_val * img_size);
    loadBinaryFloat32("Y_val_det.bin",   Y_val,   num_val * tgt_size);

    bool use_gpu = false;
#if defined(USE_CUDA) && defined(__CUDACC__)
    use_gpu = true;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    std::cout << "[Lib_C++ CUDA] GPU: " << prop.name
              << " (VRAM: " << prop.totalGlobalMem / (1024 * 1024) << " MB)" << std::endl;
#else
    std::cout << "[Lib_C++ CPU] Đang chạy chế độ CPU." << std::endl;
#endif

    // Khởi tạo mô hình, hàm mất mát YOLO và bộ tối ưu Adam từ Lib_C++
    Model model(num_classes, use_gpu, 42);
    Loss_YOLODetection criterion(grid_S, num_classes, 5.0f, 0.5f);
    Optimizer_Adam optimizer(0.0005, 1e-3, 1e-7, 0.9, 0.999);

    const size_t batch_size = 32;
    const int patience = 25;

    std::vector<float> batch_x(batch_size * img_size);
    std::vector<float> batch_y(batch_size * tgt_size);
    Tensor4D X_batch_tensor;

    std::vector<size_t> order(num_train);
    std::iota(order.begin(), order.end(), 0);
    std::mt19937 rng(42);

    std::cout << "\n=== BẮT ĐẦU HUẤN LUYỆN FLOWER DETECTION (Lib_C++ CORE) ===\n\n";

    double best_val_loss = 1e18;
    int wait = 0;

    for (int epoch = 1; epoch <= epochs; ++epoch) {
        std::shuffle(order.begin(), order.end(), rng);
        double train_loss_sum = 0.0;
        long long tr_tp = 0, tr_fp = 0, tr_fn = 0;

        for (size_t start = 0; start < num_train; start += batch_size) {
            size_t cur_B = std::min(batch_size, num_train - start);

            for (size_t i = 0; i < cur_B; ++i) {
                size_t idx = order[start + i];
                std::copy_n(X_train.data() + idx * img_size, img_size, batch_x.data() + i * img_size);
                std::copy_n(Y_train.data() + idx * tgt_size, tgt_size, batch_y.data() + i * tgt_size);
            }

            X_batch_tensor.load_batch_from_host(
                batch_x.data(), static_cast<int>(cur_B), channels, height, width, use_gpu
            );

            // 1. Forward pass qua toàn bộ mạng trong Model.hpp
            const Tensor4D& logits = model.forward(X_batch_tensor, true);

            // 2. Tính YOLO Loss + Gradient trong Loss.hpp
            double batch_loss = criterion.forward_backward(logits, batch_y.data(), true, use_gpu);
            train_loss_sum += batch_loss;
            tr_tp += criterion.last_tp;
            tr_fp += criterion.last_fp;
            tr_fn += criterion.last_fn;

            // 3. Backward pass qua toàn bộ mạng
            model.backward(criterion.dinputs);

            // 4. Cập nhật trọng số Conv + BatchNorm bằng Optimizer_Adam
            model.update(optimizer);
        }

        // Đánh giá trên tập Validation
        double val_loss_sum = 0.0;
        long long va_tp = 0, va_fp = 0, va_fn = 0;

        for (size_t start = 0; start < num_val; start += batch_size) {
            size_t cur_B = std::min(batch_size, num_val - start);
            X_batch_tensor.load_batch_from_host(
                X_val.data() + start * img_size, static_cast<int>(cur_B), channels, height, width, use_gpu
            );

            const Tensor4D& val_logits = model.forward(X_batch_tensor, false);
            double v_loss = criterion.forward_backward(
                val_logits, Y_val.data() + start * tgt_size, false, use_gpu
            );
            val_loss_sum += v_loss;
            va_tp += criterion.last_tp;
            va_fp += criterion.last_fp;
            va_fn += criterion.last_fn;
        }

        double tr_loss = train_loss_sum / static_cast<double>(num_train);
        double va_loss = val_loss_sum / static_cast<double>(num_val);
        double tr_f1 = (2.0 * tr_tp) / std::max(2.0 * tr_tp + tr_fp + tr_fn, 1.0);
        double va_f1 = (2.0 * va_tp) / std::max(2.0 * va_tp + va_fp + va_fn, 1.0);

        std::string mark = "";
        if (va_loss < best_val_loss) {
            best_val_loss = va_loss;
            wait = 0;
            model.save_weights("Flower_Detection_Model_GPU.bin");
            mark = " [Best Saved]";
        } else {
            ++wait;
        }

        std::cout << "Epoch " << std::setw(3) << epoch << "/" << epochs
                  << " - loss: " << std::fixed << std::setprecision(4) << tr_loss
                  << " - f1: " << tr_f1
                  << " - val_loss: " << va_loss
                  << " - val_f1: " << va_f1 << mark << std::endl;

        if (wait >= patience) {
            std::cout << "[Early Stopping] Không cải thiện val_loss sau " << patience << " epoch." << std::endl;
            break;
        }
    }

    std::cout << "\n[Lib_C++] Hoàn tất! Trọng số tốt nhất đã lưu tại: Flower_Detection_Model_GPU.bin" << std::endl;
    return 0;
}