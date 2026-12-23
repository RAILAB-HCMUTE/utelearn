# Hướng dẫn cài đặt thư viện Eigen cho `utelearn_cpp`

Thư viện **`utelearn_cpp`** sử dụng **Eigen** — một thư viện C++ dạng *header-only* (chỉ gồm các file `.h`/header, **không cần cài đặt phức tạp hay biên dịch trước**) để tối ưu các phép toán ma trận.

Để biên dịch các file mã nguồn trong `utelearn_cpp/mlp/`, bạn chỉ cần tải Eigen về máy và trỏ đường dẫn cho trình biên dịch.

---

## Cách 1: Tải trực tiếp và chép vào dự án (Khuyên dùng - Đơn giản nhất)

Cách này giúp bạn không cần cấu hình biến môi trường hay gõ thêm cờ `-I` dài khi biên dịch.

1. **Tải Eigen:**
   * Truy cập trang chủ chính thức: <https://eigen.tuxfamily.org>
   * Tải bản **Latest stable release** (dạng file nén `.zip`, ví dụ `eigen-3.4.0.zip`).
2. **Giải nén:**
   * Giải nén file vừa tải về. Bên trong thư mục vừa giải nén (ví dụ `eigen-3.4.0/`), bạn sẽ thấy một thư mục con tên là **`Eigen/`** (bên trong có chứa file `Dense`).
3. **Chép vào dự án:**
   * Sao chép toàn bộ thư mục con **`Eigen/`** đó và dán vào bên trong thư mục **`Lib_C++/`** của dự án.
   * Đảm bảo cấu trúc đường dẫn sau khi chép phải đúng như sau:

     ```text
     utelearn_cpp/
     └── mlp/
         ├── Lib_C++/
         │   ├── Eigen/          <-- Thư mục bạn vừa chép vào
         │   │   ├── Dense       <-- Phải thấy file này nằm ngay bên trong Eigen/
         │   │   └── ...
         │   ├── Matrix.hpp
         │   ├── Dense.hpp
         │   └── ...
         ├── train_model.cpp
         └── how_to_install-eigen.md
     ```
4. **Biên dịch và chạy:** Mở terminal (CMD hoặc PowerShell) tại thư mục `utelearn_cpp/mlp/` và chạy:

   ```bash
   g++ -std=c++17 -O3 -march=native -ILib_C++ train_model.cpp -o train_model.exe
   ```

   *(Nếu biên dịch file có sử dụng OpenMP như `Convolution.hpp`, thêm cờ `-fopenmp` vào lệnh trên.)*

> **Lưu ý khi dùng Git:** File `.gitignore` của dự án đã cấu hình sẵn dòng `Eigen/` nên thư mục này sẽ không bị đẩy nhầm lên GitHub khi bạn commit.

---

## Cách 2: Để Eigen ở thư mục dùng chung trên máy

Nếu bạn làm nhiều dự án C++ khác nhau và không muốn chép lặp lại thư mục `Eigen/`:

1. Giải nén Eigen vào một vị trí cố định, ví dụ: `C:\Libraries\eigen-3.4.0\` (đảm bảo tồn tại file `C:\Libraries\eigen-3.4.0\Eigen\Dense`).
2. Khi biên dịch, truyền đường dẫn thư mục cha chứa `Eigen/` qua cờ **`-I`**:

   ```bash
   g++ -std=c++17 -O3 -march=native -ILib_C++ -I"C:\Libraries\eigen-3.4.0" train_model.cpp -o train_model.exe
   ```

   *(Trên **Visual Studio / MSVC**, mở Project Properties -> C/C++ -> General -> **Additional Include Directories** và thêm `C:\Libraries\eigen-3.4.0`.)*

---

## Cách 3: Cài đặt nhanh qua trình quản lý gói

* **Ubuntu / Debian (WSL):**

  ```bash
  sudo apt update
  sudo apt install libeigen3-dev
  ```

  Sau đó biên dịch với cờ `-I/usr/include/eigen3`:

  ```bash
  g++ -std=c++17 -O3 -march=native -ILib_C++ -I/usr/include/eigen3 train_model.cpp -o train_model
  ```
* **macOS (Homebrew):**

  ```bash
  brew install eigen
  ```

  Sau đó biên dịch với cờ `-I$(brew --prefix eigen)/include/eigen3`.
* **Windows (MSYS2 / MinGW64):**

  ```bash
  pacman -S mingw-w64-x86_64-eigen3
  ```

---

## Xử lý lỗi thường gặp

* **Lỗi `fatal error: Eigen/Dense: No such file or directory`**
  * Kiểm tra lại đường dẫn bạn trỏ tới: phải là **thư mục cha chứa thư mục `Eigen/`**, không trỏ sâu vào bên trong `Eigen/`.
  * Đúng: `-I"C:\Libraries\eigen-3.4.0"` (vì bên trong có `Eigen\Dense`).
  * Sai: `-I"C:\Libraries\eigen-3.4.0\Eigen"`.
* **Lỗi liên quan đến `std::clamp`**
  * Bắt buộc phải có cờ **`-std=c++17`** (trên `g++`/Clang) hoặc `/std:c++17` (trên MSVC) khi biên dịch.