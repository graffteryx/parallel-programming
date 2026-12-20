// Лабораторная работа №4. Умножение квадратных матриц на видеокарте (CUDA).
//
//   lab_04 A_FILE B_FILE C_FILE [--config KERNEL:BXxBY[:double]] [--repeat R] [--csv FILE]
//
//   --config    ядро и размер блока потоков, по умолчанию tiled:16x16
//               KERNEL = naive  — каждый поток считает один элемент C, читая данные из глобальной памяти
//               KERNEL = tiled  — то же, но блок потоков подгружает плитки A и B в разделяемую память
//               BXxBY  — размер блока потоков (для tiled только 8x8, 16x16 или 32x32)
//               :double — считать в double (по умолчанию float)
//   --repeat R  сколько раз повторить умножение, по умолчанию 1
//   --csv FILE  дописать замеры в CSV: строка "<конфигурация>" — время ядра,
//               строка "<конфигурация>_total" — время вместе с копированием матриц на видеокарту и обратно
//
// Почему float даёт точный результат: элементы матриц — целые от -10 до 10, поэтому все
// промежуточные суммы — целые числа по модулю не больше 100 * N (200 000 при N = 2000).
// Это меньше 2^24, а такие целые float хранит без округления.

#include <cuda_runtime.h>

#include <algorithm>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#include "matrix.hpp"

#define CUDA_CHECK(call)                                                                  \
    do {                                                                                  \
        cudaError_t err_ = (call);                                                        \
        if (err_ != cudaSuccess) {                                                        \
            throw std::runtime_error(std::string(#call) + ": " + cudaGetErrorString(err_)); \
        }                                                                                 \
    } while (0)

// ---------------------------------------------------------------- ядра

// Простое ядро: один поток — один элемент C[row][col].
// Соседние потоки варпа (по threadIdx.x) берут соседние столбцы, поэтому чтение B[k][col]
// объединяется в одну транзакцию, а A[row][k] у них общий.
template <typename T>
__global__ void naive_kernel(const T* A, const T* B, T* C, int n) {
    const int row = blockIdx.y * blockDim.y + threadIdx.y;
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < n && col < n) {
        T sum = 0;
        for (int k = 0; k < n; ++k) {
            sum += A[row * n + k] * B[k * n + col];
        }
        C[row * n + col] = sum;
    }
}

// Ядро с разделяемой памятью. Блок TILE x TILE потоков считает квадрат C того же размера.
// Матрицы проходятся плитками TILE x TILE: каждый поток загружает по одному элементу A и B
// в разделяемую память блока, после синхронизации все потоки используют плитку TILE раз.
// Так каждый элемент из глобальной памяти читается в TILE раз реже, чем в простом ядре.
template <typename T, int TILE>
__global__ void tiled_kernel(const T* A, const T* B, T* C, int n) {
    __shared__ T As[TILE][TILE];
    __shared__ T Bs[TILE][TILE];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row = blockIdx.y * TILE + ty;
    const int col = blockIdx.x * TILE + tx;

    T sum = 0;
    for (int t = 0; t < (n + TILE - 1) / TILE; ++t) {
        const int a_col = t * TILE + tx;
        const int b_row = t * TILE + ty;
        // за краем матрицы (если N не делится на TILE) кладём нули
        As[ty][tx] = (row < n && a_col < n) ? A[row * n + a_col] : T(0);
        Bs[ty][tx] = (b_row < n && col < n) ? B[b_row * n + col] : T(0);
        __syncthreads();  // плитка загружена целиком

        for (int k = 0; k < TILE; ++k) {
            sum += As[ty][k] * Bs[k][tx];
        }
        __syncthreads();  // все дочитали плитку, можно грузить следующую
    }
    if (row < n && col < n) {
        C[row * n + col] = sum;
    }
}

// ---------------------------------------------------------------- параметры

struct Config {
    std::string kernel = "tiled";
    int bx = 16, by = 16;
    bool fp64 = false;

    std::string name() const {
        return kernel + "_" + std::to_string(bx) + "x" + std::to_string(by) + (fp64 ? "_fp64" : "");
    }
};

bool parse_config(const std::string& text, Config& cfg) {
    // KERNEL:BXxBY[:double]
    const std::size_t c1 = text.find(':');
    if (c1 == std::string::npos) return false;
    cfg.kernel = text.substr(0, c1);
    std::string rest = text.substr(c1 + 1);
    const std::size_t c2 = rest.find(':');
    std::string precision = "float";
    if (c2 != std::string::npos) {
        precision = rest.substr(c2 + 1);
        rest = rest.substr(0, c2);
    }
    const std::size_t x = rest.find('x');
    if (x == std::string::npos) return false;
    cfg.bx = std::atoi(rest.substr(0, x).c_str());
    cfg.by = std::atoi(rest.substr(x + 1).c_str());
    cfg.fp64 = precision == "double";

    if (precision != "float" && precision != "double") return false;
    if (cfg.bx < 1 || cfg.by < 1 || cfg.bx * cfg.by > 1024) return false;  // максимум потоков в блоке
    if (cfg.kernel == "naive") return true;
    if (cfg.kernel == "tiled") return cfg.bx == cfg.by && (cfg.bx == 8 || cfg.bx == 16 || cfg.bx == 32);
    return false;
}

struct Options {
    std::string a_path, b_path, c_path;
    Config cfg;
    int repeat = 1;
    std::string csv_path;
};

bool parse_args(int argc, char** argv, Options& opt) {
    std::vector<std::string> positional;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--config" && i + 1 < argc) {
            if (!parse_config(argv[++i], opt.cfg)) return false;
        } else if (arg == "--repeat" && i + 1 < argc) {
            opt.repeat = std::atoi(argv[++i]);
        } else if (arg == "--csv" && i + 1 < argc) {
            opt.csv_path = argv[++i];
        } else if (!arg.empty() && arg[0] == '-') {
            return false;
        } else {
            positional.push_back(arg);
        }
    }
    if (positional.size() != 3 || opt.repeat < 1) return false;
    opt.a_path = positional[0];
    opt.b_path = positional[1];
    opt.c_path = positional[2];
    return true;
}

// ---------------------------------------------------------------- запуск на видеокарте

template <typename T>
void launch(const Config& cfg, dim3 grid, dim3 block, const T* dA, const T* dB, T* dC, int n) {
    if (cfg.kernel == "naive") {
        naive_kernel<T><<<grid, block>>>(dA, dB, dC, n);
    } else if (cfg.bx == 8) {
        tiled_kernel<T, 8><<<grid, block>>>(dA, dB, dC, n);
    } else if (cfg.bx == 16) {
        tiled_kernel<T, 16><<<grid, block>>>(dA, dB, dC, n);
    } else {
        tiled_kernel<T, 32><<<grid, block>>>(dA, dB, dC, n);
    }
}

struct Timings {
    std::vector<double> kernel;  // только вычисления на видеокарте, с
    std::vector<double> total;   // копирование A и B на видеокарту + ядро + копирование C обратно, с
};

template <typename T>
Timings run_on_gpu(const Options& opt, const pp::Matrix& a, const pp::Matrix& b, pp::Matrix& c,
                   dim3 grid, dim3 block) {
    const int n = static_cast<int>(a.n);
    const std::size_t count = a.n * a.n;
    const std::size_t bytes = count * sizeof(T);

    // Подготовка на процессоре (в замер не входит): double -> T
    std::vector<T> hA(a.data.begin(), a.data.end());
    std::vector<T> hB(b.data.begin(), b.data.end());
    std::vector<T> hC(count);

    T *dA = NULL, *dB = NULL, *dC = NULL;
    CUDA_CHECK(cudaMalloc((void**)&dA, bytes));
    CUDA_CHECK(cudaMalloc((void**)&dB, bytes));
    CUDA_CHECK(cudaMalloc((void**)&dC, bytes));

    cudaEvent_t e_start, e_kernel_start, e_kernel_stop, e_stop;
    CUDA_CHECK(cudaEventCreate(&e_start));
    CUDA_CHECK(cudaEventCreate(&e_kernel_start));
    CUDA_CHECK(cudaEventCreate(&e_kernel_stop));
    CUDA_CHECK(cudaEventCreate(&e_stop));

    // Прогревочный запуск: первый вызов включает инициализацию драйвера, его не меряем
    CUDA_CHECK(cudaMemcpy(dA, hA.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB.data(), bytes, cudaMemcpyHostToDevice));
    launch<T>(opt.cfg, grid, block, dA, dB, dC, n);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());

    Timings timings;
    for (int r = 0; r < opt.repeat; ++r) {
        CUDA_CHECK(cudaEventRecord(e_start, 0));
        CUDA_CHECK(cudaMemcpy(dA, hA.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, hB.data(), bytes, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaEventRecord(e_kernel_start, 0));
        launch<T>(opt.cfg, grid, block, dA, dB, dC, n);
        CUDA_CHECK(cudaEventRecord(e_kernel_stop, 0));
        CUDA_CHECK(cudaMemcpy(hC.data(), dC, bytes, cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaEventRecord(e_stop, 0));
        CUDA_CHECK(cudaEventSynchronize(e_stop));
        CUDA_CHECK(cudaGetLastError());

        float kernel_ms = 0.0f, total_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&kernel_ms, e_kernel_start, e_kernel_stop));
        CUDA_CHECK(cudaEventElapsedTime(&total_ms, e_start, e_stop));
        timings.kernel.push_back(kernel_ms / 1000.0);
        timings.total.push_back(total_ms / 1000.0);
    }

    c.data.assign(hC.begin(), hC.end());

    cudaEventDestroy(e_start);
    cudaEventDestroy(e_kernel_start);
    cudaEventDestroy(e_kernel_stop);
    cudaEventDestroy(e_stop);
    cudaFree(dA);
    cudaFree(dB);
    cudaFree(dC);
    return timings;
}

double mean(const std::vector<double>& v) {
    return std::accumulate(v.begin(), v.end(), 0.0) / v.size();
}

// ---------------------------------------------------------------- main

int main(int argc, char** argv) {
    pp::setup_console();

    Options opt;
    if (!parse_args(argc, argv, opt)) {
        std::cerr << "usage: lab_04 A_FILE B_FILE C_FILE [--config KERNEL:BXxBY[:double]] "
                     "[--repeat R] [--csv FILE]\n"
                     "  KERNEL: naive или tiled (для tiled блок 8x8, 16x16 или 32x32)\n";
        return 2;
    }

    try {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        const std::string device = std::string(prop.name) + " (compute capability " +
                                   std::to_string(prop.major) + "." + std::to_string(prop.minor) +
                                   ", " + std::to_string(prop.multiProcessorCount) + " SM)";

        const pp::Matrix a = pp::read_matrix(opt.a_path);
        const pp::Matrix b = pp::read_matrix(opt.b_path);
        if (a.n != b.n) {
            std::cerr << "lab_04: размеры матриц не совпадают: " << a.n << " и " << b.n << "\n";
            return 1;
        }
        const std::size_t n = a.n;
        const Config& cfg = opt.cfg;

        const dim3 block(cfg.bx, cfg.by);
        const dim3 grid((static_cast<unsigned>(n) + cfg.bx - 1) / cfg.bx,
                        (static_cast<unsigned>(n) + cfg.by - 1) / cfg.by);

        std::cout << "lab_04: N = " << n << ", " << device << "\n"
                  << "  ядро " << cfg.kernel << ", блок " << cfg.bx << "x" << cfg.by << ", сетка "
                  << grid.x << "x" << grid.y << " блоков, " << (cfg.fp64 ? "double" : "float")
                  << ", повторов " << opt.repeat << "\n";

        pp::Matrix c(n);
        const Timings t = cfg.fp64 ? run_on_gpu<double>(opt, a, b, c, grid, block)
                                   : run_on_gpu<float>(opt, a, b, c, grid, block);

        const double flops = 2.0 * n * n * n;
        for (std::size_t r = 0; r < t.kernel.size(); ++r) {
            std::cout << "  запуск " << r + 1 << ": ядро " << pp::fmt("%.6f", t.kernel[r]) << " с ("
                      << pp::fmt("%.1f", flops / t.kernel[r] / 1e9) << " GFLOPS), вместе с копированием "
                      << pp::fmt("%.6f", t.total[r]) << " с\n";
        }
        const double k_avg = mean(t.kernel), t_avg = mean(t.total);
        std::cout << "  среднее: ядро " << pp::fmt("%.6f", k_avg) << " с ("
                  << pp::fmt("%.1f", flops / k_avg / 1e9) << " GFLOPS), с копированием "
                  << pp::fmt("%.6f", t_avg) << " с\n";

        std::string kernel_times;
        for (std::size_t r = 0; r < t.kernel.size(); ++r) {
            kernel_times += (r ? " " : "") + pp::fmt("%.9f", t.kernel[r]);
        }
        pp::write_matrix(opt.c_path, c,
                         {"lab_04: CUDA matrix multiplication, config " + cfg.name(),
                          "device = " + device,
                          "N = " + std::to_string(n),
                          "block = " + std::to_string(cfg.bx) + "x" + std::to_string(cfg.by),
                          "grid = " + std::to_string(grid.x) + "x" + std::to_string(grid.y),
                          "precision = " + std::string(cfg.fp64 ? "double" : "float"),
                          "flops = " + pp::fmt("%.0f", flops),
                          "repeats = " + std::to_string(opt.repeat),
                          "kernel_time_s = " + kernel_times,
                          "kernel_time_avg_s = " + pp::fmt("%.9f", k_avg),
                          "total_time_avg_s = " + pp::fmt("%.9f", t_avg),
                          "gflops = " + pp::fmt("%.4f", flops / k_avg / 1e9)});
        std::cout << "  результат записан в " << opt.c_path << "\n";

        if (!opt.csv_path.empty()) {
            const int threads = cfg.bx * cfg.by;
            pp::append_csv(opt.csv_path, "lab_04", cfg.name(), n, threads, t.kernel);
            pp::append_csv(opt.csv_path, "lab_04", cfg.name() + "_total", n, threads, t.total);
        }
    } catch (const std::exception& e) {
        std::cerr << "lab_04: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
