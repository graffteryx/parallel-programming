// Лабораторная работа №1. Последовательное умножение квадратных матриц.
//
//   lab_01 A_FILE B_FILE C_FILE [--order ikj|ijk] [--repeat R] [--csv FILE]
//
//   A_FILE, B_FILE  исходные матрицы (формат описан в src/matrix.hpp)
//   C_FILE          куда записать результат C = A * B; в начале файла — комментарии
//                   с временем выполнения и объёмом задачи
//   --order         порядок циклов: ikj (по умолчанию) или ijk
//   --repeat R      сколько раз повторить умножение (для усреднения), по умолчанию 1
//   --csv FILE      дописать замеры в CSV-файл (по строке на каждый повтор)
//
// Время меряется только для самого умножения: чтение и запись файлов в замер не входят.

#include <algorithm>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#include "matrix.hpp"

namespace {

// Классический порядок i-j-k: C[i][j] = сумма по k A[i][k] * B[k][j].
// Во внутреннем цикле B читается по столбцу (шаг N элементов) -> много промахов кэша.
void multiply_ijk(const pp::Matrix& a, const pp::Matrix& b, pp::Matrix& c) {
    const std::size_t n = a.n;
    const double* A = a.data.data();
    const double* B = b.data.data();
    double* C = c.data.data();

    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j < n; ++j) {
            double sum = 0.0;
            for (std::size_t k = 0; k < n; ++k) {
                sum += A[i * n + k] * B[k * n + j];  // B[k][j]: прыжок на n элементов
            }
            C[i * n + j] = sum;
        }
    }
}

// Порядок i-k-j: та же сумма, но внутренний цикл идёт по строке B и строке C подряд.
// Доступ к памяти последовательный, компилятор может векторизовать цикл.
void multiply_ikj(const pp::Matrix& a, const pp::Matrix& b, pp::Matrix& c) {
    const std::size_t n = a.n;
    const double* A = a.data.data();
    const double* B = b.data.data();
    double* C = c.data.data();

    std::fill(c.data.begin(), c.data.end(), 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        double* c_row = C + i * n;              // строка i результата
        for (std::size_t k = 0; k < n; ++k) {
            const double a_ik = A[i * n + k];   // одно число из A
            const double* b_row = B + k * n;    // строка k матрицы B
            for (std::size_t j = 0; j < n; ++j) {
                c_row[j] += a_ik * b_row[j];    // обе строки читаются подряд
            }
        }
    }
}

struct Options {
    std::string a_path, b_path, c_path;
    std::string order = "ikj";
    int repeat = 1;
    std::string csv_path;
};

bool parse_args(int argc, char** argv, Options& opt) {
    std::vector<std::string> positional;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--order" && i + 1 < argc) {
            opt.order = argv[++i];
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
    if (opt.order != "ikj" && opt.order != "ijk") return false;
    opt.a_path = positional[0];
    opt.b_path = positional[1];
    opt.c_path = positional[2];
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    pp::setup_console();

    Options opt;
    if (!parse_args(argc, argv, opt)) {
        std::cerr << "usage: lab_01 A_FILE B_FILE C_FILE [--order ikj|ijk] [--repeat R] "
                     "[--csv FILE]\n";
        return 2;
    }

    try {
        const pp::Matrix a = pp::read_matrix(opt.a_path);
        const pp::Matrix b = pp::read_matrix(opt.b_path);
        if (a.n != b.n) {
            std::cerr << "lab_01: размеры матриц не совпадают: " << a.n << " и " << b.n << "\n";
            return 1;
        }

        const std::size_t n = a.n;
        const double flops = 2.0 * n * n * n;  // N^3 умножений + N^3 сложений
        const double memory_mb = 3.0 * n * n * sizeof(double) / (1024.0 * 1024.0);

        std::cout << "lab_01: N = " << n << ", порядок циклов " << opt.order << ", повторов "
                  << opt.repeat << "\n"
                  << "  объём задачи: " << n * n << " элементов в матрице, "
                  << pp::fmt("%.3g", flops) << " операций (2*N^3), "
                  << pp::fmt("%.1f", memory_mb) << " МБ на три матрицы\n";

        pp::Matrix c(n);
        std::vector<double> times;
        for (int r = 0; r < opt.repeat; ++r) {
            pp::Timer timer;
            if (opt.order == "ijk") {
                multiply_ijk(a, b, c);
            } else {
                multiply_ikj(a, b, c);
            }
            const double t = timer.seconds();
            times.push_back(t);
            std::cout << "  запуск " << r + 1 << ": " << pp::fmt("%.6f", t) << " с ("
                      << pp::fmt("%.2f", flops / t / 1e9) << " GFLOPS)\n";
        }

        const double avg = std::accumulate(times.begin(), times.end(), 0.0) / times.size();
        const double best = *std::min_element(times.begin(), times.end());
        std::cout << "  среднее: " << pp::fmt("%.6f", avg) << " с, минимум: "
                  << pp::fmt("%.6f", best) << " с, " << pp::fmt("%.2f", flops / avg / 1e9)
                  << " GFLOPS\n";

        std::string all_times;
        for (double t : times) all_times += (all_times.empty() ? "" : " ") + pp::fmt("%.9f", t);

        pp::write_matrix(opt.c_path, c,
                         {"lab_01: sequential matrix multiplication, loop order " + opt.order,
                          "N = " + std::to_string(n),
                          "elements = " + std::to_string(n * n),
                          "flops = " + pp::fmt("%.0f", flops),
                          "memory_mb = " + pp::fmt("%.1f", memory_mb),
                          "repeats = " + std::to_string(opt.repeat),
                          "time_s = " + all_times,
                          "time_avg_s = " + pp::fmt("%.9f", avg),
                          "time_min_s = " + pp::fmt("%.9f", best),
                          "gflops = " + pp::fmt("%.4f", flops / avg / 1e9)});
        std::cout << "  результат записан в " << opt.c_path << "\n";

        if (!opt.csv_path.empty()) {
            pp::append_csv(opt.csv_path, "lab_01", opt.order, n, 1, times);
        }
    } catch (const std::exception& e) {
        std::cerr << "lab_01: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
