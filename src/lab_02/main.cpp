// Лабораторная работа №2. Умножение квадратных матриц с OpenMP.
//
//   lab_02 A_FILE B_FILE C_FILE [--threads T] [--repeat R] [--csv FILE]
//
//   A_FILE, B_FILE  исходные матрицы (формат описан в src/matrix.hpp)
//   C_FILE          куда записать результат C = A * B (с временем и параметрами в комментариях)
//   --threads T     число потоков OpenMP (по умолчанию — сколько выберет OpenMP, обычно все ядра)
//   --repeat R      сколько раз повторить умножение, по умолчанию 1
//   --csv FILE      дописать замеры в CSV-файл
//
// За основу взята версия i-k-j из ЛР1. Распараллелен внешний цикл по строкам:
// каждая строка C считается независимо, поэтому потоки не пишут в одни и те же ячейки
// и синхронизация внутри цикла не нужна.

#include <omp.h>

#include <algorithm>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#include "matrix.hpp"

namespace {

void multiply_omp(const pp::Matrix& a, const pp::Matrix& b, pp::Matrix& c) {
    // int, а не size_t: OpenMP 2.0 в MSVC требует знаковую переменную цикла
    const int n = static_cast<int>(a.n);
    const double* A = a.data.data();
    const double* B = b.data.data();
    double* C = c.data.data();

    // Строки делятся между потоками поровну заранее (schedule(static)):
    // работа на каждую строку одинаковая, так что балансировка на лету не нужна
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; ++i) {
        double* c_row = C + static_cast<std::size_t>(i) * n;
        std::fill(c_row, c_row + n, 0.0);
        for (int k = 0; k < n; ++k) {
            const double a_ik = A[static_cast<std::size_t>(i) * n + k];
            const double* b_row = B + static_cast<std::size_t>(k) * n;
            for (int j = 0; j < n; ++j) {
                c_row[j] += a_ik * b_row[j];
            }
        }
    }
}

struct Options {
    std::string a_path, b_path, c_path;
    int threads = 0;  // 0 — не задавать, оставить выбор OpenMP
    int repeat = 1;
    std::string csv_path;
};

bool parse_args(int argc, char** argv, Options& opt) {
    std::vector<std::string> positional;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--threads" && i + 1 < argc) {
            opt.threads = std::atoi(argv[++i]);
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
    if (positional.size() != 3 || opt.repeat < 1 || opt.threads < 0) return false;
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
        std::cerr << "usage: lab_02 A_FILE B_FILE C_FILE [--threads T] [--repeat R] [--csv FILE]\n";
        return 2;
    }

    try {
        const pp::Matrix a = pp::read_matrix(opt.a_path);
        const pp::Matrix b = pp::read_matrix(opt.b_path);
        if (a.n != b.n) {
            std::cerr << "lab_02: размеры матриц не совпадают: " << a.n << " и " << b.n << "\n";
            return 1;
        }

        if (opt.threads > 0) omp_set_num_threads(opt.threads);
        int threads = 0;
#pragma omp parallel
        {
#pragma omp single
            threads = omp_get_num_threads();  // сколько потоков реально запущено
        }

        const std::size_t n = a.n;
        const double flops = 2.0 * n * n * n;
        std::cout << "lab_02: N = " << n << ", потоков " << threads << " (процессоров в системе "
                  << omp_get_num_procs() << "), повторов " << opt.repeat << "\n";

        pp::Matrix c(n);
        std::vector<double> times;
        for (int r = 0; r < opt.repeat; ++r) {
            const double start = omp_get_wtime();
            multiply_omp(a, b, c);
            const double t = omp_get_wtime() - start;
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
                         {"lab_02: OpenMP matrix multiplication (loop order ikj)",
                          "N = " + std::to_string(n),
                          "threads = " + std::to_string(threads),
                          "elements = " + std::to_string(n * n),
                          "flops = " + pp::fmt("%.0f", flops),
                          "repeats = " + std::to_string(opt.repeat),
                          "time_s = " + all_times,
                          "time_avg_s = " + pp::fmt("%.9f", avg),
                          "time_min_s = " + pp::fmt("%.9f", best),
                          "gflops = " + pp::fmt("%.4f", flops / avg / 1e9)});
        std::cout << "  результат записан в " << opt.c_path << "\n";

        if (!opt.csv_path.empty()) {
            pp::append_csv(opt.csv_path, "lab_02", "omp", n, threads, times);
        }
    } catch (const std::exception& e) {
        std::cerr << "lab_02: " << e.what() << "\n";
        return 1;
    }
    return 0;
}
