// Лабораторная работа №3. Умножение квадратных матриц с MPI.
//
//   mpirun -np P lab_03 A_FILE B_FILE C_FILE [--repeat R] [--csv FILE]
//
//   A_FILE, B_FILE  исходные матрицы (формат описан в src/matrix.hpp)
//   C_FILE          куда записать результат C = A * B (с временем и параметрами в комментариях)
//   --repeat R      сколько раз повторить умножение, по умолчанию 1
//   --csv FILE      дописать замеры в CSV-файл
//
// Схема (распределение по строкам):
//   1. процесс 0 читает A и B из файлов;
//   2. строки A делятся между процессами на почти равные полосы (MPI_Scatterv),
//      матрица B целиком рассылается всем (MPI_Bcast);
//   3. каждый процесс умножает свою полосу A на B (тот же цикл i-k-j, что в ЛР1);
//   4. полосы результата собираются на процессе 0 (MPI_Gatherv), он пишет файл.
// В замер времени входят пересылки и вычисления, но не чтение и запись файлов.

// Отключаем устаревшие C++-обёртки MPI: с ними некоторые версии mpi.h конфликтуют с <cstdio>
#define MPICH_SKIP_MPICXX
#define OMPI_SKIP_MPICXX 1
#include <mpi.h>

#include <algorithm>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

#include "matrix.hpp"

namespace {

// Умножение полосы из rows строк матрицы A на всю матрицу B (порядок i-k-j)
void multiply_rows(const double* a_rows, const double* B, double* c_rows, int rows, int n) {
    std::fill(c_rows, c_rows + static_cast<std::size_t>(rows) * n, 0.0);
    for (int i = 0; i < rows; ++i) {
        double* c_row = c_rows + static_cast<std::size_t>(i) * n;
        for (int k = 0; k < n; ++k) {
            const double a_ik = a_rows[static_cast<std::size_t>(i) * n + k];
            const double* b_row = B + static_cast<std::size_t>(k) * n;
            for (int j = 0; j < n; ++j) {
                c_row[j] += a_ik * b_row[j];
            }
        }
    }
}

struct Options {
    std::string a_path, b_path, c_path;
    int repeat = 1;
    std::string csv_path;
};

bool parse_args(int argc, char** argv, Options& opt) {
    std::vector<std::string> positional;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--repeat" && i + 1 < argc) {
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

}  // namespace

int main(int argc, char** argv) {
    MPI_Init(&argc, &argv);
    pp::setup_console();

    int rank = 0, size = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    Options opt;
    if (!parse_args(argc, argv, opt)) {
        if (rank == 0) {
            std::cerr << "usage: mpirun -np P lab_03 A_FILE B_FILE C_FILE [--repeat R] "
                         "[--csv FILE]\n";
        }
        MPI_Finalize();
        return 2;
    }

    // 1. Процесс 0 читает исходные матрицы, остальные пока ждут
    pp::Matrix a, b;
    int n = 0;
    if (rank == 0) {
        try {
            a = pp::read_matrix(opt.a_path);
            b = pp::read_matrix(opt.b_path);
            if (a.n != b.n) throw std::runtime_error("размеры матриц A и B не совпадают");
            n = static_cast<int>(a.n);
        } catch (const std::exception& e) {
            std::cerr << "lab_03: " << e.what() << "\n";
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }
    MPI_Bcast(&n, 1, MPI_INT, 0, MPI_COMM_WORLD);

    // Полосы строк: первые n % size процессов получают на одну строку больше,
    // так что делится без остатка при любом N и любом числе процессов
    std::vector<int> counts(size), displs(size);
    for (int p = 0, offset = 0; p < size; ++p) {
        const int rows = n / size + (p < n % size ? 1 : 0);
        counts[p] = rows * n;  // в элементах, а не в строках
        displs[p] = offset;
        offset += counts[p];
    }
    const int my_rows = counts[rank] / n;

    std::vector<double> a_local(counts[rank]);
    std::vector<double> c_local(counts[rank]);
    if (rank != 0) b = pp::Matrix(static_cast<std::size_t>(n));  // место под копию B
    pp::Matrix c;
    if (rank == 0) c = pp::Matrix(static_cast<std::size_t>(n));

    std::vector<double> times, compute_times;
    for (int r = 0; r < opt.repeat; ++r) {
        MPI_Barrier(MPI_COMM_WORLD);  // все стартуют одновременно
        const double t0 = MPI_Wtime();

        // 2. Раздача данных
        MPI_Scatterv(rank == 0 ? a.data.data() : NULL, counts.data(), displs.data(), MPI_DOUBLE,
                     a_local.data(), counts[rank], MPI_DOUBLE, 0, MPI_COMM_WORLD);
        MPI_Bcast(b.data.data(), n * n, MPI_DOUBLE, 0, MPI_COMM_WORLD);

        // 3. Вычисления
        const double t1 = MPI_Wtime();
        multiply_rows(a_local.data(), b.data.data(), c_local.data(), my_rows, n);
        const double my_compute = MPI_Wtime() - t1;

        // 4. Сбор результата на процессе 0
        MPI_Gatherv(c_local.data(), counts[rank], MPI_DOUBLE, rank == 0 ? c.data.data() : NULL,
                    counts.data(), displs.data(), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        const double total = MPI_Wtime() - t0;

        // Время вычислений берём у самого медленного процесса
        double max_compute = 0.0;
        MPI_Reduce(&my_compute, &max_compute, 1, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);
        if (rank == 0) {
            times.push_back(total);
            compute_times.push_back(max_compute);
        }
    }

    int status = 0;
    if (rank == 0) {
        const double flops = 2.0 * n * n * static_cast<double>(n);
        const double avg = std::accumulate(times.begin(), times.end(), 0.0) / times.size();
        const double best = *std::min_element(times.begin(), times.end());
        const double avg_compute =
            std::accumulate(compute_times.begin(), compute_times.end(), 0.0) / compute_times.size();

        std::cout << "lab_03: N = " << n << ", процессов " << size << ", повторов " << opt.repeat
                  << "\n";
        for (std::size_t r = 0; r < times.size(); ++r) {
            std::cout << "  запуск " << r + 1 << ": " << pp::fmt("%.6f", times[r]) << " с ("
                      << pp::fmt("%.2f", flops / times[r] / 1e9) << " GFLOPS)\n";
        }
        std::cout << "  среднее: " << pp::fmt("%.6f", avg) << " с, из них вычисления "
                  << pp::fmt("%.6f", avg_compute) << " с, пересылки "
                  << pp::fmt("%.6f", avg - avg_compute) << " с\n";

        std::string all_times;
        for (std::size_t r = 0; r < times.size(); ++r) {
            all_times += (r ? " " : "") + pp::fmt("%.9f", times[r]);
        }
        try {
            pp::write_matrix(opt.c_path, c,
                             {"lab_03: MPI matrix multiplication (row striping, loop order ikj)",
                              "N = " + std::to_string(n),
                              "processes = " + std::to_string(size),
                              "elements = " + std::to_string(static_cast<long long>(n) * n),
                              "flops = " + pp::fmt("%.0f", flops),
                              "repeats = " + std::to_string(opt.repeat),
                              "time_s = " + all_times,
                              "time_avg_s = " + pp::fmt("%.9f", avg),
                              "time_min_s = " + pp::fmt("%.9f", best),
                              "compute_avg_s = " + pp::fmt("%.9f", avg_compute),
                              "communication_avg_s = " + pp::fmt("%.9f", avg - avg_compute),
                              "gflops = " + pp::fmt("%.4f", flops / avg / 1e9)});
            if (!opt.csv_path.empty()) {
                pp::append_csv(opt.csv_path, "lab_03", "mpi", static_cast<std::size_t>(n), size,
                               times);
            }
        } catch (const std::exception& e) {
            std::cerr << "lab_03: " << e.what() << "\n";
            status = 1;
        }
    }

    MPI_Finalize();
    return status;
}
