#pragma once

// Общий код для всех лабораторных: матрица, чтение/запись файлов, таймер, запись замеров в CSV.
// В src/lab_XX/ лежит только сам способ умножения.

#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>  // SetConsoleOutputCP: русский текст в консоли Windows
#endif

#include <chrono>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace pp {

// Квадратная матрица N x N.
// Хранится построчно в одном непрерывном векторе: элемент (i, j) лежит в data[i * n + j].
// Один кусок памяти вместо vector<vector<double>> — меньше промахов кэша,
// и матрицу можно передать целиком (пригодится для MPI и CUDA).
struct Matrix {
    std::size_t n = 0;
    std::vector<double> data;

    Matrix() = default;
    explicit Matrix(std::size_t size) : n(size), data(size * size, 0.0) {}

    double& operator()(std::size_t i, std::size_t j) { return data[i * n + j]; }
    double operator()(std::size_t i, std::size_t j) const { return data[i * n + j]; }
};

// Читает матрицу из текстового файла.
// Формат: строки, начинающиеся с '#', — комментарии; затем N строк по N чисел через пробел.
// Размер N определяется по количеству чисел в первой строке данных.
inline Matrix read_matrix(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("не удалось открыть файл: " + path);
    std::ostringstream buf;
    buf << in.rdbuf();
    const std::string text = buf.str();

    Matrix m;
    std::size_t rows = 0;
    std::size_t pos = 0;
    while (pos < text.size()) {
        std::size_t end = text.find('\n', pos);
        if (end == std::string::npos) end = text.size();

        const std::size_t first = text.find_first_not_of(" \t\r", pos);
        if (first < end && text[first] != '#') {  // пустые строки и комментарии пропускаем
            const char* p = text.c_str() + first;
            const char* line_end = text.c_str() + end;
            std::size_t count = 0;
            while (true) {
                // Пробелы и '\r' (переносы строк Windows) пропускаем сами: strtod пропустил бы
                // и '\n' и прочитал бы число уже из следующей строки
                while (p < line_end && (*p == ' ' || *p == '\t' || *p == '\r')) ++p;
                if (p >= line_end) break;
                char* next = nullptr;
                const double value = std::strtod(p, &next);
                if (next == p) break;  // дальше не число
                m.data.push_back(value);
                ++count;
                p = next;
            }
            if (rows == 0) {
                m.n = count;
                m.data.reserve(m.n * m.n);
            } else if (count != m.n) {
                throw std::runtime_error(path + ": в строке " + std::to_string(rows + 1) + " " +
                                         std::to_string(count) + " чисел, ожидалось " +
                                         std::to_string(m.n));
            }
            ++rows;
        }
        pos = end + 1;
    }
    if (rows == 0 || rows != m.n) {
        throw std::runtime_error(path + ": матрица не квадратная");
    }
    return m;
}

// Записывает матрицу в тот же формат. Каждая строка header пишется как комментарий "# ...".
inline void write_matrix(const std::string& path, const Matrix& m,
                         const std::vector<std::string>& header = {}) {
    std::FILE* f = std::fopen(path.c_str(), "w");
    if (!f) throw std::runtime_error("не удалось создать файл: " + path);
    for (const auto& line : header) std::fprintf(f, "# %s\n", line.c_str());
    // %.17g: целые числа печатаются без дробной части, дробные — с полной точностью double
    for (std::size_t i = 0; i < m.n; ++i) {
        for (std::size_t j = 0; j < m.n; ++j) {
            std::fprintf(f, j + 1 < m.n ? "%.17g " : "%.17g\n", m(i, j));
        }
    }
    if (std::fclose(f) != 0) throw std::runtime_error("ошибка записи файла: " + path);
}

// Секундомер на монотонных часах (steady_clock не скачет при смене системного времени)
class Timer {
public:
    Timer() : start_(Clock::now()) {}
    void reset() { start_ = Clock::now(); }
    double seconds() const {
        return std::chrono::duration<double>(Clock::now() - start_).count();
    }

private:
    typedef std::chrono::steady_clock Clock;
    Clock::time_point start_;
};

// printf-форматирование одного числа в строку
inline std::string fmt(const char* format, double value) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), format, value);
    return buf;
}

// Дописывает замеры в CSV (по строке на повтор); если файл новый — сначала заголовок.
// Колонки: lab, variant (способ/параметр), n, workers (потоки/процессы), run, time_s, gflops.
inline void append_csv(const std::string& path, const std::string& lab, const std::string& variant,
                       std::size_t n, int workers, const std::vector<double>& times) {
    bool need_header = true;
    {
        std::ifstream check(path);
        need_header = !check || check.peek() == std::ifstream::traits_type::eof();
    }
    std::ofstream out(path, std::ios::app);
    if (!out) throw std::runtime_error("не удалось открыть CSV: " + path);
    if (need_header) out << "lab,variant,n,workers,run,time_s,gflops\n";

    const double flops = 2.0 * n * n * n;
    for (std::size_t r = 0; r < times.size(); ++r) {
        out << lab << "," << variant << "," << n << "," << workers << "," << r + 1 << ","
            << fmt("%.9f", times[r]) << "," << fmt("%.4f", flops / times[r] / 1e9) << "\n";
    }
}

// Включает UTF-8 в консоли Windows (на Linux ничего не делает)
inline void setup_console() {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif
}

}  // namespace pp
