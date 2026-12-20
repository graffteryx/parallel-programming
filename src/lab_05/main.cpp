// Stanford CS149, assignment 1, Program 1 — основная программа из стартового кода
// (https://github.com/stanford-cs149/asst1/tree/master/prog1_mandelbrot_threads).
//
// Изменения относительно стартового кода:
//  * разбор аргументов без getopt.h (её нет в Visual Studio), те же ключи -t/--threads и -v/--view;
//  * ключ -m/--mode block|interleaved — схема раздачи строк потокам (см. mandelbrotThread.cpp);
//  * печать времени работы каждого потока (пункт 3 задания);
//  * ключи --csv и --thread-csv — дописать замеры в CSV для отчёта.

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <algorithm>
#include <string>
#include <vector>

#include "CycleTimer.h"

enum { MODE_BLOCK = 0, MODE_INTERLEAVED = 1 };

extern void mandelbrotSerial(
    float x0, float y0, float x1, float y1,
    int width, int height,
    int startRow, int numRows,
    int maxIterations,
    int output[]);

extern void mandelbrotThread(
    int numThreads,
    float x0, float y0, float x1, float y1,
    int width, int height,
    int maxIterations,
    int output[],
    int mode, double* threadTimes);

extern void writePPMImage(
    int* data,
    int width, int height,
    const char *filename,
    int maxIterations);

void
scaleAndShift(float& x0, float& x1, float& y0, float& y1,
              float scale,
              float shiftX, float shiftY)
{

    x0 *= scale;
    x1 *= scale;
    y0 *= scale;
    y1 *= scale;
    x0 += shiftX;
    x1 += shiftX;
    y0 += shiftY;
    y1 += shiftY;

}

void usage(const char* progname) {
    printf("Usage: %s [options]\n", progname);
    printf("Program Options:\n");
    printf("  -t  --threads <N>     Use N threads\n");
    printf("  -v  --view <INT>      Use specified view settings\n");
    printf("  -m  --mode <MODE>     Work assignment: block (default) or interleaved\n");
    printf("      --csv <FILE>      Append timing results to FILE\n");
    printf("      --thread-csv <F>  Append per-thread times to F\n");
    printf("  -?  --help            This message\n");
}

bool verifyResult (int *gold, int *result, int width, int height) {

    int i, j;

    for (i = 0; i < height; i++) {
        for (j = 0; j < width; j++) {
            if (gold[i * width + j] != result[i * width + j]) {
                printf ("Mismatch : [%d][%d], Expected : %d, Actual : %d\n",
                            i, j, gold[i * width + j], result[i * width + j]);
                return 0;
            }
        }
    }

    return 1;
}

// Дописывает строку в CSV, при создании файла — сначала заголовок
static void appendLine(const std::string& path, const char* header, const std::string& line) {
    FILE* check = fopen(path.c_str(), "r");
    bool needHeader = true;
    if (check) {
        needHeader = fgetc(check) == EOF;
        fclose(check);
    }
    FILE* f = fopen(path.c_str(), "a");
    if (!f) {
        fprintf(stderr, "Cannot open %s\n", path.c_str());
        return;
    }
    if (needHeader) fprintf(f, "%s\n", header);
    fprintf(f, "%s\n", line.c_str());
    fclose(f);
}

int main(int argc, char** argv) {

    const unsigned int width = 1600;
    const unsigned int height = 1200;
    const int maxIterations = 256;
    int numThreads = 2;
    int viewIndex = 1;
    int mode = MODE_BLOCK;
    std::string csvPath, threadCsvPath;

    float x0 = -2;
    float x1 = 1;
    float y0 = -1;
    float y1 = 1;

    // parse commandline options ////////////////////////////////////////////
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const bool hasValue = i + 1 < argc;
        if ((arg == "-t" || arg == "--threads") && hasValue) {
            numThreads = atoi(argv[++i]);
        } else if ((arg == "-v" || arg == "--view") && hasValue) {
            viewIndex = atoi(argv[++i]);
        } else if ((arg == "-m" || arg == "--mode") && hasValue) {
            const std::string m = argv[++i];
            if (m == "block") {
                mode = MODE_BLOCK;
            } else if (m == "interleaved") {
                mode = MODE_INTERLEAVED;
            } else {
                usage(argv[0]);
                return 1;
            }
        } else if (arg == "--csv" && hasValue) {
            csvPath = argv[++i];
        } else if (arg == "--thread-csv" && hasValue) {
            threadCsvPath = argv[++i];
        } else {
            usage(argv[0]);
            return 1;
        }
    }
    if (numThreads < 1) {
        usage(argv[0]);
        return 1;
    }
    // change view settings
    if (viewIndex == 2) {
        float scaleValue = .015f;
        float shiftX = -.986f;
        float shiftY = .30f;
        scaleAndShift(x0, x1, y0, y1, scaleValue, shiftX, shiftY);
    } else if (viewIndex != 1) {
        fprintf(stderr, "Invalid view index\n");
        return 1;
    }
    // end parsing of commandline options

    const char* modeName = mode == MODE_BLOCK ? "block" : "interleaved";
    printf("view %d, %d threads, mode %s\n", viewIndex, numThreads, modeName);

    int* output_serial = new int[width*height];
    int* output_thread = new int[width*height];

    //
    // Run the serial implementation.  Run the code five times and
    // take the minimum to get a good estimate.
    //

    double minSerial = 1e30;
    for (int i = 0; i < 5; ++i) {
       memset(output_serial, 0, width * height * sizeof(int));
        double startTime = CycleTimer::currentSeconds();
        mandelbrotSerial(x0, y0, x1, y1, width, height, 0, height, maxIterations, output_serial);
        double endTime = CycleTimer::currentSeconds();
        minSerial = std::min(minSerial, endTime - startTime);
    }

    printf("[mandelbrot serial]:\t\t[%.3f] ms\n", minSerial * 1000);
    writePPMImage(output_serial, width, height, "mandelbrot-serial.ppm", maxIterations);

    //
    // Run the threaded version
    //

    double minThread = 1e30;
    std::vector<double> threadTimes(numThreads), bestThreadTimes(numThreads);
    for (int i = 0; i < 5; ++i) {
      memset(output_thread, 0, width * height * sizeof(int));
        double startTime = CycleTimer::currentSeconds();
        mandelbrotThread(numThreads, x0, y0, x1, y1, width, height, maxIterations, output_thread,
                         mode, threadTimes.data());
        double endTime = CycleTimer::currentSeconds();
        if (endTime - startTime < minThread) {
            minThread = endTime - startTime;
            bestThreadTimes = threadTimes;  // времена потоков лучшего из пяти запусков
        }
    }

    printf("[mandelbrot thread]:\t\t[%.3f] ms\n", minThread * 1000);
    for (int t = 0; t < numThreads; ++t) {
        printf("\tthread %2d:\t\t[%.3f] ms\n", t, bestThreadTimes[t] * 1000);
    }
    writePPMImage(output_thread, width, height, "mandelbrot-thread.ppm", maxIterations);

    if (! verifyResult (output_serial, output_thread, width, height)) {
        printf ("Error : Output from threads does not match serial output\n");

        delete[] output_serial;
        delete[] output_thread;

        return 1;
    }

    // compute speedup
    printf("\t\t\t\t(%.2fx speedup from %d threads)\n", minSerial/minThread, numThreads);

    char line[256];
    if (!csvPath.empty()) {
        snprintf(line, sizeof(line), "%d,%s,%d,%.4f,%.4f,%.4f", viewIndex, modeName, numThreads,
                 minSerial * 1000, minThread * 1000, minSerial / minThread);
        appendLine(csvPath, "view,mode,threads,serial_ms,thread_ms,speedup", line);
    }
    if (!threadCsvPath.empty()) {
        for (int t = 0; t < numThreads; ++t) {
            snprintf(line, sizeof(line), "%d,%s,%d,%d,%.4f", viewIndex, modeName, numThreads, t,
                     bestThreadTimes[t] * 1000);
            appendLine(threadCsvPath, "view,mode,threads,thread,time_ms", line);
        }
    }

    delete[] output_serial;
    delete[] output_thread;

    return 0;
}
