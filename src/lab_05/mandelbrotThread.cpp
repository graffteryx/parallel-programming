// Stanford CS149, assignment 1, Program 1: Parallel Fractal Generation Using Threads.
// Стартовый код: https://github.com/stanford-cs149/asst1/tree/master/prog1_mandelbrot_threads
//
// Реализован workerThreadStart() и две схемы раздачи строк изображения потокам:
//   MODE_BLOCK       — пункты 1–3 задания: каждый поток получает сплошную полосу строк
//                      (пространственная декомпозиция: при 2 потоках верхняя и нижняя половины);
//   MODE_INTERLEAVED — пункт 4: строки раздаются по кругу (строка j достаётся потоку
//                      j % numThreads), без какой-либо синхронизации между потоками.
// Каждый поток замеряет своё время работы (пункт 3).

#include <stdio.h>
#include <stdlib.h>
#include <thread>

#include "CycleTimer.h"

enum { MODE_BLOCK = 0, MODE_INTERLEAVED = 1 };

typedef struct {
    float x0, x1;
    float y0, y1;
    unsigned int width;
    unsigned int height;
    int maxIterations;
    int* output;
    int threadId;
    int numThreads;
    int mode;
    double elapsed;  // время работы этого потока, с (пункт 3)
} WorkerArgs;


extern void mandelbrotSerial(
    float x0, float y0, float x1, float y1,
    int width, int height,
    int startRow, int numRows,
    int maxIterations,
    int output[]);


//
// workerThreadStart --
//
// Thread entrypoint.
void workerThreadStart(WorkerArgs * const args) {

    const double startTime = CycleTimer::currentSeconds();

    const int height = static_cast<int>(args->height);
    const int width = static_cast<int>(args->width);

    if (args->mode == MODE_BLOCK) {
        // Сплошная полоса строк. Если высота не делится на число потоков нацело,
        // первые height % numThreads потоков получают по одной лишней строке.
        const int base = height / args->numThreads;
        const int extra = height % args->numThreads;
        const int id = args->threadId;
        const int startRow = id * base + (id < extra ? id : extra);
        const int numRows = base + (id < extra ? 1 : 0);
        mandelbrotSerial(args->x0, args->y0, args->x1, args->y1, width, height,
                         startRow, numRows, args->maxIterations, args->output);
    } else {
        // Чередование строк: поток берёт строки threadId, threadId + numThreads, ...
        // Тяжёлые и лёгкие участки изображения при этом достаются всем потокам поровну.
        for (int row = args->threadId; row < height; row += args->numThreads) {
            mandelbrotSerial(args->x0, args->y0, args->x1, args->y1, width, height,
                             row, 1, args->maxIterations, args->output);
        }
    }

    args->elapsed = CycleTimer::currentSeconds() - startTime;
}

//
// MandelbrotThread --
//
// Multi-threaded implementation of mandelbrot set image generation.
// Threads of execution are created by spawning std::threads.
//
// mode        — MODE_BLOCK или MODE_INTERLEAVED
// threadTimes — если не NULL, сюда записывается время работы каждого потока, с
void mandelbrotThread(
    int numThreads,
    float x0, float y0, float x1, float y1,
    int width, int height,
    int maxIterations, int output[],
    int mode, double* threadTimes)
{
    static constexpr int MAX_THREADS = 32;

    if (numThreads > MAX_THREADS)
    {
        fprintf(stderr, "Error: Max allowed threads is %d\n", MAX_THREADS);
        exit(1);
    }

    // Creates thread objects that do not yet represent a thread.
    std::thread workers[MAX_THREADS];
    WorkerArgs args[MAX_THREADS];

    for (int i=0; i<numThreads; i++) {
        args[i].x0 = x0;
        args[i].y0 = y0;
        args[i].x1 = x1;
        args[i].y1 = y1;
        args[i].width = width;
        args[i].height = height;
        args[i].maxIterations = maxIterations;
        args[i].numThreads = numThreads;
        args[i].output = output;
        args[i].mode = mode;
        args[i].elapsed = 0.0;

        args[i].threadId = i;
    }

    // Spawn the worker threads.  Note that only numThreads-1 std::threads
    // are created and the main application thread is used as a worker
    // as well.
    for (int i=1; i<numThreads; i++) {
        workers[i] = std::thread(workerThreadStart, &args[i]);
    }

    workerThreadStart(&args[0]);

    // join worker threads
    for (int i=1; i<numThreads; i++) {
        workers[i].join();
    }

    if (threadTimes) {
        for (int i=0; i<numThreads; i++) {
            threadTimes[i] = args[i].elapsed;
        }
    }
}
