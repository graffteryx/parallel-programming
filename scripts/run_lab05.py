#!/usr/bin/env python3
"""Серия экспериментов для ЛР5 (Stanford CS149, assignment 1, Program 1).

Для каждого вида (view 1 и 2), каждой схемы раздачи строк (block, interleaved) и каждого числа
потоков запускает build/bin/lab_05 и собирает результаты:

    results/lab_05/results.csv       ускорение относительно последовательной версии
    results/lab_05/thread_times.csv  время работы каждого потока (пункт 3 задания)
    results/lab_05/run.log           полный вывод программы
    results/lab_05/env.json          описание машины

    python scripts/run_lab05.py
    python scripts/run_lab05.py --threads 1 2 3 4 8 16

Изображения mandelbrot-*.ppm сохраняются в data/lab_05/view1 и view2 (в git не попадают).
Каждый запуск заново создаёт файлы результатов.
"""

import argparse
import subprocess
import sys

from common import RESULTS, find_executable, output_dir, short
from run import write_env

DEFAULT_THREADS = [1, 2, 3, 4, 5, 6, 7, 8, 12, 16, 24]


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--threads", type=int, nargs="+", default=DEFAULT_THREADS)
    p.add_argument("--views", type=int, nargs="+", default=[1, 2])
    p.add_argument("--modes", nargs="+", default=["block", "interleaved"])
    args = p.parse_args()

    binary = find_executable("lab_05")
    if binary is None:
        print("нет программы lab_05 — сначала соберите проект:\n"
              "  cmake -S . -B build && cmake --build build --config Release", file=sys.stderr)
        return 1

    results_dir = RESULTS / "lab_05"
    results_dir.mkdir(parents=True, exist_ok=True)
    csv_path = results_dir / "results.csv"
    thread_csv = results_dir / "thread_times.csv"
    for f in (csv_path, thread_csv):
        if f.exists():
            f.unlink()

    with (results_dir / "run.log").open("w", encoding="utf-8") as log:
        for view in args.views:
            work_dir = output_dir("lab_05") / f"view{view}"
            work_dir.mkdir(parents=True, exist_ok=True)
            for mode in args.modes:
                for t in args.threads:
                    cmd = [str(binary), "--threads", str(t), "--view", str(view), "--mode", mode,
                           "--csv", str(csv_path), "--thread-csv", str(thread_csv)]
                    res = subprocess.run(cmd, cwd=work_dir, capture_output=True, text=True,
                                         errors="replace")
                    log.write(f"$ lab_05 --threads {t} --view {view} --mode {mode}\n{res.stdout}\n")
                    speedup = [l.strip() for l in res.stdout.splitlines() if "speedup" in l]
                    print(f"view {view}, {mode:<11} p = {t:>2}: "
                          f"{speedup[0] if speedup else 'ОШИБКА'}", flush=True)
                    if res.returncode != 0:
                        print(res.stdout + res.stderr, file=sys.stderr)
                        return 1

    write_env(results_dir, binary)
    print(f"\nГотово: {short(csv_path)}, {short(thread_csv)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
