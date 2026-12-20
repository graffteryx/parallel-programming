"""Общие пути и функции для скриптов всех лабораторных."""

import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"          # матрицы (в .gitignore)
RESULTS = ROOT / "results"    # замеры: results/<lab>/
REPORTS = ROOT / "reports"    # отчёты: reports/<lab>/README.md и figures/
BUILD = ROOT / "build"


def matrix_path(name, n):
    """Исходная матрица: data/A_200.txt, data/B_200.txt."""
    return DATA / f"{name}_{n}.txt"


def output_dir(lab):
    """Куда программы лабораторной пишут результат умножения: data/<lab>/."""
    return DATA / lab


def load_matrix(path):
    """Читает матрицу: строки '#' — комментарии, дальше N строк по N чисел."""
    rows = [line for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")]
    values = np.array(" ".join(rows).split(), dtype=np.float64)
    n = len(rows)
    if values.size != n * n:
        raise ValueError(f"{path}: {n} строк и {values.size} чисел — матрица не квадратная")
    return values.reshape(n, n)


def find_executable(name):
    """build/bin/<name>, а при сборке в Visual Studio — build/bin/Release/<name>.exe."""
    suffix = ".exe" if sys.platform == "win32" else ""
    for sub in ("", "Release", "RelWithDebInfo", "Debug"):
        path = BUILD / "bin" / sub / (name + suffix)
        if path.exists():
            return path
    return None


def short(path):
    """Путь относительно корня репозитория — для красивого вывода."""
    try:
        return os.path.relpath(str(path), str(ROOT))
    except ValueError:  # Windows: другой диск
        return str(path)
