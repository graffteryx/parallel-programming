#!/usr/bin/env python3
"""Генерирует исходные матрицы data/A_<N>.txt и data/B_<N>.txt.

    python3 scripts/generate.py --sizes 200 400 800 1200 1600 2000

Элементы — случайные целые от -10 до 10 (фиксированный seed, данные воспроизводимы).
Почему целые: все суммы произведений тогда представимы в double точно, результат
не зависит от порядка сложения, и проверку можно делать на точное совпадение —
это важно для параллельных версий, которые складывают в другом порядке.
Уже существующие файлы не перезаписываются (если не указан --force).
"""

import argparse

import numpy as np

from common import DATA, matrix_path, short

DEFAULT_SIZES = [200, 400, 800, 1200, 1600, 2000]
LOW, HIGH = -10, 10


def generate(n, seed=1, force=False):
    a_path, b_path = matrix_path("A", n), matrix_path("B", n)
    if not force and a_path.exists() and b_path.exists():
        return False
    DATA.mkdir(exist_ok=True)
    rng = np.random.default_rng([seed, n])
    for name, path in (("A", a_path), ("B", b_path)):
        m = rng.integers(LOW, HIGH + 1, size=(n, n))
        header = f"matrix {name}, N = {n}, seed = {seed}, range = [{LOW}, {HIGH}]"
        np.savetxt(path, m, fmt="%d", header=header, comments="# ")
    print(f"сгенерированы {short(a_path)}, {short(b_path)}")
    return True


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sizes", type=int, nargs="+", default=DEFAULT_SIZES)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--force", action="store_true", help="перезаписать существующие файлы")
    args = p.parse_args()
    for n in args.sizes:
        if not generate(n, args.seed, args.force):
            print(f"n={n}: уже есть, пропускаю")


if __name__ == "__main__":
    main()
