#!/usr/bin/env python3
"""Автоматическая проверка результатов умножения через NumPy.

Для каждого размера N загружает data/A_<N>.txt и data/B_<N>.txt, считает эталон A @ B
средствами NumPy и сравнивает с каждым результатом лабораторной data/<lab>/C_<N>*.txt.
Вывод дублируется в results/<lab>/verify.txt (он вставляется в отчёт).

    python3 scripts/verify.py lab_01
    python3 scripts/verify.py lab_01 --sizes 200 400

Код возврата 0 — все результаты совпали, 1 — есть ошибки или нечего проверять.
"""

import argparse
import re
import sys

import numpy as np

from common import RESULTS, load_matrix, matrix_path, output_dir


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("lab", help="имя лабораторной, например lab_01")
    p.add_argument("--sizes", type=int, nargs="+", help="какие размеры проверять (по умолчанию все)")
    args = p.parse_args()

    # Все результаты лабораторной, сгруппированные по размеру N
    by_size = {}
    for path in sorted(output_dir(args.lab).glob("C_*.txt")):
        m = re.match(r"C_(\d+)", path.name)
        if m:
            by_size.setdefault(int(m.group(1)), []).append(path)
    sizes = sorted(set(args.sizes) & set(by_size) if args.sizes else by_size)

    lines = [f"NumPy {np.__version__}: эталон считается как A @ B"]
    checked = failed = 0
    for n in sizes:
        expected = load_matrix(matrix_path("A", n)) @ load_matrix(matrix_path("B", n))
        for path in by_size[n]:
            c = load_matrix(path)
            if c.shape != expected.shape:
                status, info = "FAIL", f"размер {c.shape}, ожидался {expected.shape}"
            else:
                ok = np.allclose(c, expected, rtol=1e-12, atol=1e-9)
                status = "OK" if ok else "FAIL"
                info = f"max|C - A@B| = {float(np.max(np.abs(c - expected))):.3g}"
            checked += 1
            failed += status != "OK"
            lines.append(f"[{n:>5}x{n:<5}] {path.name:<24} {status:<4}  {info}")

    if checked:
        lines.append(f"Итого: проверено {checked}, ошибок {failed}")
    else:
        lines.append(f"Нечего проверять: нет результатов в {output_dir(args.lab)}")

    report = "\n".join(lines)
    print(report)
    if checked:
        out = RESULTS / args.lab / "verify.txt"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(report + "\n", encoding="utf-8")
    return 0 if checked and not failed else 1


if __name__ == "__main__":
    sys.exit(main())
