#!/usr/bin/env python3
"""Собирает архив для Google Colab: lab_04_colab.zip.

    python scripts/pack_colab.py

В архив попадают исходники ЛР4 и скрипты запуска и проверки. Матрицы не нужны:
в Colab их сгенерирует scripts/run.py (тем же генератором с тем же seed).
Архив загружается в ноутбук scripts/colab/lab_04.ipynb, тот распаковывает его в
/content/parallel-programming.
"""

import zipfile

from common import ROOT, short

ARCHIVE = ROOT / "lab_04_colab.zip"
TOP = "parallel-programming"
FILES = ["src/matrix.hpp", "src/lab_04/main.cu",
         "scripts/common.py", "scripts/generate.py", "scripts/run.py", "scripts/verify.py"]


def main():
    with zipfile.ZipFile(ARCHIVE, "w", zipfile.ZIP_DEFLATED) as z:
        for name in FILES:
            z.write(ROOT / name, f"{TOP}/{name}")
    print(f"Готово: {short(ARCHIVE)}")


if __name__ == "__main__":
    main()
