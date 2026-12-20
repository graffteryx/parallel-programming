#!/usr/bin/env python3
"""Собирает архив для суперкомпьютера: lab_03_cluster.tar.gz.

    python scripts/pack_cluster.py

В архив попадают исходники ЛР3, скрипты для SLURM и исходные матрицы data/A_<N>.txt,
data/B_<N>.txt (недостающие генерируются). На кластере архив распаковывается в папку
parallel-programming/. Переводы строк принудительно делаются Linux-овскими (LF):
на Windows git может хранить файлы с CRLF, а bash на кластере такие скрипты не запустит.
"""

import io
import tarfile

from common import ROOT, matrix_path, short
from generate import DEFAULT_SIZES, generate

ARCHIVE = ROOT / "lab_03_cluster.tar.gz"
TOP = "parallel-programming"
TEXT_FILES = ["src/matrix.hpp", "src/lab_03/main.cpp",
              "scripts/slurm/build.sh", "scripts/slurm/job.sh"]


def add_bytes(tar, name, data, mode=0o644):
    info = tarfile.TarInfo(f"{TOP}/{name}")
    info.size = len(data)
    info.mode = mode
    tar.addfile(info, io.BytesIO(data))


def main():
    with tarfile.open(ARCHIVE, "w:gz") as tar:
        for name in TEXT_FILES:
            data = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
            add_bytes(tar, name, data, 0o755 if name.endswith(".sh") else 0o644)
        for n in DEFAULT_SIZES:
            generate(n)
            for m in ("A", "B"):
                path = matrix_path(m, n)
                add_bytes(tar, f"data/{path.name}", path.read_bytes().replace(b"\r\n", b"\n"))
    size_mb = ARCHIVE.stat().st_size / 1024 / 1024
    print(f"Готово: {short(ARCHIVE)} ({size_mb:.1f} МБ)")


if __name__ == "__main__":
    main()
