#!/usr/bin/env python3
"""Серия экспериментов для лабораторной работы.

Для каждого размера N:
  1. если нет data/A_<N>.txt и data/B_<N>.txt — генерирует их (scripts/generate.py);
  2. запускает программу лабораторной с нужным числом повторов;
  3. собирает замеры в results/<lab>/results.csv.

Всё, что указано после '--', передаётся программе лабораторной как есть:

    python3 scripts/run.py lab_01 --repeat 5 -- --order ikj
    python3 scripts/run.py lab_01 --repeat 5 -- --order ijk
    python3 scripts/run.py lab_02 --threads 1 2 4 8 --repeat 5
    python3 scripts/run.py lab_04 --configs naive:16x16 tiled:16x16 --repeat 5

С ключом --threads серия повторяется для каждого числа потоков
(программе передаётся --threads T), с ключом --configs — для каждой конфигурации
ядра CUDA (программе передаётся --config C).

Повторный запуск с теми же параметрами заменяет старые замеры, а не дублирует их.
Заодно в results/<lab>/env.json сохраняется описание машины и компилятора.
"""

import argparse
import csv
import datetime
import json
import os
import platform
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from common import BUILD, RESULTS, find_executable, matrix_path, output_dir, short
from generate import DEFAULT_SIZES, generate


def cpu_model() -> str:
    if sys.platform == "win32":
        try:
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,
                                 r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
        except OSError:
            return platform.processor() or platform.machine()
    try:
        for line in Path("/proc/cpuinfo").read_text(encoding="utf-8").splitlines():
            if line.lower().startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    try:
        out = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
        m = re.search(r"^Model name:\s*(.+)$", out, re.M)
        if m and m.group(1).strip() not in ("", "-"):
            return m.group(1).strip()
        # на ARM (например, Ubuntu в Parallels на Mac) модели может не быть — берём производителя
        v = re.search(r"^Vendor ID:\s*(.+)$", out, re.M)
        if v:
            return f"{v.group(1).strip()} {platform.machine()}"
    except OSError:
        pass
    return platform.processor() or platform.machine()


def memory_gb() -> str:
    if sys.platform == "win32":
        import ctypes

        class MemoryStatus(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        status = MemoryStatus()
        status.dwLength = ctypes.sizeof(MemoryStatus)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
            return f"{status.ullTotalPhys / 1024 ** 3:.1f} ГБ"
        return "?"
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal"):
                return f"{int(line.split()[1]) / 1024 / 1024:.1f} ГБ"
    except OSError:
        pass
    return "?"


def compiler_info(binary: Path) -> dict:
    # Сборка без CMake (Google Colab, суперкомпьютер): скрипт сборки сам записывает компилятор и флаги
    if (BUILD / "compiler.txt").exists():
        flags = BUILD / "flags.txt"
        return {"compiler": (BUILD / "compiler.txt").read_text(encoding="utf-8").strip(),
                "build_type": "Release",
                "flags": flags.read_text(encoding="utf-8").strip() if flags.exists() else "?"}
    cache = BUILD / "CMakeCache.txt"
    info = {"compiler": "?", "build_type": "?", "flags": "?"}
    if not cache.exists():
        return info
    values = {}
    for line in cache.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"^([A-Z_]+):\w+=(.*)$", line)
        if m:
            values[m.group(1)] = m.group(2)
    # Название и версию компилятора CMake записывает в build/CMakeFiles/<версия>/CMakeCXXCompiler.cmake
    # (при сборке через Visual Studio путь к компилятору в CMakeCache.txt не попадает)
    for f in sorted(BUILD.glob("CMakeFiles/*/CMakeCXXCompiler.cmake")):
        text = f.read_text(encoding="utf-8", errors="replace")
        cid = re.search(r'set\(CMAKE_CXX_COMPILER_ID "([^"]*)"\)', text)
        ver = re.search(r'set\(CMAKE_CXX_COMPILER_VERSION "([^"]*)"\)', text)
        if cid and cid.group(1):
            names = {"GNU": "GCC", "MSVC": "MSVC (Visual Studio)", "Clang": "Clang",
                     "AppleClang": "Apple Clang", "Intel": "Intel C++"}
            info["compiler"] = f"{names.get(cid.group(1), cid.group(1))} {ver.group(1) if ver else ''}".strip()
    cxx = values.get("CMAKE_CXX_COMPILER", "")
    if info["compiler"] == "?" and cxx:
        try:
            res = subprocess.run([cxx, "--version"], capture_output=True, text=True,
                                 errors="replace")
            info["compiler"] = (res.stdout or res.stderr).splitlines()[0].strip()
        except (OSError, IndexError):
            info["compiler"] = cxx
    build_type = values.get("CMAKE_BUILD_TYPE", "")
    if not build_type and binary.parent.name in ("Release", "Debug", "RelWithDebInfo"):
        build_type = binary.parent.name  # Visual Studio: конфигурация выбирается при сборке
    info["build_type"] = build_type or "?"
    flags = values.get(f"CMAKE_CXX_FLAGS_{build_type.upper()}", "") if build_type else ""
    info["flags"] = " ".join(filter(None, [values.get("CMAKE_CXX_FLAGS", ""), flags])) or "?"
    return info



def merge_csv(main_csv: Path, new_csv: Path) -> int:
    """Убирает из main_csv старые строки для тех же (lab, variant, n, workers) и добавляет новые."""
    with new_csv.open(newline="") as f:
        new_rows = list(csv.DictReader(f))
    if not new_rows:
        return 0
    fields = list(new_rows[0].keys())
    key = lambda r: (r["lab"], r["variant"], r["n"], r["workers"])
    replaced = {key(r) for r in new_rows}

    old_rows = []
    if main_csv.exists():
        with main_csv.open(newline="") as f:
            old_rows = [r for r in csv.DictReader(f) if key(r) not in replaced]

    rows = old_rows + new_rows
    rows.sort(key=lambda r: (r["variant"], int(r["workers"]), int(r["n"]), int(r["run"])))
    main_csv.parent.mkdir(parents=True, exist_ok=True)
    with main_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return len(new_rows)


def gpu_info() -> dict:
    """Видеокарта NVIDIA и версия CUDA, если они есть (ЛР4)."""
    info = {}
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version",
                              "--format=csv,noheader"], capture_output=True, text=True).stdout
        if out.strip():
            name, memory, driver = [x.strip() for x in out.splitlines()[0].split(",")]
            info["gpu"] = f"{name}, {memory}, драйвер {driver}"
    except (OSError, ValueError):
        pass
    try:
        out = subprocess.run(["nvcc", "--version"], capture_output=True, text=True).stdout
        m = re.search(r"release ([\d.]+)", out)
        if m:
            info["cuda"] = m.group(1)
    except OSError:
        pass
    return info


def write_env(results_dir: Path, binary: Path) -> None:
    env = {
        "date": datetime.date.today().isoformat(),
        "cpu": cpu_model(),
        "logical_cpus": os.cpu_count(),
        "memory": memory_gb(),
        "os": platform.platform(),
        **compiler_info(binary),
        **gpu_info(),
    }
    (results_dir / "env.json").write_text(json.dumps(env, ensure_ascii=False, indent=2) + "\n",
                                          encoding="utf-8")



def main() -> int:
    argv = sys.argv[1:]
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("lab", help="имя лабораторной, например lab_01")
    parser.add_argument("--sizes", type=int, nargs="+", default=DEFAULT_SIZES,
                        help="размеры матриц (по умолчанию 200 400 800 1200 1600 2000)")
    parser.add_argument("--repeat", type=int, default=5, help="повторов на каждый размер")
    parser.add_argument("--threads", type=int, nargs="+",
                        help="числа потоков: серия прогоняется для каждого (ЛР2)")
    parser.add_argument("--configs", nargs="+",
                        help="конфигурации ядра CUDA, например naive:16x16 tiled:32x32 (ЛР4)")
    parser.add_argument("--env-only", action="store_true",
                        help="только обновить results/<lab>/env.json, без замеров")
    args = parser.parse_args(argv)

    binary = find_executable(args.lab)
    if binary is None:
        print(f"нет программы {args.lab} — сначала соберите проект:\n"
              f"  cmake -S . -B build && cmake --build build --config Release", file=sys.stderr)
        return 1

    results_dir = RESULTS / args.lab
    results_dir.mkdir(parents=True, exist_ok=True)
    if args.env_only:
        write_env(results_dir, binary)
        print(f"обновлён {short(results_dir / 'env.json')}")
        return 0
    out_dir = output_dir(args.lab)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Суффикс файла результата: C_200.txt или, например, C_200_order_ijk.txt
    tag = "".join("_" + a.lstrip("-") for a in extra)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_csv = Path(tmp) / "run.csv"
        # Варианты серии: числа потоков (ЛР2), конфигурации ядра (ЛР4) или один запуск
        if args.threads:
            variants = [(["--threads", str(t)], f"_t{t}") for t in args.threads]
        elif args.configs:
            variants = [(["--config", c], "_" + c.replace(":", "_")) for c in args.configs]
        else:
            variants = [([], "")]
        for variant_args, variant_suffix in variants:
            run_args = extra + variant_args
            suffix = tag + variant_suffix
            for n in args.sizes:
                generate(n)
                cmd = [str(binary), str(matrix_path("A", n)), str(matrix_path("B", n)),
                       str(out_dir / f"C_{n}{suffix}.txt"), "--repeat", str(args.repeat),
                       "--csv", str(tmp_csv)] + run_args
                print("$", " ".join(short(c) if os.path.isabs(c) else c for c in cmd),
                      flush=True)
                subprocess.run(cmd, check=True)
        added = merge_csv(results_dir / "results.csv", tmp_csv)

    write_env(results_dir, binary)
    print(f"\nЗаписано замеров: {added} -> {short(results_dir / 'results.csv')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
