#!/bin/bash
# Сборка ЛР3 на суперкомпьютере «Сергей Королёв».
# Запускать из корня проекта на login-узле:   bash scripts/slurm/build.sh
set -euo pipefail

MPI_MODULE="${MPI_MODULE:-intel/mpi5}"

# В неинтерактивном bash команды module может не быть — подключаем её
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh 2>/dev/null || true
module load "$MPI_MODULE" || {
    echo "Не удалось загрузить модуль $MPI_MODULE. Список доступных: module avail" >&2
    echo "Затем: MPI_MODULE=<имя> bash scripts/slurm/build.sh" >&2
    exit 1
}

# Компилятор-обёртка MPI: mpicxx (GCC) или mpiicpc (Intel)
MPICXX=""
for cxx in mpicxx mpiicpc; do
    if command -v "$cxx" >/dev/null 2>&1; then MPICXX="$cxx"; break; fi
done
if [ -z "$MPICXX" ]; then
    echo "Не найден mpicxx/mpiicpc после module load $MPI_MODULE" >&2
    exit 1
fi

mkdir -p build
echo "Компилятор: $MPICXX ($($MPICXX --version 2>&1 | head -n 1))"
"$MPICXX" -std=c++11 -O3 -I src src/lab_03/main.cpp -o build/lab_03

# Запоминаем компилятор для описания среды в отчёте
$MPICXX --version 2>&1 | head -n 1 > build/compiler.txt
echo "$MPI_MODULE" > build/mpi_module.txt
echo "Готово: build/lab_03"
