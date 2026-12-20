#!/bin/bash
#SBATCH --job-name=lab_03
#SBATCH --partition=batch
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=12
#SBATCH --time=00:30:00
#SBATCH --output=lab_03-%j.out

# Серия экспериментов ЛР3 на суперкомпьютере «Сергей Королёв».
# Ставится в очередь из корня проекта:   sbatch scripts/slurm/job.sh
#
# Для каждого числа процессов и каждого размера запускает build/lab_03 через mpirun,
# собирает замеры в results/lab_03/results.csv, проверяет, что результат при любом числе
# процессов совпадает с результатом на одном процессе, и упаковывает всё нужное
# в lab_03_results.tar.gz для скачивания.
set -u

SIZES="${SIZES:-200 400 800 1200 1600 2000}"
NPROCS="${NPROCS:-1 2 4 8 12}"
REPEAT="${REPEAT:-5}"

cd "${SLURM_SUBMIT_DIR:-.}"
MPI_MODULE="$(cat build/mpi_module.txt 2>/dev/null || echo intel/mpi5)"
type module >/dev/null 2>&1 || source /etc/profile.d/modules.sh 2>/dev/null || true
module load "$MPI_MODULE"

if [ ! -x build/lab_03 ]; then
    echo "Нет build/lab_03 — сначала: bash scripts/slurm/build.sh" >&2
    exit 1
fi

OUT=results/lab_03
mkdir -p "$OUT" data/lab_03
rm -f "$OUT/results.csv" data/lab_03/C_*.txt

echo "Узел: $(hostname), задача SLURM: ${SLURM_JOB_ID:-?}, модуль: $MPI_MODULE"
echo "Размеры: $SIZES; процессы: $NPROCS; повторов: $REPEAT"

# Описание среды для отчёта (тот же формат, что пишет scripts/run.py)
cat > "$OUT/env.json" <<EOF
{
  "date": "$(date +%Y-%m-%d)",
  "cpu": "$(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2 | sed 's/^ *//')",
  "logical_cpus": $(nproc --all),
  "memory": "$(awk '/MemTotal/ {printf "%.1f ГБ", $2 / 1024 / 1024}' /proc/meminfo)",
  "os": "$(cat /etc/redhat-release 2>/dev/null || uname -sr)",
  "compiler": "$(cat build/compiler.txt 2>/dev/null | sed 's/"/\\"/g')",
  "build_type": "Release",
  "flags": "-O3",
  "node": "$(hostname)",
  "mpi": "$MPI_MODULE ($(mpirun --version 2>&1 | head -n 1 | sed 's/"/\\"/g'))",
  "job_id": "${SLURM_JOB_ID:-?}"
}
EOF

for np in $NPROCS; do
    for n in $SIZES; do
        echo ">>> N = $n, процессов = $np"
        mpirun -r ssh -np "$np" ./build/lab_03 "data/A_$n.txt" "data/B_$n.txt" \
            "data/lab_03/C_${n}_p${np}.txt" --repeat "$REPEAT" --csv "$OUT/results.csv"
    done
done

# Проверка согласованности: при любом числе процессов результат должен быть тем же,
# что и на одном процессе (сравниваются числа, строки комментариев '#' пропускаются)
{
    echo "Сравнение с результатом на 1 процессе (на суперкомпьютере, команда cmp):"
    for n in $SIZES; do
        for np in $NPROCS; do
            [ "$np" = 1 ] && continue
            if cmp -s <(grep -v '^#' "data/lab_03/C_${n}_p1.txt") \
                      <(grep -v '^#' "data/lab_03/C_${n}_p${np}.txt"); then
                echo "N = $n, p = $np: совпадает"
            else
                echo "N = $n, p = $np: НЕ СОВПАДАЕТ"
            fi
        done
    done
} > "$OUT/consistency.txt"
cat "$OUT/consistency.txt"

# Для проверки через NumPy на своём компьютере скачиваем результаты одного (самого большого)
# числа процессов: остальные с ними совпадают по проверке выше
NP_MAX="$(echo $NPROCS | tr ' ' '\n' | tail -n 1)"
cp "lab_03-${SLURM_JOB_ID:-0}.out" "$OUT/slurm.log" 2>/dev/null || true
tar -czf lab_03_results.tar.gz "$OUT" data/lab_03/C_*_p"$NP_MAX".txt
echo "Готово. Скачайте lab_03_results.tar.gz"
