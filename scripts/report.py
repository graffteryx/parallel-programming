#!/usr/bin/env python3
"""Сводит замеры лабораторной в таблицы и графики и вставляет их в отчёт.

    python3 scripts/report.py lab_01

Читает:   results/<lab>/results.csv  (замеры от run.py)
          results/<lab>/env.json     (описание машины от run.py)
          results/<lab>/verify.txt   (вывод verify.py)
Пишет:    results/<lab>/summary.csv  (среднее/минимум/отклонение по каждому размеру)
          reports/<lab>/figures/*.png
          и обновляет в reports/<lab>/README.md блоки между метками
          <!-- results:begin --> ... <!-- results:end -->  (таблицы и графики),
          <!-- verify:begin --> ... <!-- verify:end -->    (вывод проверки),
          <!-- summary:begin --> ... <!-- summary:end -->  (ключевые числа для выводов).
"""

import argparse
import csv
import json
import math
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from common import REPORTS, RESULTS, short  # noqa: E402

# Палитра: фиксированный порядок цветов для вариантов, нейтральные цвета для текста и сетки
SERIES_COLORS = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
TEXT = "#191919"
TEXT_MUTED = "#666666"
GRID = "#e6e6e6"
REFERENCE = "#9c9c9c"

VARIANT_TITLES = {"ikj": "порядок i-k-j", "ijk": "порядок i-j-k"}
VARIANT_GENITIVE = {"ikj": "порядка i-k-j", "ijk": "порядка i-j-k"}


def load_rows(path: Path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def summarize(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[(r["variant"], int(r["workers"]), int(r["n"]))].append(float(r["time_s"]))
    summary = []
    for (variant, workers, n), times in sorted(groups.items()):
        mean = statistics.fmean(times)
        summary.append({
            "variant": variant,
            "workers": workers,
            "n": n,
            "runs": len(times),
            "mean_s": mean,
            "min_s": min(times),
            "max_s": max(times),
            "std_s": statistics.stdev(times) if len(times) > 1 else 0.0,
            "gflops": 2.0 * n ** 3 / mean / 1e9,
        })
    return summary


def fit_exponent(points):
    """МНК по log T = p * log N + c, возвращает p."""
    xs = [math.log(n) for n, _ in points]
    ys = [math.log(t) for _, t in points]
    mx, my = statistics.fmean(xs), statistics.fmean(ys)
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)


def style_axes(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel, color=TEXT_MUTED)
    ax.set_ylabel(ylabel, color=TEXT_MUTED)
    ax.tick_params(colors=TEXT_MUTED, length=0)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)


def plot_lines(series, path, title, ylabel, log=False, reference=None,
               xlabel="Размер матрицы N", labels=None, colors=None, logy=False, ylim0=True,
               end_labels=True):
    """series: {ключ: [(x, y), ...]}; labels — подписи ключей, colors — цвета по порядку."""
    labels = labels or {}
    colors = colors or SERIES_COLORS
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=150)
    for i, (key, pts) in enumerate(series.items()):
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        color = colors[i % len(colors)]
        label = labels.get(key, VARIANT_TITLES.get(key, str(key)))
        ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=6,
                markeredgecolor="white", markeredgewidth=1.5, label=label)
        # подпись в конце линии, чтобы не искать цвет в легенде
        # (при большом числе линий подписи наезжают друг на друга, тогда хватает легенды)
        if end_labels and len(series) <= 4:
            ax.annotate(label, (xs[-1], ys[-1]), xytext=(8, 0), textcoords="offset points",
                        va="center", fontsize=9, color=TEXT)
    if reference:
        xs, ys, label = reference
        ax.plot(xs, ys, color=REFERENCE, linewidth=1.5, linestyle="--", label=label)
    ticks = sorted({p[0] for pts in series.values() for p in pts})
    if log:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks])
        ax.minorticks_off()
    else:
        ax.set_xticks(ticks)
        if logy:
            ax.set_yscale("log")
        elif ylim0:
            ax.set_ylim(bottom=0)
    style_axes(ax, xlabel, ylabel)
    ax.set_title(title, color=TEXT, fontsize=12, loc="left")
    if len(series) <= 4:
        ax.legend(frameon=False, labelcolor=TEXT)
    else:  # много линий: легенду справа от графика, чтобы она их не закрывала
        ax.legend(frameon=False, labelcolor=TEXT, loc="center left", bbox_to_anchor=(1.01, 0.5))
    ax.margins(x=0.12 if len(series) <= 4 else 0.05)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def env_caption(env):
    script = "`scripts/slurm/job.sh` на суперкомпьютере" if "node" in env else "`scripts/run.py`"
    return f"**Среда выполнения** (заполняется автоматически скриптом {script}):"


def env_table(env):
    rows = [
        ("Процессор", env.get("cpu", "?")),
        ("Логических ядер", env.get("logical_cpus", "?")),
        ("Оперативная память", env.get("memory", "?")),
        ("ОС", env.get("os", "?")),
        ("Компилятор", env.get("compiler", "?")),
        ("Сборка", f"{env.get('build_type', '?')}, флаги `{env.get('flags', '?')}`"),
        ("Дата замеров", env.get("date", "?")),
    ]
    # Есть только у ЛР3 (заполняет scripts/slurm/job.sh на суперкомпьютере)
    for key, title in (("node", "Вычислительный узел"), ("mpi", "MPI"), ("job_id", "Задача SLURM"),
                       ("gpu", "Видеокарта"), ("cuda", "CUDA")):
        if key in env:
            rows.append((title, env[key]))
    lines = ["| Параметр | Значение |", "| --- | --- |"]
    lines += [f"| {k} | {v} |" for k, v in rows]
    return lines


def variant_table(items):
    lines = [
        "| N | Элементов в матрице | Операций 2·N³ | Повторов | Среднее, с | Минимум, с "
        "| Ст. откл., с | GFLOPS |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s in items:
        n = s["n"]
        lines.append(
            f"| {n} | {n * n:,} | {2 * n ** 3:.2e} | {s['runs']} | **{s['mean_s']:.4f}** "
            f"| {s['min_s']:.4f} | {s['std_s']:.4f} | {s['gflops']:.2f} |".replace(",", " ")
        )
    return lines


def build_results_block(lab, summary, env):
    by_variant = defaultdict(list)
    for s in summary:
        by_variant[s["variant"]].append(s)
    order = [v for v in VARIANT_TITLES if v in by_variant] + \
            [v for v in by_variant if v not in VARIANT_TITLES]

    out = [env_caption(env), ""]
    out += env_table(env)

    table_no = 1
    for v in order:
        out += ["", f"**Таблица {table_no}. Время умножения, {VARIANT_TITLES.get(v, v)}**", ""]
        out += variant_table(by_variant[v])
        table_no += 1

    # Сравнение порядков циклов
    if "ikj" in by_variant and "ijk" in by_variant:
        ikj = {s["n"]: s for s in by_variant["ikj"]}
        ijk = {s["n"]: s for s in by_variant["ijk"]}
        common = sorted(set(ikj) & set(ijk))
        out += ["", f"**Таблица {table_no}. Сравнение порядков циклов (среднее время)**", "",
                "| N | i-j-k, с | i-k-j, с | Во сколько раз i-k-j быстрее |",
                "| ---: | ---: | ---: | ---: |"]
        for n in common:
            out.append(f"| {n} | {ijk[n]['mean_s']:.4f} | {ikj[n]['mean_s']:.4f} "
                       f"| {ijk[n]['mean_s'] / ikj[n]['mean_s']:.1f}× |")
        table_no += 1

    # Рост времени при увеличении N
    out += ["", f"**Таблица {table_no}. Рост времени при увеличении N**", ""]
    header = "| Переход | N₂/N₁ | (N₂/N₁)³ — теория |"
    sep = "| :---: | ---: | ---: |"
    for v in order:
        header += f" T₂/T₁, {VARIANT_TITLES.get(v, v)} |"
        sep += " ---: |"
    out += [header, sep]
    sizes = sorted({s["n"] for s in summary})
    means = {(s["variant"], s["n"]): s["mean_s"] for s in summary}
    for n1, n2 in zip(sizes, sizes[1:]):
        row = f"| {n1} → {n2} | {n2 / n1:.2f} | {(n2 / n1) ** 3:.2f} |"
        for v in order:
            if (v, n1) in means and (v, n2) in means:
                row += f" {means[(v, n2)] / means[(v, n1)]:.2f} |"
            else:
                row += " — |"
        out.append(row)

    out += ["", "Показатель степени p в зависимости T ≈ c·N^p, оценённый методом наименьших "
                "квадратов по точкам в логарифмическом масштабе:", ""]
    for v in order:
        pts = [(s["n"], s["mean_s"]) for s in by_variant[v]]
        if len(pts) >= 2:
            out.append(f"- {VARIANT_TITLES.get(v, v)}: **p = {fit_exponent(pts):.2f}**")

    out += [
        "",
        "![Время от размера](figures/time.png)",
        "",
        "Рис. 1. Зависимость времени умножения от размера матрицы",
        "",
        "![Время в логарифмическом масштабе](figures/time_loglog.png)",
        "",
        "Рис. 2. То же в логарифмическом масштабе по обеим осям; пунктир — кривая c·N³, "
        "проведённая через первую точку варианта i-k-j",
        "",
        "![Производительность](figures/gflops.png)",
        "",
        "Рис. 3. Производительность в GFLOPS (миллиардах операций с плавающей точкой в секунду)",
    ]
    return out


def build_summary_block(summary):
    """Ключевые числа для раздела «Выводы»."""
    by_variant = defaultdict(dict)
    for s in summary:
        by_variant[s["variant"]][s["n"]] = s
    out = []
    if "ikj" in by_variant:
        ikj = by_variant["ikj"]
        n_max = max(ikj)
        out.append(f"- Базовое время последовательной версии (i-k-j) для N = {n_max}: "
                   f"**{ikj[n_max]['mean_s']:.3f} с** ({ikj[n_max]['gflops']:.2f} GFLOPS). "
                   f"Это точка отсчёта для ускорения в ЛР2–ЛР4.")
    for v in ("ikj", "ijk"):
        if v in by_variant and len(by_variant[v]) >= 2:
            pts = sorted((n, s["mean_s"]) for n, s in by_variant[v].items())
            out.append(f"- Показатель степени для {VARIANT_GENITIVE[v]}: p = {fit_exponent(pts):.2f} "
                       f"(теория для классического алгоритма — 3).")
    if "ikj" in by_variant and "ijk" in by_variant:
        common = sorted(set(by_variant["ikj"]) & set(by_variant["ijk"]))
        ratios = [by_variant["ijk"][n]["mean_s"] / by_variant["ikj"][n]["mean_s"] for n in common]
        if ratios:
            out.append(f"- Порядок i-k-j быстрее i-j-k в {min(ratios):.1f}–{max(ratios):.1f} раза "
                       f"при тех же {len(common)} размерах и том же числе операций.")
    if "ikj" in by_variant:
        ikj = by_variant["ikj"]
        n_min, n_max = min(ikj), max(ikj)
        out.append(f"- Производительность i-k-j: {ikj[n_min]['gflops']:.2f} GFLOPS при N = {n_min} "
                   f"и {ikj[n_max]['gflops']:.2f} GFLOPS при N = {n_max}.")
    return out


# ---------- отчёт для параллельных версий (несколько значений workers) ----------

# Последовательная шкала одного оттенка: чем больше N, тем темнее линия
SIZE_RAMP = ["#84b9f3", "#519ced", "#257de0", "#2370cd", "#1757ac", "#0e3d7e"]


def parallel_tables(summary):
    """Словари {(n, p): среднее время}, списки размеров и чисел потоков."""
    times = {(s["n"], s["workers"]): s["mean_s"] for s in summary}
    sizes = sorted({s["n"] for s in summary})
    workers = sorted({s["workers"] for s in summary})
    return times, sizes, workers


def load_sequential_baseline():
    """Средние времена ЛР1 (i-k-j) из results/lab_01/summary.csv, если они есть."""
    path = RESULTS / "lab_01" / "summary.csv"
    if not path.exists():
        return {}
    with path.open(newline="") as f:
        return {int(r["n"]): float(r["mean_s"]) for r in csv.DictReader(f) if r["variant"] == "ikj"}


def matrix_table(title, sizes, workers, cell):
    lines = [title, "", "| N | " + " | ".join(f"p = {p}" for p in workers) + " |",
             "| ---: |" + " ---: |" * len(workers)]
    for n in sizes:
        lines.append(f"| {n} | " + " | ".join(cell(n, p) for p in workers) + " |")
    return lines


def build_parallel_results_block(summary, env, unit_name, with_baseline=True):
    times, sizes, workers = parallel_tables(summary)
    p1 = workers[0]
    out = [env_caption(env), ""]
    out += env_table(env)
    out += [""] + matrix_table("**Таблица 1. Среднее время умножения, с**", sizes, workers,
                               lambda n, p: f"{times[(n, p)]:.4f}" if (n, p) in times else "-")
    out += [""] + matrix_table(f"**Таблица 2. Ускорение S = T₁ / Tₚ** (p это число {unit_name})",
                               sizes, workers,
                               lambda n, p: f"{times[(n, p1)] / times[(n, p)]:.2f}"
                               if (n, p) in times and (n, p1) in times else "-")
    out += [""] + matrix_table("**Таблица 3. Эффективность E = S / p**", sizes, workers,
                               lambda n, p: f"{times[(n, p1)] / times[(n, p)] / p:.0%}"
                               if (n, p) in times and (n, p1) in times else "-")

    seq = load_sequential_baseline() if with_baseline else {}
    pmax = workers[-1]
    if seq:
        out += ["", "**Таблица 4. Сравнение с последовательной версией из ЛР1 (i-k-j)**", "",
                f"| N | ЛР1, с | p = {p1}, с | p = {pmax}, с | Ускорение относительно ЛР1 |",
                "| ---: | ---: | ---: | ---: | ---: |"]
        for n in sizes:
            if n in seq and (n, p1) in times and (n, pmax) in times:
                out.append(f"| {n} | {seq[n]:.4f} | {times[(n, p1)]:.4f} | {times[(n, pmax)]:.4f} "
                           f"| {seq[n] / times[(n, pmax)]:.2f}× |")

    out += [
        "",
        "![Время от числа потоков](figures/time.png)",
        "",
        f"Рис. 1. Время умножения в зависимости от числа {unit_name} (логарифмическая шкала по оси Y)",
        "",
        "![Ускорение](figures/speedup.png)",
        "",
        "Рис. 2. Ускорение, пунктиром показано идеальное линейное ускорение S = p",
        "",
        "![Эффективность](figures/efficiency.png)",
        "",
        "Рис. 3. Эффективность: какая доля идеального ускорения получена",
    ]
    return out


def build_parallel_summary_block(summary, unit_name, with_baseline=True):
    times, sizes, workers = parallel_tables(summary)
    p1, pmax, nmax, nmin = workers[0], workers[-1], sizes[-1], sizes[0]
    out = []
    best = max(((times[(n, p1)] / times[(n, p)], n, p) for n in sizes for p in workers
                if (n, p) in times and (n, p1) in times), default=None)
    if best:
        out.append(f"- Наибольшее ускорение: **{best[0]:.2f}** при N = {best[1]} и p = {best[2]}.")
    if (nmax, pmax) in times and (nmax, p1) in times:
        sp = times[(nmax, p1)] / times[(nmax, pmax)]
        out.append(f"- Для N = {nmax}: {times[(nmax, p1)]:.3f} с при p = {p1} и "
                   f"{times[(nmax, pmax)]:.3f} с при p = {pmax} (ускорение {sp:.2f}, "
                   f"эффективность {sp / pmax:.0%}).")
    if all(k in times for k in ((nmin, pmax), (nmin, p1), (nmax, pmax), (nmax, p1))):
        sp_small = times[(nmin, p1)] / times[(nmin, pmax)]
        sp_big = times[(nmax, p1)] / times[(nmax, pmax)]
        if sp_small < sp_big:
            out.append(f"- Для N = {nmin} ускорение при p = {pmax} только {sp_small:.2f}: "
                       f"задача маленькая, и накладные расходы на запуск потоков заметны.")
        else:
            out.append(f"- Для N = {nmin} ускорение при p = {pmax}: {sp_small:.2f}.")
    seq = load_sequential_baseline() if with_baseline else {}
    if nmax in seq and (nmax, pmax) in times:
        out.append(f"- Относительно последовательной программы из ЛР1 (N = {nmax}): "
                   f"ускорение {seq[nmax] / times[(nmax, pmax)]:.2f}.")
    return out


def parallel_figures(summary, figures, unit_name, unit_axis):
    times, sizes, workers = parallel_tables(summary)
    p1 = workers[0]
    colors = SIZE_RAMP[-len(sizes):] if len(sizes) <= len(SIZE_RAMP) else SIZE_RAMP
    labels = {n: f"N = {n}" for n in sizes}
    t = {n: [(p, times[(n, p)]) for p in workers if (n, p) in times] for n in sizes}
    plot_lines(t, figures / "time.png", "Время умножения", "Время, с", xlabel=unit_axis,
               labels=labels, colors=colors, logy=True)
    sp = {n: [(p, times[(n, p1)] / times[(n, p)]) for p in workers if (n, p) in times]
          for n in sizes}
    plot_lines(sp, figures / "speedup.png", "Ускорение S = T₁ / Tₚ", "Ускорение",
               xlabel=unit_axis, labels=labels, colors=colors,
               reference=(workers, [p / p1 for p in workers], "идеальное S = p"))
    ef = {n: [(p, times[(n, p1)] / times[(n, p)] / p * 100) for p in workers if (n, p) in times]
          for n in sizes}
    plot_lines(ef, figures / "efficiency.png", "Эффективность E = S / p", "Эффективность, %",
               xlabel=unit_axis, labels=labels, colors=colors,
               reference=(workers, [100] * len(workers), "идеальная 100%"))


# ---------- отчёт для CUDA (ЛР4): конфигурации ядра вместо чисел потоков ----------

KERNEL_COLORS = {"naive": "#257de0", "tiled": "#f47230", "fp64": "#9c9c9c"}


def times(x):
    """Во сколько раз: 3.4 или 27 (без лишних знаков у больших чисел)."""
    return f"{x:.1f}" if x < 10 else f"{x:.0f}"


def times_word(x):
    """'в 3.4 раза', 'в 22 раза', 'в 27 раз'."""
    text = times(x)
    if "." in text:
        return f"в {text} раза"
    n = int(text)
    return f"в {text} раза" if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14) else f"в {text} раз"


def num(x):
    """Число без лишних знаков: 1234, 56.7, 0.12."""
    return f"{x:.0f}" if x >= 100 else f"{x:.1f}" if x >= 1 else f"{x:.2g}"


def config_title(v):
    """naive_16x16 -> 'простое 16×16', tiled_32x32_fp64 -> 'shared 32×32, double'."""
    parts = v.split("_")
    kind = {"naive": "простое", "tiled": "shared"}.get(parts[0], parts[0])
    title = f"{kind} {parts[1].replace('x', '×')}"
    return title + (", double" if v.endswith("_fp64") else "")


def config_key(v):
    parts = v.split("_")
    bx, by = (int(x) for x in parts[1].split("x"))
    return (v.endswith("_fp64"), parts[0] != "naive", bx * by, -bx)


def cuda_tables(summary):
    kern, total = {}, {}
    for s in summary:
        if s["variant"].endswith("_total"):
            total[(s["variant"][:-len("_total")], s["n"])] = s["mean_s"]
        else:
            kern[(s["variant"], s["n"])] = s["mean_s"]
    configs = sorted({v for v, _ in kern}, key=config_key)
    sizes = sorted({n for _, n in kern})
    return kern, total, configs, sizes


def best_config(kern, configs, n, kind=None):
    cands = [c for c in configs if not c.endswith("_fp64") and (kind is None or c.startswith(kind))
             and (c, n) in kern]
    return min(cands, key=lambda c: kern[(c, n)]) if cands else None


def cpu_baselines():
    """Средние времена ЛР1 (i-k-j) и лучшие времена ЛР2 (по всем числам потоков)."""
    out = {}
    for lab, pick in (("lab_01", lambda r: r["variant"] == "ikj"), ("lab_02", lambda r: True)):
        path = RESULTS / lab / "summary.csv"
        if not path.exists():
            continue
        best = {}
        with path.open(newline="") as f:
            for r in csv.DictReader(f):
                if pick(r):
                    n, t = int(r["n"]), float(r["mean_s"])
                    if n not in best or t < best[n][0]:
                        best[n] = (t, int(r["workers"]))
        out[lab] = best
    return out


def build_cuda_results_block(summary, env):
    kern, total, configs, sizes = cuda_tables(summary)
    nmax = sizes[-1]
    gfl = lambda c, n: 2.0 * n ** 3 / kern[(c, n)] / 1e9
    head = "| Конфигурация | " + " | ".join(f"N = {n}" for n in sizes) + " |"
    sep = "| --- |" + " ---: |" * len(sizes)

    out = [env_caption(env), ""] + env_table(env)
    out += ["", "**Таблица 1. Время работы ядра, мс** (без копирования данных)", "", head, sep]
    for c in configs:
        out.append(f"| {config_title(c)} | " + " | ".join(
            f"{kern[(c, n)] * 1000:.3f}" if (c, n) in kern else "-" for n in sizes) + " |")
    out += ["", "**Таблица 2. Производительность ядра, GFLOPS**", "", head, sep]
    for c in configs:
        out.append(f"| {config_title(c)} | " + " | ".join(
            f"{gfl(c, n):.1f}" if (c, n) in kern else "-" for n in sizes) + " |")

    best = best_config(kern, configs, nmax)
    out += ["", f"**Таблица 3. Копирование данных, лучшая конфигурация ({config_title(best)})**", "",
            "| N | Ядро, мс | С копированием, мс | Доля копирования |", "| ---: | ---: | ---: | ---: |"]
    for n in sizes:
        if (best, n) in kern and (best, n) in total:
            k, t = kern[(best, n)], total[(best, n)]
            out.append(f"| {n} | {k * 1000:.3f} | {t * 1000:.3f} | {(t - k) / t:.0%} |")

    cpu = cpu_baselines()
    if cpu:
        out += ["", f"**Таблица 4. Сравнение с процессором** (ЛР1 и ЛР2 считались на другом компьютере, "
                    f"см. их отчёты)", "",
                "| N | ЛР1, с | ЛР2 (лучшее p), с | CUDA, ядро, с | CUDA с копированием, с "
                "| Ускорение к ЛР1 | Ускорение к ЛР2 |",
                "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for n in sizes:
            b = best_config(kern, configs, n)
            l1 = cpu.get("lab_01", {}).get(n)
            l2 = cpu.get("lab_02", {}).get(n)
            if not b or (b, n) not in total:
                continue
            k, t = kern[(b, n)], total[(b, n)]
            out.append(
                f"| {n} | {f'{l1[0]:.4f}' if l1 else '-'} | "
                f"{f'{l2[0]:.4f} (p = {l2[1]})' if l2 else '-'} | {k:.5f} | {t:.5f} | "
                f"{times(l1[0] / t) + '×' if l1 else '-'} | {times(l2[0] / t) + '×' if l2 else '-'} |")
        out += ["", "Ускорение в таблице 4 посчитано по времени с копированием, то есть честно: "
                    "с учётом передачи матриц на видеокарту и обратно."]

    out += ["",
            "![GFLOPS по конфигурациям](figures/gflops.png)", "",
            f"Рис. 1. Производительность ядра при N = {nmax} для каждой конфигурации", "",
            "![Время ядра](figures/time.png)", "",
            "Рис. 2. Время работы ядра: лучшие варианты простого ядра и ядра с разделяемой памятью, "
            "а также ядро с разделяемой памятью в double (логарифмическая шкала по оси Y)", ""]
    if cpu:
        out += ["![Процессор и видеокарта](figures/cpu_gpu.png)", "",
                "Рис. 3. Время умножения на процессоре (ЛР1, ЛР2) и на видеокарте "
                "(логарифмическая шкала по оси Y)"]
    return out


def build_cuda_summary_block(summary):
    kern, total, configs, sizes = cuda_tables(summary)
    nmax = sizes[-1]
    gfl = lambda c: 2.0 * nmax ** 3 / kern[(c, nmax)] / 1e9
    out = []
    best = best_config(kern, configs, nmax)
    bn = best_config(kern, configs, nmax, "naive")
    bt = best_config(kern, configs, nmax, "tiled")
    out.append(f"- Лучшая конфигурация при N = {nmax}: **{config_title(best)}**, "
               f"{kern[(best, nmax)] * 1000:.2f} мс ({num(gfl(best))} GFLOPS).")
    # Разделяемая память против простого ядра: сравниваем лучшие варианты на каждом размере
    ratios = []
    for n in sizes:
        cn, ct = best_config(kern, configs, n, "naive"), best_config(kern, configs, n, "tiled")
        if cn and ct:
            ratios.append((kern[(cn, n)] / kern[(ct, n)], n))
    if ratios:
        r_best, n_best = max(ratios)
        r_last = dict((n, r) for r, n in ratios).get(nmax)
        line = (f"- Лучшее ядро с разделяемой памятью быстрее лучшего простого ядра "
                f"до {times_word(r_best)[2:]} (при N = {n_best})")
        if r_last is not None and n_best != nmax:
            line += (f", при N = {nmax} разница почти пропадает" if r_last < 1.1
                     else f", при N = {nmax} {times_word(r_last)}")
        out.append(line + ".")
    naive = [c for c in configs if c.startswith("naive") and (c, nmax) in kern]
    if len(naive) > 1:
        worst = max(naive, key=lambda c: kern[(c, nmax)])
        out.append(f"- Размер блока важен: среди простых ядер вариант {config_title(worst)} медленнее, "
                   f"чем {config_title(bn)}, {times_word(kern[(worst, nmax)] / kern[(bn, nmax)])}.")
    fp64 = [c for c in configs if c.endswith("_fp64") and (c, nmax) in kern]
    for c in fp64:
        same = c[:-len("_fp64")]
        if (same, nmax) in kern:
            out.append(f"- В double ({config_title(c)}) ядро медленнее, чем в float, "
                       f"{times_word(kern[(c, nmax)] / kern[(same, nmax)])}.")
    if (best, nmax) in total:
        k, t = kern[(best, nmax)], total[(best, nmax)]
        out.append(f"- Копирование матриц на видеокарту и обратно занимает {(t - k) / t:.0%} "
                   f"общего времени при N = {nmax}.")
    cpu = cpu_baselines()
    if (best, nmax) in total:
        t = total[(best, nmax)]
        for lab, name in (("lab_01", "последовательной версии (ЛР1)"), ("lab_02", "OpenMP (ЛР2)")):
            if nmax in cpu.get(lab, {}):
                out.append(f"- С учётом копирования видеокарта быстрее {name} "
                           f"{times_word(cpu[lab][nmax][0] / t)} при N = {nmax}.")
    return out


def plot_bars(items, path, title, xlabel):
    """items: [(подпись, значение, цвет)] — горизонтальные столбцы, лучший сверху."""
    items = sorted(items, key=lambda x: x[1])
    fig, ax = plt.subplots(figsize=(8, 0.45 * len(items) + 1.4), dpi=150)
    ys = range(len(items))
    ax.barh(list(ys), [v for _, v, _ in items], color=[c for _, _, c in items], height=0.6,
            edgecolor="white", linewidth=2)
    ax.set_yticks(list(ys))
    ax.set_yticklabels([l for l, _, _ in items], color=TEXT)
    vmax = max(v for _, v, _ in items)
    for y, (_, v, _) in zip(ys, items):
        ax.text(v + vmax * 0.01, y, num(v), va="center", fontsize=9, color=TEXT)
    ax.set_xlim(0, vmax * 1.12)
    style_axes(ax, xlabel, "")
    ax.grid(True, axis="x", color=GRID, linewidth=0.8)
    ax.grid(False, axis="y")
    ax.set_title(title, color=TEXT, fontsize=12, loc="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def cuda_figures(summary, figures):
    kern, total, configs, sizes = cuda_tables(summary)
    nmax = sizes[-1]
    items = []
    for c in configs:
        if (c, nmax) in kern:
            color = KERNEL_COLORS["fp64"] if c.endswith("_fp64") else KERNEL_COLORS[c.split("_")[0]]
            items.append((config_title(c), 2.0 * nmax ** 3 / kern[(c, nmax)] / 1e9, color))
    plot_bars(items, figures / "gflops.png", f"Производительность ядра при N = {nmax}", "GFLOPS")

    lines = {}
    for c in (best_config(kern, configs, nmax, "naive"), best_config(kern, configs, nmax, "tiled")) + \
            tuple(c for c in configs if c.endswith("_fp64")):
        if c:
            lines[c] = [(n, kern[(c, n)] * 1000) for n in sizes if (c, n) in kern]
    plot_lines(lines, figures / "time.png", "Время работы ядра", "Время, мс",
               labels={c: config_title(c) for c in lines},
               colors=[KERNEL_COLORS["naive"], KERNEL_COLORS["tiled"], KERNEL_COLORS["fp64"]],
               logy=True, end_labels=False)

    cpu = cpu_baselines()
    if cpu:
        series, labels = {}, {}
        if "lab_01" in cpu:
            series["l1"] = [(n, cpu["lab_01"][n][0]) for n in sizes if n in cpu["lab_01"]]
            labels["l1"] = "ЛР1, процессор"
        if "lab_02" in cpu:
            series["l2"] = [(n, cpu["lab_02"][n][0]) for n in sizes if n in cpu["lab_02"]]
            labels["l2"] = "ЛР2, OpenMP"
        series["gt"] = [(n, total[(best_config(kern, configs, n), n)]) for n in sizes
                        if (best_config(kern, configs, n), n) in total]
        labels["gt"] = "CUDA с копированием"
        series["gk"] = [(n, kern[(best_config(kern, configs, n), n)]) for n in sizes]
        labels["gk"] = "CUDA, только ядро"
        plot_lines(series, figures / "cpu_gpu.png", "Процессор и видеокарта", "Время, с",
                   labels=labels, colors=["#9c9c9c", "#6a4ce2", "#f47230", "#257de0"], logy=True,
                   end_labels=False)


# ---------- отчёт для ЛР5 (Stanford CS149, Program 1: Mandelbrot на потоках) ----------

MODE_TITLES = {"block": "полосы (block)", "interleaved": "чередование строк (interleaved)"}
VIEW_COLORS = {1: "#257de0", 2: "#f47230"}


def load_lab05(results_dir):
    with (results_dir / "results.csv").open(newline="") as f:
        speed = {(int(r["view"]), r["mode"], int(r["threads"])): float(r["speedup"])
                 for r in csv.DictReader(f)}
    per_thread = defaultdict(dict)
    path = results_dir / "thread_times.csv"
    if path.exists():
        with path.open(newline="") as f:
            for r in csv.DictReader(f):
                per_thread[(int(r["view"]), r["mode"], int(r["threads"]))][int(r["thread"])] = \
                    float(r["time_ms"])
    threads = sorted({t for _, _, t in speed})
    views = sorted({v for v, _, _ in speed})
    modes = [m for m in ("block", "interleaved") if any(k[1] == m for k in speed)]
    return speed, per_thread, threads, views, modes


def speedup_table(title, speed, rows, threads):
    out = [title, "", "| | " + " | ".join(f"p = {t}" for t in threads) + " |",
           "| --- |" + " ---: |" * len(threads)]
    for (v, m) in rows:
        out.append(f"| view {v}, {MODE_TITLES[m]} | " + " | ".join(
            f"{speed[(v, m, t)]:.2f}" if (v, m, t) in speed else "-" for t in threads) + " |")
    return out


def thread_times_table(title, per_thread, columns):
    cols = [c for c in columns if c in per_thread]
    if not cols:
        return []
    width = max(len(per_thread[c]) for c in cols)
    out = [title, "", "| Поток | " + " | ".join(f"{MODE_TITLES[m].split()[0]}, p = {t}"
                                               for _, m, t in cols) + " |",
           "| ---: |" + " ---: |" * len(cols)]
    for i in range(width):
        out.append(f"| {i} | " + " | ".join(
            f"{per_thread[c][i]:.1f}" if i in per_thread[c] else "" for c in cols) + " |")
    out.append("| **макс / мин** | " + " | ".join(
        f"**{max(per_thread[c].values()) / min(per_thread[c].values()):.1f}**" for c in cols) + " |")
    return out


def build_lab05_blocks(results_dir, env):
    speed, per_thread, threads, views, modes = load_lab05(results_dir)
    hw = env.get("logical_cpus")
    blocks = {}

    q2 = [env_caption(env).replace("scripts/run.py", "scripts/run_lab05.py"), ""] + env_table(env) + [""]
    q2 += speedup_table("**Таблица 1. Ускорение относительно последовательной версии, схема block**",
                        speed, [(v, "block") for v in views], threads)
    q2 += ["", "![Ускорение block](figures/speedup_block.png)", "",
           "Рис. 3. Ускорение при делении изображения на полосы, пунктиром показано идеальное ускорение S = p"]
    blocks["q2"] = q2

    pick = [t for t in (2, 3, 4, 8) if t in threads]
    q3 = thread_times_table("**Таблица 2. Время работы каждого потока, мс** (view 1, схема block, "
                            "лучший из 5 запусков)", per_thread, [(1, "block", t) for t in pick])
    q3 += ["", "![Время потоков](figures/thread_times.png)", "",
           "Рис. 4. Время работы каждого потока при 8 потоках, view 1"]
    blocks["q3"] = q3

    q4 = speedup_table("**Таблица 3. Ускорение для обеих схем**", speed,
                       [(v, m) for m in modes for v in views], threads)
    q4 += [""] + thread_times_table("**Таблица 4. Время работы каждого потока при 8 потоках, мс** "
                                    "(view 1)", per_thread,
                                    [(1, "block", 8), (1, "interleaved", 8)])
    q4 += ["", "![Ускорение обеих схем](figures/speedup_all.png)", "",
           "Рис. 5. Ускорение при делении на полосы и при чередовании строк"]
    blocks["q4"] = q4

    big = [t for t in threads if t >= 8]
    q5 = ["**Таблица 5. Ускорение при чередовании строк на большом числе потоков**", "",
          "| | " + " | ".join(f"p = {t}" for t in big) + " |", "| --- |" + " ---: |" * len(big)]
    for v in views:
        q5.append(f"| view {v} | " + " | ".join(
            f"{speed[(v, 'interleaved', t)]:.2f}" if (v, "interleaved", t) in speed else "-"
            for t in big) + " |")
    if hw:
        q5 += ["", f"Логических ядер у процессора: {hw}."]
    blocks["q5"] = q5

    # Ключевые числа
    s = []
    b = lambda v, t: speed.get((v, "block", t))
    il = lambda v, t: speed.get((v, "interleaved", t))
    if b(1, 2) and b(1, 3):
        s.append(f"- Полосы, view 1: ускорение {b(1, 2):.2f} на 2 потоках и {b(1, 3):.2f} на 3 потоках"
                 + (": третий поток не ускорил, а замедлил." if b(1, 3) < b(1, 2) else "."))
    pt = per_thread.get((1, "block", 3))
    if pt:
        slow = max(pt, key=pt.get)
        s.append(f"- При 3 потоках (view 1) самый долгий поток {slow} работал {pt[slow]:.0f} мс, "
                 f"самый быстрый {min(pt.values()):.0f} мс: разница "
                 f"{times_word(max(pt.values()) / min(pt.values()))}.")
    for t in (8, hw) if hw and hw != 8 else (8,):
        if il(1, t) and il(2, t):
            s.append(f"- Чередование строк при p = {t}: ускорение {il(1, t):.2f} (view 1) и "
                     f"{il(2, t):.2f} (view 2)" +
                     (f"; полосы при том же p дают {b(1, t):.2f} и {b(2, t):.2f}."
                      if b(1, t) and b(2, t) else "."))
    if il(1, 16) and il(1, 8):
        s.append(f"- 16 потоков против 8 (view 1, чередование): {il(1, 16):.2f} против {il(1, 8):.2f}.")
    blocks["summary"] = s
    return blocks


def lab05_figures(results_dir, figures, env):
    speed, per_thread, threads, views, modes = load_lab05(results_dir)
    ideal = (threads, [float(t) for t in threads], "идеальное S = p")
    series = {v: [(t, speed[(v, "block", t)]) for t in threads if (v, "block", t) in speed]
              for v in views}
    plot_lines(series, figures / "speedup_block.png", "Ускорение, схема block", "Ускорение",
               xlabel="Число потоков p", labels={v: f"view {v}" for v in views},
               colors=[VIEW_COLORS[v] for v in views], reference=ideal)

    series, labels, colors = {}, {}, []
    for m in modes:
        for v in views:
            series[(v, m)] = [(t, speed[(v, m, t)]) for t in threads if (v, m, t) in speed]
            labels[(v, m)] = f"view {v}, {m}"
            colors.append(VIEW_COLORS[v] if m == "interleaved" else ("#84b9f3", "#f9b58d")[v - 1])
    plot_lines(series, figures / "speedup_all.png", "Ускорение обеих схем", "Ускорение",
               xlabel="Число потоков p", labels=labels, colors=colors, reference=ideal,
               end_labels=False)

    # Время потоков при 8 потоках: две группы столбцов
    groups = [(m, per_thread.get((1, m, 8))) for m in modes]
    groups = [(m, g) for m, g in groups if g]
    if groups:
        fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
        width = 0.8 / len(groups)
        for gi, (m, g) in enumerate(groups):
            ids = sorted(g)
            ax.bar([i + (gi - (len(groups) - 1) / 2) * width for i in ids], [g[i] for i in ids],
                   width=width, color=("#9c9c9c", "#257de0")[gi], edgecolor="white", linewidth=1.5,
                   label=MODE_TITLES[m])
        ax.set_xticks(sorted(groups[0][1]))
        ax.set_ylim(0, max(max(g.values()) for _, g in groups) * 1.3)  # место под легенду
        style_axes(ax, "Номер потока", "Время, мс")
        ax.grid(False, axis="x")
        ax.set_title("Время работы потоков, 8 потоков, view 1", color=TEXT, fontsize=12, loc="left")
        ax.legend(frameon=False, labelcolor=TEXT, loc="upper left", ncol=2)
        fig.tight_layout()
        fig.savefig(figures / "thread_times.png")
        plt.close(fig)

    # Изображения фрактала из data/lab_05 (если программа запускалась на этом компьютере)
    try:
        from PIL import Image
        for v in views:
            ppm = RESULTS.parent / "data" / "lab_05" / f"view{v}" / "mandelbrot-serial.ppm"
            if ppm.exists():
                img = Image.open(ppm)
                img.thumbnail((800, 600))
                img.save(figures / f"view{v}.png")
    except ImportError:
        pass


def replace_block(text, name, lines):
    begin, end = f"<!-- {name}:begin -->", f"<!-- {name}:end -->"
    pattern = re.compile(re.escape(begin) + r".*?" + re.escape(end), re.S)
    if not pattern.search(text):
        return text, False
    block = begin + "\n" + "\n".join(lines) + "\n" + end
    return pattern.sub(lambda _: block, text), True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("lab", help="имя лабораторной, например lab_01")
    args = parser.parse_args()

    results_dir = RESULTS / args.lab
    report_dir = REPORTS / args.lab
    csv_path = results_dir / "results.csv"
    if not csv_path.exists():
        print(f"нет {short(csv_path)} — сначала запустите scripts/run.py", file=sys.stderr)
        return 1

    env_path = results_dir / "env.json"
    env = json.loads(env_path.read_text(encoding="utf-8")) if env_path.exists() else {}

    if args.lab == "lab_05":  # другая задача (CS149), свои таблицы
        figures = report_dir / "figures"
        figures.mkdir(parents=True, exist_ok=True)
        lab05_figures(results_dir, figures, env)
        readme = report_dir / "README.md"
        if readme.exists():
            text = readme.read_text(encoding="utf-8")
            for name, lines in build_lab05_blocks(results_dir, env).items():
                text, _ = replace_block(text, name, lines)
            readme.write_text(text, encoding="utf-8")
            print(f"{short(readme)}: таблицы и графики обновлены")
        print(f"Готово: {short(figures)}/*.png")
        return 0

    summary = summarize(load_rows(csv_path))

    with (results_dir / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        writer.writeheader()
        for s in summary:
            writer.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in s.items()})

    # Графики
    figures = report_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    parallel = len({s["workers"] for s in summary}) > 1
    unit_name = "процессов" if args.lab == "lab_03" else "потоков"
    unit_axis = "Число процессов p" if args.lab == "lab_03" else "Число потоков p"

    if args.lab == "lab_04":
        cuda_figures(summary, figures)
        results_block = build_cuda_results_block(summary, env)
        summary_block = build_cuda_summary_block(summary)
    elif parallel:
        parallel_figures(summary, figures, unit_name, unit_axis)
        # С ЛР1 сравниваем только ЛР2: она считается на том же компьютере, а ЛР3 — на кластере
        with_baseline = args.lab == "lab_02"
        results_block = build_parallel_results_block(summary, env, unit_name, with_baseline)
        summary_block = build_parallel_summary_block(summary, unit_name, with_baseline)
    else:
        series = defaultdict(list)
        for s in summary:
            series[s["variant"]].append((s["n"], s["mean_s"]))
        ordered = {v: series[v] for v in VARIANT_TITLES if v in series}
        ordered.update({v: p for v, p in series.items() if v not in ordered})

        plot_lines(ordered, figures / "time.png", "Время умножения матриц N × N", "Время, с")

        base_variant = "ikj" if "ikj" in ordered else next(iter(ordered))
        n0, t0 = ordered[base_variant][0]
        ref_x = sorted({p[0] for pts in ordered.values() for p in pts})
        ref_y = [t0 * (n / n0) ** 3 for n in ref_x]
        plot_lines(ordered, figures / "time_loglog.png",
                   "Время умножения, логарифмический масштаб", "Время, с", log=True,
                   reference=(ref_x, ref_y, "c·N³"))

        gflops = {v: [(n, 2.0 * n ** 3 / t / 1e9) for n, t in pts] for v, pts in ordered.items()}
        plot_lines(gflops, figures / "gflops.png", "Производительность", "GFLOPS")
        results_block = build_results_block(args.lab, summary, env)
        summary_block = build_summary_block(summary)

    # Вставка в README
    readme = report_dir / "README.md"
    if readme.exists():
        text = readme.read_text(encoding="utf-8")
        text, ok_results = replace_block(text, "results", results_block)
        text, _ = replace_block(text, "summary", summary_block)
        # results/<lab>/verify.txt -> блок verify, consistency.txt -> блок consistency и т.д.
        ok_verify = False
        for txt in sorted(results_dir.glob("*.txt")):
            text, ok = replace_block(
                text, txt.stem, ["```text", txt.read_text(encoding="utf-8").rstrip(), "```"])
            if txt.stem == "verify":
                ok_verify = ok
        readme.write_text(text, encoding="utf-8")
        print(f"{short(readme)}: результаты {'обновлены' if ok_results else 'нет меток'}"
              f", верификация {'обновлена' if ok_verify else 'не вставлена'}")

    print(f"Готово: {short(results_dir / 'summary.csv')}, {short(figures)}/*.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
