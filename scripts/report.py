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
               xlabel="Размер матрицы N", labels=None, colors=None, logy=False, ylim0=True):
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
        if len(series) <= 4:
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
    for key, title in (("node", "Вычислительный узел"), ("mpi", "MPI"), ("job_id", "Задача SLURM")):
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

    summary = summarize(load_rows(csv_path))
    env_path = results_dir / "env.json"
    env = json.loads(env_path.read_text(encoding="utf-8")) if env_path.exists() else {}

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

    if parallel:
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
