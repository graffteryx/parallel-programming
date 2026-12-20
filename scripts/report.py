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


def plot_lines(series, path, title, ylabel, log=False, reference=None):
    fig, ax = plt.subplots(figsize=(8, 4.8), dpi=150)
    for i, (variant, pts) in enumerate(series.items()):
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        color = SERIES_COLORS[i % len(SERIES_COLORS)]
        label = VARIANT_TITLES.get(variant, variant)
        ax.plot(xs, ys, color=color, linewidth=2, marker="o", markersize=6,
                markeredgecolor="white", markeredgewidth=1.5, label=label)
        # подпись в конце линии, чтобы не искать цвет в легенде
        ax.annotate(label, (xs[-1], ys[-1]), xytext=(8, 0), textcoords="offset points",
                    va="center", fontsize=9, color=TEXT)
    if reference:
        xs, ys, label = reference
        ax.plot(xs, ys, color=REFERENCE, linewidth=1.5, linestyle="--", label=label)
    if log:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ticks = sorted({p[0] for pts in series.values() for p in pts})
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks])
        ax.minorticks_off()
    else:
        ax.set_ylim(bottom=0)
    style_axes(ax, "Размер матрицы N", ylabel)
    ax.set_title(title, color=TEXT, fontsize=12, loc="left")
    ax.legend(frameon=False, labelcolor=TEXT)
    ax.margins(x=0.12)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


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

    out = ["**Среда выполнения** (заполняется автоматически скриптом `scripts/run.py`):", ""]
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

    # Вставка в README
    readme = report_dir / "README.md"
    if readme.exists():
        text = readme.read_text(encoding="utf-8")
        text, ok_results = replace_block(text, "results",
                                         build_results_block(args.lab, summary, env))
        text, _ = replace_block(text, "summary", build_summary_block(summary))
        verify_path = results_dir / "verify.txt"
        ok_verify = False
        if verify_path.exists():
            text, ok_verify = replace_block(
                text, "verify", ["```text", verify_path.read_text(encoding="utf-8").rstrip(), "```"])
        readme.write_text(text, encoding="utf-8")
        print(f"{short(readme)}: результаты {'обновлены' if ok_results else 'нет меток'}"
              f", верификация {'обновлена' if ok_verify else 'не вставлена'}")

    print(f"Готово: {short(results_dir / 'summary.csv')}, {short(figures)}/*.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
