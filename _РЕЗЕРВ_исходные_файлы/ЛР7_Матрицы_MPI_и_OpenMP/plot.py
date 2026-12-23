#!/usr/bin/env python3

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent

ALGORITHMS = (
    "row-band",
    "blocked",
    "cache-blocked",
    "row-access",
)

MODES = ("MPI", "OpenMP")
WORKERS = (1, 2, 4, 8)


def load_data(filename):
    path = HERE / filename

    with path.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as file:
        return list(csv.DictReader(file))


def save_time_graph(rows):
    for algorithm in ALGORITHMS:
        for mode in MODES:
            subset = [
                row for row in rows
                if row["algorithm"] == algorithm
                and row["mode"] == mode
                and int(row["n"]) == 384
            ]

            subset.sort(
                key=lambda row: int(row["workers"])
            )

            if not subset:
                continue

            x = [int(row["workers"]) for row in subset]
            y = [
                float(row["time_geom_sec"])
                for row in subset
            ]

            plt.plot(
                x,
                y,
                marker="o",
                label=f"{algorithm}, {mode}",
            )

    plt.xlabel("Количество процессов / потоков")
    plt.ylabel("Время выполнения, сек")
    plt.title("Время умножения матриц (n=384)")
    plt.xticks(WORKERS)
    plt.grid(True)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(HERE / "graph.png", dpi=160)
    plt.close()


def save_speedup_graph(rows):
    for algorithm in ALGORITHMS:
        for mode in MODES:
            subset = [
                row for row in rows
                if row["algorithm"] == algorithm
                and row["mode"] == mode
                and int(row["n"]) == 384
            ]

            subset.sort(
                key=lambda row: int(row["workers"])
            )

            if not subset:
                continue

            x = [int(row["workers"]) for row in subset]
            y = [
                float(row["speedup"])
                for row in subset
            ]

            plt.plot(
                x,
                y,
                marker="o",
                label=f"{algorithm}, {mode}",
            )

    plt.xlabel("Количество процессов / потоков")
    plt.ylabel("Ускорение")
    plt.title("Ускорение относительно одного исполнителя (n=384)")
    plt.xticks(WORKERS)
    plt.grid(True)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(HERE / "speedup.png", dpi=160)
    plt.close()


def save_memory_graph(rows):
    for algorithm in ALGORITHMS:
        for mode in MODES:
            subset = [
                row for row in rows
                if row["algorithm"] == algorithm
                and row["mode"] == mode
                and int(row["n"]) == 384
            ]

            subset.sort(
                key=lambda row: int(row["workers"])
            )

            if not subset:
                continue

            x = [int(row["workers"]) for row in subset]
            y = [
                float(row["memory_geom_bytes"]) / (1024 * 1024)
                for row in subset
            ]

            plt.plot(
                x,
                y,
                marker="o",
                label=f"{algorithm}, {mode}",
            )

    plt.xlabel("Количество процессов / потоков")
    plt.ylabel("Память, МБ")
    plt.title("Использование памяти (n=384)")
    plt.xticks(WORKERS)
    plt.grid(True)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(HERE / "memory.png", dpi=160)
    plt.close()


def main():
    filename = (
        sys.argv[1]
        if len(sys.argv) > 1
        else "results.csv"
    )

    rows = load_data(filename)

    if not rows:
        raise RuntimeError(
            f"Файл {filename} не содержит результатов"
        )

    required = {
        "algorithm",
        "n",
        "mode",
        "workers",
        "time_geom_sec",
        "speedup",
        "memory_geom_bytes",
    }

    missing = required - set(rows[0].keys())

    if missing:
        raise RuntimeError(
            f"В CSV отсутствуют столбцы: {sorted(missing)}"
        )

    save_time_graph(rows)
    save_speedup_graph(rows)
    save_memory_graph(rows)

    print("Графики сохранены:")
    print("graph.png")
    print("speedup.png")
    print("memory.png")


if __name__ == "__main__":
    main()