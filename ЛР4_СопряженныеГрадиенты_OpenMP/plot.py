                      

import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


HERE = Path(__file__).resolve().parent

source = HERE / (
    sys.argv[1] if len(sys.argv) > 1 else "results.csv"
)

output = HERE / (
    sys.argv[2] if len(sys.argv) > 2 else "graph.png"
)

if not source.exists():
    raise SystemExit(f"Не найден файл {source}")

with source.open(
    newline="",
    encoding="utf-8-sig"
) as file:
    rows = list(csv.DictReader(file))

if not rows:
    raise SystemExit("Файл результатов пуст.")

required = {
    "mode",
    "threads",
    "total_sec",
    "speedup",
    "matvec_sec",
    "dot_sec",
    "update_sec",
}

if not required.issubset(rows[0].keys()):
    raise SystemExit(
        "Неверный формат results.csv. "
        "Сначала выполните python3 run_and_plot.py"
    )

sequential = [
    row for row in rows
    if row["mode"] == "seq"
]

parallel = sorted(
    [
        row for row in rows
        if row["mode"] == "omp"
    ],
    key=lambda row: int(row["threads"])
)

if not sequential or not parallel:
    raise SystemExit(
        "В CSV должны присутствовать последовательные "
        "и параллельные результаты."
    )

seq_time = float(sequential[0]["total_sec"])

threads = [int(row["threads"]) for row in parallel]
times = [float(row["total_sec"]) for row in parallel]
speedups = [float(row["speedup"]) for row in parallel]

matvec = [float(row["matvec_sec"]) for row in parallel]
dot = [float(row["dot_sec"]) for row in parallel]
update = [float(row["update_sec"]) for row in parallel]

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

                             
axes[0].axhline(
    y=seq_time,
    linestyle="--",
    label="Sequential",
)

axes[0].plot(
    threads,
    times,
    marker="o",
    label="OpenMP",
)

axes[0].set_title("Время выполнения")
axes[0].set_xlabel("Количество потоков")
axes[0].set_ylabel("Время, сек")
axes[0].set_xticks(threads)
axes[0].grid(True)
axes[0].legend()

                      
axes[1].plot(
    threads,
    speedups,
    marker="o",
    label="OpenMP speedup",
)

axes[1].plot(
    threads,
    threads,
    linestyle="--",
    label="Идеальное ускорение",
)

axes[1].axhline(
    y=1.0,
    linestyle=":",
)

axes[1].set_title("Ускорение")
axes[1].set_xlabel("Количество потоков")
axes[1].set_ylabel("S(p)")
axes[1].set_xticks(threads)
axes[1].grid(True)
axes[1].legend()

                                       
axes[2].plot(
    threads,
    matvec,
    marker="o",
    label="Matrix-vector",
)

axes[2].plot(
    threads,
    dot,
    marker="o",
    label="Dot product",
)

axes[2].plot(
    threads,
    update,
    marker="o",
    label="Vector updates",
)

axes[2].set_title("Время компонентов")
axes[2].set_xlabel("Количество потоков")
axes[2].set_ylabel("Время, сек")
axes[2].set_xticks(threads)
axes[2].grid(True)
axes[2].legend()

fig.suptitle("Метод сопряжённых градиентов: последовательная и OpenMP версии")

fig.tight_layout()
fig.savefig(output, dpi=180)
plt.close(fig)

print(f"График сохранён: {output}")