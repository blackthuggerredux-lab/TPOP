#!/usr/bin/env python3

import csv
import math
import re
import subprocess
import sys
from pathlib import Path
from collections import defaultdict

HERE = Path(__file__).resolve().parent
LOG = HERE / "run.log"

ALGORITHMS = (
    "row-band",
    "blocked",
    "cache-blocked",
    "row-access",
)

SIZES = (128, 256, 384)
WORKERS = (1, 2, 4, 8)
REPEATS = 3

RESULT_RE = re.compile(
    r"RESULT,\s*([^,\s]+),\s*(\d+),\s*(\d+),\s*"
    r"([0-9.eE+-]+),\s*([0-9.eE+-]+),\s*"
    r"([0-9.eE+-]+),\s*(YES|NO),\s*(\d+)"
)


def log(message):
    print(message, flush=True)

    with LOG.open("a", encoding="utf-8") as file:
        file.write(str(message) + "\n")


def geometric_mean(values):
    values = [float(x) for x in values if float(x) > 0]

    if not values:
        return 0.0

    return math.exp(
        sum(math.log(x) for x in values) / len(values)
    )


def run_command(command, expect_result=True):
    log("$ " + " ".join(map(str, command)))

    process = subprocess.run(
        list(map(str, command)),
        cwd=HERE,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )

    if process.stdout:
        log(process.stdout.rstrip())

    if process.returncode != 0:
        raise RuntimeError(
            f"Команда завершилась с кодом {process.returncode}"
        )

    if not expect_result:
        return None

    match = RESULT_RE.search(process.stdout)

    if not match:
        raise RuntimeError(
            "Не удалось разобрать строку RESULT"
        )

    (
        algorithm,
        workers,
        n,
        elapsed,
        checksum,
        error,
        valid,
        memory,
    ) = match.groups()

    if valid != "YES":
        raise RuntimeError(
            f"Ошибка проверки корректности:\n{process.stdout}"
        )

    return {
        "algorithm": algorithm,
        "workers": int(workers),
        "n": int(n),
        "time_sec": float(elapsed),
        "checksum": float(checksum),
        "error": float(error),
        "valid": valid,
        "memory_bytes": int(memory),
    }


def save_csv(path, rows, fields):
    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fields,
        )
        writer.writeheader()
        writer.writerows(rows)

    log(f"Файл сохранён: {path.name}")


def main():
    LOG.write_text("", encoding="utf-8")

    total = (
        len(ALGORITHMS)
        * len(SIZES)
        * len(WORKERS)
        * REPEATS
        * 2
    )

    completed = 0
    raw_rows = []

    log("Начало эксперимента ЛР7")
    log(f"Алгоритмы: {ALGORITHMS}")
    log(f"Размеры матриц: {SIZES}")
    log(f"Число процессов/потоков: {WORKERS}")
    log(f"Повторов: {REPEATS}")
    log(f"Всего запусков: {total}")

    for algorithm in ALGORITHMS:
        for n in SIZES:
            for workers in WORKERS:
                for repeat in range(1, REPEATS + 1):

                    log("")
                    log(
                        f"Прогресс: {completed + 1}/{total}; "
                        f"OpenMP; {algorithm}; n={n}; "
                        f"workers={workers}; repeat={repeat}"
                    )

                    result = run_command([
                        "./omp_matmul",
                        n,
                        workers,
                        algorithm,
                    ])

                    result["mode"] = "OpenMP"
                    result["repeat"] = repeat
                    raw_rows.append(result)
                    completed += 1

                    log("")
                    log(
                        f"Прогресс: {completed + 1}/{total}; "
                        f"MPI; {algorithm}; n={n}; "
                        f"workers={workers}; repeat={repeat}"
                    )

                    result = run_command([
                        "mpirun",
                        "-np",
                        workers,
                        "./mpi_matmul",
                        n,
                        algorithm,
                    ])

                    result["mode"] = "MPI"
                    result["repeat"] = repeat
                    raw_rows.append(result)
                    completed += 1

    raw_fields = [
        "algorithm",
        "n",
        "mode",
        "workers",
        "repeat",
        "time_sec",
        "checksum",
        "error",
        "valid",
        "memory_bytes",
    ]

    save_csv(
        HERE / "results_raw.csv",
        raw_rows,
        raw_fields,
    )

    grouped = defaultdict(list)

    for row in raw_rows:
        key = (
            row["algorithm"],
            row["n"],
            row["mode"],
            row["workers"],
        )
        grouped[key].append(row)

    summary_data = {}
    time_baselines = {}

    for key, values in grouped.items():
        algorithm, n, mode, workers = key

        avg_time = geometric_mean(
            [x["time_sec"] for x in values]
        )

        avg_memory = geometric_mean(
            [x["memory_bytes"] for x in values]
        )

        summary_data[key] = {
            "time": avg_time,
            "memory": avg_memory,
        }

        if workers == 1:
            time_baselines[(algorithm, n, mode)] = avg_time

    summary_rows = []

    for key in sorted(summary_data):
        algorithm, n, mode, workers = key
        data = summary_data[key]

        baseline = time_baselines[
            (algorithm, n, mode)
        ]

        speedup = (
            baseline / data["time"]
            if data["time"] > 0
            else 0.0
        )

        mpi_key = (algorithm, n, "MPI", workers)
        omp_key = (algorithm, n, "OpenMP", workers)

        mpi_memory = summary_data[mpi_key]["memory"]
        omp_memory = summary_data[omp_key]["memory"]

        omp_memory_percent = (
            100.0 * omp_memory / mpi_memory
            if mpi_memory > 0
            else 0.0
        )

        summary_rows.append({
            "algorithm": algorithm,
            "n": n,
            "mode": mode,
            "workers": workers,
            "time_geom_sec": f"{data['time']:.9f}",
            "speedup": f"{speedup:.6f}",
            "memory_geom_bytes": f"{data['memory']:.0f}",
            "openmp_memory_pct_of_mpi": (
                f"{omp_memory_percent:.2f}"
            ),
        })

    summary_fields = [
        "algorithm",
        "n",
        "mode",
        "workers",
        "time_geom_sec",
        "speedup",
        "memory_geom_bytes",
        "openmp_memory_pct_of_mpi",
    ]

    save_csv(
        HERE / "results.csv",
        summary_rows,
        summary_fields,
    )

    log("")
    log("Все измерения завершены успешно.")
    log(f"Успешных запусков: {completed}/{total}")
    log("Построение графиков...")

    run_command(
        [
            sys.executable,
            "plot.py",
            "results.csv",
        ],
        expect_result=False,
    )

    log("")
    log("EXPERIMENT COMPLETED")
    log("Результаты:")
    log("  results_raw.csv")
    log("  results.csv")
    log("  graph.png")
    log("  speedup.png")
    log("  memory.png")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        log(f"ОШИБКА: {error}")
        sys.exit(1)