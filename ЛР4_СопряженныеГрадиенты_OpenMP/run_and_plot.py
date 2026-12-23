                      

import csv
import math
import subprocess
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
EXECUTABLE = HERE / "cg"

N = 350
MAX_ITERATIONS = 5000
THREAD_COUNTS = [1, 2, 4, 8]
REPEATS = 5


def geometric_mean(values):
    if not values or any(v <= 0 for v in values):
        raise ValueError("Для геометрического среднего нужны положительные значения.")

    return math.exp(
        sum(math.log(v) for v in values) / len(values)
    )


def build():
    print("Компиляция ЛР4...")

    subprocess.run(
        ["make", "clean"],
        cwd=HERE,
        check=True
    )

    subprocess.run(
        ["make"],
        cwd=HERE,
        check=True
    )


def run_once(mode, threads):
    command = [
        str(EXECUTABLE),
        str(N),
        str(threads),
        str(MAX_ITERATIONS),
        mode,
    ]

    result = subprocess.run(
        command,
        cwd=HERE,
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"Ошибка запуска {mode}, потоков {threads}:\n"
            f"{result.stdout}\n{result.stderr}"
        )

    line = next(
        (x.strip() for x in result.stdout.splitlines()
         if x.startswith("RESULT,")),
        None
    )

    if line is None:
        raise RuntimeError(
            f"Не найдена строка RESULT:\n{result.stdout}"
        )

    fields = line.split(",")

    if len(fields) != 12:
        raise RuntimeError(f"Некорректная строка результата: {line}")

    (
        _,
        result_mode,
        n,
        thread_count,
        iterations,
        total,
        matvec,
        dot,
        update,
        residual,
        max_error,
        valid,
    ) = fields

    if valid != "YES":
        raise RuntimeError(
            f"Проверка корректности не пройдена: {line}"
        )

    return {
        "mode": result_mode,
        "n": int(n),
        "threads": int(thread_count),
        "iterations": int(iterations),
        "total_sec": float(total),
        "matvec_sec": float(matvec),
        "dot_sec": float(dot),
        "update_sec": float(update),
        "residual": float(residual),
        "max_error": float(max_error),
        "valid": valid,
    }


def save_csv(filename, rows, columns):
    path = HERE / filename

    with path.open(
        "w",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=columns
        )
        writer.writeheader()
        writer.writerows(rows)

    print(f"Создан файл: {filename}")


def main():
    build()

    raw = []

    configurations = [
        ("seq", 1)
    ] + [
        ("omp", threads)
        for threads in THREAD_COUNTS
    ]

    total_runs = len(configurations) * REPEATS
    current_run = 0

    print()
    print(f"Размер системы: {N} x {N}")
    print(f"Максимум итераций: {MAX_ITERATIONS}")
    print(f"Повторов на конфигурацию: {REPEATS}")
    print(f"Всего запусков: {total_runs}")
    print()

    for mode, threads in configurations:
        print(f"Режим: {mode}, потоков: {threads}")

        for repeat in range(1, REPEATS + 1):
            current_run += 1

            result = run_once(mode, threads)
            result["run"] = repeat

            raw.append(result)

            print(
                f"  [{current_run}/{total_runs}] "
                f"повтор {repeat}: "
                f"{result['total_sec']:.9f} сек, "
                f"итераций={result['iterations']}, "
                f"невязка={result['residual']:.3e}, "
                f"ошибка={result['max_error']:.3e}"
            )

    raw_columns = [
        "mode",
        "n",
        "threads",
        "run",
        "iterations",
        "total_sec",
        "matvec_sec",
        "dot_sec",
        "update_sec",
        "residual",
        "max_error",
        "valid",
    ]

    save_csv("results_raw.csv", raw, raw_columns)

    summary = []

    for mode, threads in configurations:
        selected = [
            row for row in raw
            if row["mode"] == mode
            and row["threads"] == threads
        ]

        summary.append({
            "mode": mode,
            "n": N,
            "threads": threads,
            "runs": len(selected),
            "iterations": round(
                sum(row["iterations"] for row in selected)
                / len(selected),
                2
            ),
            "total_sec": geometric_mean(
                [row["total_sec"] for row in selected]
            ),
            "matvec_sec": geometric_mean(
                [row["matvec_sec"] for row in selected]
            ),
            "dot_sec": geometric_mean(
                [row["dot_sec"] for row in selected]
            ),
            "update_sec": geometric_mean(
                [row["update_sec"] for row in selected]
            ),
            "residual": max(
                row["residual"] for row in selected
            ),
            "max_error": max(
                row["max_error"] for row in selected
            ),
            "valid": "YES",
        })

    sequential_time = next(
        row["total_sec"]
        for row in summary
        if row["mode"] == "seq"
    )

    for row in summary:
        row["speedup"] = sequential_time / row["total_sec"]

    summary_columns = [
        "mode",
        "n",
        "threads",
        "runs",
        "iterations",
        "total_sec",
        "matvec_sec",
        "dot_sec",
        "update_sec",
        "speedup",
        "residual",
        "max_error",
        "valid",
    ]

    save_csv("results.csv", summary, summary_columns)

    subprocess.run(
        [
            sys.executable,
            "plot.py",
            "results.csv",
            "graph.png",
        ],
        cwd=HERE,
        check=True,
    )

    print()
    print("ИТОГОВЫЕ РЕЗУЛЬТАТЫ")
    print("-" * 100)

    print(
        f"{'Режим':<8}"
        f"{'Потоки':>8}"
        f"{'Время, с':>16}"
        f"{'Ускорение':>14}"
        f"{'MatVec, с':>14}"
        f"{'Dot, с':>14}"
        f"{'Update, с':>14}"
    )

    for row in summary:
        print(
            f"{row['mode']:<8}"
            f"{row['threads']:>8}"
            f"{row['total_sec']:>16.9f}"
            f"{row['speedup']:>14.4f}"
            f"{row['matvec_sec']:>14.9f}"
            f"{row['dot_sec']:>14.9f}"
            f"{row['update_sec']:>14.9f}"
        )

    print()
    print("Все проверки корректности пройдены.")
    print("Эксперимент завершён.")


if __name__ == "__main__":
    try:
        main()
    except (
        subprocess.CalledProcessError,
        RuntimeError,
        ValueError,
        OSError,
    ) as error:
        print(f"ОШИБКА: {error}", file=sys.stderr)
        sys.exit(1)