import csv
import math
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parent
EXECUTABLE = BASE_DIR / "matmul"

MATRIX_SIZE = 384
THREAD_COUNTS = [1, 2, 4, 16]
ALGORITHMS = [
    "row-band",
    "blocked",
    "cache-blocked",
    "row-access",
]
REPEATS = 10


def geometric_mean(values):
    if not values or any(value <= 0 for value in values):
        raise ValueError("Для геометрического среднего нужны положительные значения.")

    return math.exp(sum(math.log(value) for value in values) / len(values))


def build_program():
    print("Компиляция программы...")

    subprocess.run(
        ["make", "clean"],
        cwd=BASE_DIR,
        check=True,
    )

    subprocess.run(
        ["make"],
        cwd=BASE_DIR,
        check=True,
    )

    if not EXECUTABLE.exists():
        raise FileNotFoundError(
            f"Не найден исполняемый файл: {EXECUTABLE}"
        )


def run_once(algorithm, threads):
    command = [
        str(EXECUTABLE),
        algorithm,
        str(threads),
        str(MATRIX_SIZE),
    ]

    result = subprocess.run(
        command,
        cwd=BASE_DIR,
        capture_output=True,
        text=True,
        check=True,
    )

    result_line = None

    for line in result.stdout.splitlines():
        if line.startswith("RESULT,"):
            result_line = line.strip()
            break

    if result_line is None:
        raise RuntimeError(
            f"Не удалось получить результат для {algorithm}, "
            f"threads={threads}.\nВывод программы:\n{result.stdout}"
        )

    fields = result_line.split(",")

    if len(fields) != 8:
        raise RuntimeError(f"Некорректная строка результата: {result_line}")

    _, name, thread_count, n, elapsed, checksum, error, valid = fields

    if valid != "YES":
        raise RuntimeError(
            f"Ошибка корректности: {algorithm}, {threads} потоков, "
            f"max_error={error}"
        )

    return {
        "algorithm": name,
        "threads": int(thread_count),
        "matrix_size": int(n),
        "time_sec": float(elapsed),
        "checksum": float(checksum),
        "max_error": float(error),
        "valid": valid,
    }


def save_raw_results(rows):
    path = BASE_DIR / "results_raw.csv"

    columns = [
        "algorithm",
        "threads",
        "matrix_size",
        "run",
        "time_sec",
        "checksum",
        "max_error",
        "valid",
    ]

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()

        for row in rows:
            writer.writerow(row)

    print(f"Все отдельные измерения сохранены: {path.name}")


def save_summary(rows):
    path = BASE_DIR / "results.csv"

    columns = [
        "algorithm",
        "threads",
        "matrix_size",
        "runs",
        "mean_time_sec",
        "geometric_mean_time_sec",
        "speedup",
        "checksum",
        "max_error",
        "valid",
    ]

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    print(f"Сводные результаты сохранены: {path.name}")


def create_plot(rows):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for algorithm in ALGORITHMS:
        selected = [
            row for row in rows
            if row["algorithm"] == algorithm
        ]

        selected.sort(key=lambda row: row["threads"])

        threads = [row["threads"] for row in selected]
        times = [row["geometric_mean_time_sec"] for row in selected]
        speedups = [row["speedup"] for row in selected]

        axes[0].plot(
            threads,
            times,
            marker="o",
            linewidth=2,
            label=algorithm,
        )

        axes[1].plot(
            threads,
            speedups,
            marker="o",
            linewidth=2,
            label=algorithm,
        )

    axes[0].set_title("Время выполнения")
    axes[0].set_xlabel("Количество потоков")
    axes[0].set_ylabel("Геометрическое среднее времени, сек")
    axes[0].set_xticks(THREAD_COUNTS)
    axes[0].grid(True)
    axes[0].legend()

    axes[1].set_title("Ускорение")
    axes[1].set_xlabel("Количество потоков")
    axes[1].set_ylabel("Ускорение")
    axes[1].set_xticks(THREAD_COUNTS)
    axes[1].axhline(y=1.0, linestyle="--")
    axes[1].grid(True)
    axes[1].legend()

    fig.suptitle(
        f"Умножение матриц {MATRIX_SIZE}x{MATRIX_SIZE}, "
        f"{REPEATS} запусков"
    )

    fig.tight_layout()

    output = BASE_DIR / "graph.png"
    fig.savefig(output, dpi=160)
    plt.close(fig)

    print(f"График сохранён: {output.name}")


def main():
    build_program()

    raw_rows = []

    total = len(ALGORITHMS) * len(THREAD_COUNTS) * REPEATS
    current = 0

    print()
    print(f"Размер матриц: {MATRIX_SIZE}x{MATRIX_SIZE}")
    print(f"Алгоритмов: {len(ALGORITHMS)}")
    print(f"Количество потоков: {THREAD_COUNTS}")
    print(f"Повторов на конфигурацию: {REPEATS}")
    print(f"Всего измерений: {total}")
    print()

    for algorithm in ALGORITHMS:
        for threads in THREAD_COUNTS:
            print(
                f"Алгоритм: {algorithm}, "
                f"потоков: {threads}"
            )

            for run_number in range(1, REPEATS + 1):
                current += 1

                result = run_once(algorithm, threads)

                result["run"] = run_number
                raw_rows.append(result)

                print(
                    f"  [{current}/{total}] "
                    f"запуск {run_number}/{REPEATS}: "
                    f"{result['time_sec']:.9f} сек, "
                    f"error={result['max_error']:.3e}"
                )

    save_raw_results(raw_rows)

    summary = []

    for algorithm in ALGORITHMS:
        for threads in THREAD_COUNTS:
            selected = [
                row for row in raw_rows
                if row["algorithm"] == algorithm
                and row["threads"] == threads
            ]

            times = [row["time_sec"] for row in selected]

            mean_time = sum(times) / len(times)
            geo_time = geometric_mean(times)

            summary.append({
                "algorithm": algorithm,
                "threads": threads,
                "matrix_size": MATRIX_SIZE,
                "runs": len(times),
                "mean_time_sec": f"{mean_time:.9f}",
                "geometric_mean_time_sec": f"{geo_time:.9f}",
                "speedup": "",
                "checksum": f"{selected[-1]['checksum']:.12f}",
                "max_error": f"{max(row['max_error'] for row in selected):.12e}",
                "valid": "YES",
            })

    # Ускорение рассчитывается относительно одного потока
    # для каждого алгоритма отдельно.
    for algorithm in ALGORITHMS:
        baseline = next(
            row for row in summary
            if row["algorithm"] == algorithm
            and row["threads"] == 1
        )

        baseline_time = float(baseline["geometric_mean_time_sec"])

        for row in summary:
            if row["algorithm"] == algorithm:
                current_time = float(row["geometric_mean_time_sec"])
                row["speedup"] = f"{baseline_time / current_time:.4f}"

    save_summary(summary)
    create_plot(summary)

    print()
    print("ИТОГОВАЯ ТАБЛИЦА")
    print("-" * 85)
    print(
        f"{'Алгоритм':<18}"
        f"{'Потоки':>8}"
        f"{'Время, сек':>16}"
        f"{'Ускорение':>14}"
        f"{'Проверка':>12}"
    )

    for row in summary:
        print(
            f"{row['algorithm']:<18}"
            f"{row['threads']:>8}"
            f"{float(row['geometric_mean_time_sec']):>16.9f}"
            f"{float(row['speedup']):>14.4f}"
            f"{row['valid']:>12}"
        )

    print()
    print("Эксперимент завершён успешно.")


if __name__ == "__main__":
    try:
        main()
    except (subprocess.CalledProcessError, RuntimeError,
            FileNotFoundError, ValueError) as error:
        print(f"ОШИБКА: {error}", file=sys.stderr)
        sys.exit(1)