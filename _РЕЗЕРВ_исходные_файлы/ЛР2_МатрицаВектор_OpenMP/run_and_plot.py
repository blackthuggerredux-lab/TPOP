#!/usr/bin/env python3

import csv
import subprocess
import sys
from pathlib import Path


# Папка, в которой находится этот скрипт
BASE_DIR = Path(__file__).resolve().parent

# Исполняемый файл
PROGRAM = BASE_DIR / "matvec"

# Файл с результатами
RESULTS_FILE = BASE_DIR / "results.csv"

# Скрипт построения графика
PLOT_SCRIPT = BASE_DIR / "plot.py"

# Имя итогового графика
GRAPH_FILE = BASE_DIR / "graph.png"

# Параметры эксперимента
M = 1200
N = 1200
K = 32
P = 32
Q = 32


def main():
    print("Лабораторная работа №2")
    print("Умножение матрицы на вектор с использованием OpenMP")
    print()

    # Проверяем наличие программы
    if not PROGRAM.exists():
        print("Программа matvec не найдена.")
        print("Сначала выполните команду make.")
        sys.exit(1)

    # Проверяем наличие скрипта построения графика
    if not PLOT_SCRIPT.exists():
        print("Файл plot.py не найден.")
        sys.exit(1)

    # Запускаем вычислительную программу
    command = [
        str(PROGRAM),
        str(M),
        str(N),
        str(K),
        str(P),
        str(Q)
    ]

    print("Размер матрицы:", M, "x", N)
    print("Параметры K, P, Q:", K, P, Q)
    print()
    print("$", " ".join(command))
    print()

    result = subprocess.run(
        command,
        cwd=BASE_DIR,
        capture_output=True,
        text=True
    )

    # Показываем вывод программы
    print(result.stdout)

    if result.stderr:
        print("Сообщения программы:")
        print(result.stderr)

    if result.returncode != 0:
        print("Ошибка выполнения matvec.")
        sys.exit(result.returncode)

    # Извлекаем результаты измерений
    measurements = []

    for line in result.stdout.splitlines():
        parts = [item.strip() for item in line.split(",")]

        if len(parts) != 4:
            continue

        algorithm = parts[0]

        if algorithm not in (
            "row-band",
            "column-band",
            "block-pq"
        ):
            continue

        try:
            threads = int(parts[1])
            time_sec = float(parts[2])
            checksum = float(parts[3])
        except ValueError:
            continue

        measurements.append({
            "algorithm": algorithm,
            "threads": threads,
            "time_sec": time_sec,
            "checksum": checksum
        })

    # Проверяем количество измерений
    expected_algorithms = {
        "row-band",
        "column-band",
        "block-pq"
    }

    expected_threads = {1, 2, 4, 16}

    actual = {
        (item["algorithm"], item["threads"])
        for item in measurements
    }

    expected = {
        (algorithm, threads)
        for algorithm in expected_algorithms
        for threads in expected_threads
    }

    if actual != expected:
        print("Ошибка: получены не все результаты.")
        print("Ожидалось 12 измерений, получено:", len(measurements))

        missing = expected - actual

        if missing:
            print("Отсутствуют:")
            for item in sorted(missing):
                print(item)

        sys.exit(1)

    # Сортируем результаты для удобства
    measurements.sort(
        key=lambda item: (
            item["algorithm"],
            item["threads"]
        )
    )

    # Сохраняем CSV
    with open(
        RESULTS_FILE,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "algorithm",
                "threads",
                "time_sec",
                "checksum"
            ]
        )

        writer.writeheader()
        writer.writerows(measurements)

    print("Данные сохранены:", RESULTS_FILE)
    print()
    print("Всего записано измерений:", len(measurements))
    print()

    # Строим график
    plot_command = [
        sys.executable,
        str(PLOT_SCRIPT),
        str(RESULTS_FILE),
        str(GRAPH_FILE)
    ]

    print("$", " ".join(plot_command))
    print()

    plot_result = subprocess.run(
        plot_command,
        cwd=BASE_DIR,
        text=True
    )

    if plot_result.returncode != 0:
        print("Не удалось построить график.")
        sys.exit(plot_result.returncode)

    print()
    print("Эксперимент успешно завершён.")
    print("CSV:", RESULTS_FILE)
    print("График:", GRAPH_FILE)


if __name__ == "__main__":
    main()