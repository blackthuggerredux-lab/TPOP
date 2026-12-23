
import csv
import math
import os
import re
import subprocess
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


PROCESSES = [1, 2, 4, 8]
SIZES = [40, 80, 120, 160]
REPEATS = 5

RAW_FILE = "results_raw.csv"
SUMMARY_FILE = "results.csv"
TIME_GRAPH = "graph.png"
SPEEDUP_GRAPH = "speedup.png"
LOG_FILE = "run.log"


def geometric_mean(values):
    if not values or any(value <= 0 for value in values):
        raise ValueError("Geometric mean requires positive values")
    return math.exp(sum(math.log(x) for x in values) / len(values))


def parse_output(output):
    """
    Parse fields of the form key=value from the last output line.
    """
    lines = [line.strip() for line in output.splitlines() if line.strip()]

    if not lines:
        raise RuntimeError("Program produced no output")

    result = {}

    for token in lines[-1].split():
        if "=" in token:
            key, value = token.split("=", 1)
            result[key] = value

    return result


def run_program(algorithm, n, processes):
    binary = "./prim" if algorithm == "Prim" else "./kl"

    command = [
        "mpirun",
        "-np", str(processes),
        binary,
        str(n)
    ]

    if algorithm == "KL":
        command.append("20")

    completed = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=120
    )

    output = completed.stdout + completed.stderr

    if completed.returncode != 0:
        raise RuntimeError(
            f"Command failed: {' '.join(command)}\n{output}"
        )

    data = parse_output(completed.stdout)

    if data.get("valid") != "YES":
        raise RuntimeError(
            f"Correctness check failed: {command}\n{output}"
        )

    if "time" not in data:
        raise RuntimeError(f"Execution time not found:\n{output}")

    elapsed = float(data["time"])

    if elapsed <= 0:
        raise RuntimeError(f"Invalid execution time: {elapsed}")

    if algorithm == "Prim":
        if int(data["edges"]) != n - 1:
            raise RuntimeError(f"Incorrect MST edge count:\n{output}")

        if data["mst_cost"] != data["reference"]:
            raise RuntimeError(f"MST differs from reference:\n{output}")

        signature = (
            data["mst_cost"],
            data["reference"],
            data["edges"]
        )

    else:
        if int(data["A"]) != n // 2 or int(data["B"]) != n // 2:
            raise RuntimeError(f"Partition is not balanced:\n{output}")

        if int(data["final_cut"]) > int(data["initial_cut"]):
            raise RuntimeError(f"Cut was not improved:\n{output}")

        signature = (
            data["initial_cut"],
            data["final_cut"],
            data["A"],
            data["B"]
        )

    return elapsed, data, signature, output


def save_raw(rows):
    fields = [
        "algorithm",
        "vertices",
        "processes",
        "repeat",
        "time_sec",
        "valid",
        "result",
        "output"
    ]

    with open(RAW_FILE, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_summary(rows):
    fields = [
        "algorithm",
        "vertices",
        "processes",
        "repeats",
        "geomean_time_sec",
        "speedup"
    ]

    with open(SUMMARY_FILE, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def create_graphs(summary):
    algorithms = ["Prim", "KL"]

                           
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, algorithm in zip(axes, algorithms):
        for n in SIZES:
            selected = [
                row for row in summary
                if row["algorithm"] == algorithm
                and row["vertices"] == n
            ]

            selected.sort(key=lambda row: row["processes"])

            x = [row["processes"] for row in selected]
            y = [row["geomean_time_sec"] for row in selected]

            ax.plot(x, y, marker="o", label=f"N={n}")

        ax.set_title(f"{algorithm}: execution time")
        ax.set_xlabel("MPI processes")
        ax.set_ylabel("Geometric mean time, sec")
        ax.set_xticks(PROCESSES)
        ax.grid(True)
        ax.legend()

    fig.tight_layout()
    fig.savefig(TIME_GRAPH, dpi=160)
    plt.close(fig)

                    
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, algorithm in zip(axes, algorithms):
        for n in SIZES:
            selected = [
                row for row in summary
                if row["algorithm"] == algorithm
                and row["vertices"] == n
            ]

            selected.sort(key=lambda row: row["processes"])

            x = [row["processes"] for row in selected]
            y = [row["speedup"] for row in selected]

            ax.plot(x, y, marker="o", label=f"N={n}")

        ax.plot(
            PROCESSES,
            PROCESSES,
            linestyle="--",
            label="Ideal speedup"
        )

        ax.set_title(f"{algorithm}: speedup")
        ax.set_xlabel("MPI processes")
        ax.set_ylabel("Speedup")
        ax.set_xticks(PROCESSES)
        ax.grid(True)
        ax.legend()

    fig.tight_layout()
    fig.savefig(SPEEDUP_GRAPH, dpi=160)
    plt.close(fig)


def main():
    raw_rows = []
    summary = []

    signatures = {}

    total_runs = 2 * len(SIZES) * len(PROCESSES) * REPEATS
    completed_runs = 0

    start_all = time.time()

    with open(LOG_FILE, "w", encoding="utf-8") as log:
        log.write("MPI laboratory 6 experiment\n")
        log.write(f"Sizes: {SIZES}\n")
        log.write(f"Processes: {PROCESSES}\n")
        log.write(f"Repeats: {REPEATS}\n\n")

        for algorithm in ["Prim", "KL"]:
            for n in SIZES:
                for processes in PROCESSES:
                    times = []

                    print(
                        f"\n{algorithm}: N={n}, processes={processes}"
                    )

                    for repeat in range(1, REPEATS + 1):
                        elapsed, data, signature, output = run_program(
                            algorithm, n, processes
                        )

                        key = (algorithm, n)

                        if key not in signatures:
                            signatures[key] = signature
                        elif signatures[key] != signature:
                            raise RuntimeError(
                                f"Results differ between configurations: "
                                f"{key}\nExpected: {signatures[key]}\n"
                                f"Got: {signature}"
                            )

                        times.append(elapsed)

                        result_text = (
                            f"mst_cost={data['mst_cost']}"
                            if algorithm == "Prim"
                            else f"final_cut={data['final_cut']}"
                        )

                        raw_rows.append({
                            "algorithm": algorithm,
                            "vertices": n,
                            "processes": processes,
                            "repeat": repeat,
                            "time_sec": f"{elapsed:.9f}",
                            "valid": "YES",
                            "result": result_text,
                            "output": output.strip()
                        })

                        completed_runs += 1

                        print(
                            f"  repeat {repeat}/{REPEATS}: "
                            f"{elapsed:.6f} sec, valid=YES"
                        )

                        log.write(
                            f"\n{algorithm} N={n} P={processes} "
                            f"repeat={repeat}\n{output}\n"
                        )
                        log.flush()

                    mean_time = geometric_mean(times)

                    summary.append({
                        "algorithm": algorithm,
                        "vertices": n,
                        "processes": processes,
                        "repeats": REPEATS,
                        "geomean_time_sec": mean_time
                    })

                    print(
                        f"  geometric mean: {mean_time:.9f} sec"
                    )

                                                                
        baselines = {}

        for row in summary:
            if row["processes"] == 1:
                key = (row["algorithm"], row["vertices"])
                baselines[key] = row["geomean_time_sec"]

        for row in summary:
            key = (row["algorithm"], row["vertices"])
            baseline = baselines[key]

            row["speedup"] = baseline / row["geomean_time_sec"]

                                                            
        for row in summary:
            row["geomean_time_sec"] = (
                f"{row['geomean_time_sec']:.9f}"
            )
            row["speedup"] = f"{row['speedup']:.4f}"

        save_raw(raw_rows)
        save_summary(summary)
        create_graphs(summary)

        duration = time.time() - start_all

        log.write(f"\nTotal runs: {completed_runs}\n")
        log.write(f"Total time: {duration:.3f} sec\n")

    print("\n====================================")
    print("EXPERIMENT COMPLETED")
    print("====================================")
    print(f"Successful runs: {completed_runs}/{total_runs}")
    print(f"Raw measurements: {RAW_FILE}")
    print(f"Summary: {SUMMARY_FILE}")
    print(f"Time graph: {TIME_GRAPH}")
    print(f"Speedup graph: {SPEEDUP_GRAPH}")
    print(f"Log: {LOG_FILE}")
    print(f"Total duration: {duration:.2f} sec")


if __name__ == "__main__":
    try:
        main()
    except Exception as error:
        print(f"\nERROR: {error}", file=sys.stderr)
        sys.exit(1)
