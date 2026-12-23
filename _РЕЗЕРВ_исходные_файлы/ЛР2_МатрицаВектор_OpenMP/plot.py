#!/usr/bin/env python3
"""Построение графика из results.csv; вызывается автоматически целью make run."""
import csv, sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

src = Path(sys.argv[1] if len(sys.argv)>1 else "results.csv")
out = Path(sys.argv[2] if len(sys.argv)>2 else "graph.png")
if not src.exists():
    raise SystemExit(f"Не найден файл результатов: {src}")
with src.open(newline="", encoding="utf-8-sig") as f:
    rows = list(csv.DictReader(f))
rows = [r for r in rows if r.get("time_sec") or r.get("time_s")]
if not rows:
    raise SystemExit("В results.csv нет измерений; график не создан.")
def val(r, k):
    return float(r[k])
fig, ax = plt.subplots(figsize=(8,5))
fields = rows[0].keys()
if "algorithm" in fields and "threads" in fields:
    for name in sorted({r["algorithm"] for r in rows}):
        d=sorted((r for r in rows if r["algorithm"]==name), key=lambda r:val(r,"threads"))
        ax.plot([val(r,"threads") for r in d],[val(r,"time_sec" if r.get("time_sec") else "time_s") for r in d],marker="o",label=name)
    ax.set_xlabel("Число потоков"); ax.legend()
elif "algorithm" in fields and "processes" in fields:
    for name in sorted({r["algorithm"] for r in rows}):
        d=sorted((r for r in rows if r["algorithm"]==name),key=lambda r:val(r,"processes"))
        ax.plot([val(r,"processes") for r in d],[val(r,"time_sec" if r.get("time_sec") else "time_s") for r in d],marker="o",label=name)
    ax.set_xlabel("Число MPI-процессов"); ax.legend()
elif "mode" in fields:
    for name in sorted({r["mode"] for r in rows}):
        d=sorted((r for r in rows if r["mode"]==name),key=lambda r:val(r,"workers"))
        ax.plot([val(r,"workers") for r in d],[val(r,"time_sec") for r in d],marker="o",label=name)
    ax.set_xlabel("Число процессов / потоков"); ax.legend()
elif "threads" in fields:
    d=sorted(rows,key=lambda r:val(r,"threads"))
    ax.plot([val(r,"threads") for r in d],[val(r,"time_sec" if r.get("time_sec") else "time_s") for r in d],marker="o")
    ax.set_xlabel("Число потоков")
else:
    raise SystemExit("Неизвестный формат results.csv.")
ax.set_ylabel("Время выполнения, с")
ax.set_title("Экспериментальные результаты")
ax.grid(True,alpha=.3)
fig.tight_layout()
fig.savefig(out,dpi=180)
print(f"График сохранён: {out}")
