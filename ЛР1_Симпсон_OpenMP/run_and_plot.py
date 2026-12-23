                      
"""Запуск серии экспериментов, запись реальных замеров и автоматическое построение графика."""
import csv, math, os, re, subprocess, sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
LOG=HERE/"run.log"
def execute(cmd):
    print("$ "+" ".join(map(str,cmd)), flush=True)
    p=subprocess.run(list(map(str,cmd)),cwd=HERE,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    print(p.stdout, end="", flush=True)
    with LOG.open("a",encoding="utf-8") as f:
        f.write("$ "+" ".join(map(str,cmd))+"\n"+p.stdout+"\n")
    if p.returncode:
        raise SystemExit(f"Команда завершилась с кодом {p.returncode}; см. run.log")
    return p.stdout
def save(rows, fields):
    with (HERE/"results.csv").open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    print(f"Данные сохранены: {HERE/'results.csv'}")
def plot():
    execute([sys.executable,"plot.py","results.csv","graph.png"])
LOG.write_text("",encoding="utf-8")
rows=[]
LAB=Path(__file__).parent.name

if LAB.startswith("ЛР1"):
    out=execute(["./simpson","5"])
    for line in out.splitlines():
        m=re.match(r"(\d+),([0-9.eE+-]+),([0-9.eE+-]+),([0-9.eE+-]+)",line.strip())
        if m:
            th,tm,res,err=m.groups()
            rows.append(dict(threads=int(th),time_sec=float(tm),result=float(res),abs_error=float(err)))
    save(rows,["threads","time_sec","result","abs_error"])

elif LAB.startswith("ЛР2"):
    out=execute(["./matvec","600","600","64","64","64"])
    for line in out.splitlines():
        parts=line.strip().split(",")
        if len(parts)==4 and parts[0] in ("row-band","column-band","block"):
            rows.append(dict(algorithm=parts[0],threads=int(parts[1]),time_sec=float(parts[2]),checksum=float(parts[3])))
    save(rows,["algorithm","threads","time_sec","checksum"])

elif LAB.startswith("ЛР3"):
    out=execute(["./matmul","384","32"])
    for line in out.splitlines():
        parts=line.strip().split(",")
        if len(parts)==4 and parts[0] in ("row-band","blocked","cache-blocked","row-access-blocked"):
            rows.append(dict(algorithm=parts[0],threads=int(parts[1]),time_sec=float(parts[2]),checksum=float(parts[3])))
    save(rows,["algorithm","threads","time_sec","checksum"])

elif LAB.startswith("ЛР4"):
    for th in (1,2,4,8):
        times=[]
        for rep in range(5):
            out=execute(["./cg","350",str(th),"5000"])
            m=re.search(r"time=([0-9.eE+-]+)",out)
            if not m: raise SystemExit("Не удалось разобрать время cg")
            times.append(float(m.group(1)))
        gm=math.exp(sum(math.log(max(x,1e-15)) for x in times)/len(times))
        rows.append(dict(threads=th,time_sec=gm,repeats=5))
    save(rows,["threads","time_sec","repeats"])

elif LAB.startswith("ЛР5"):
    for n in (10000,20000,30000,40000):
        for th in (1,2,4,8):
            out=execute(["./sort",str(n),str(th)])
            m=re.search(r"time=([0-9.eE+-]+).*sorted=(YES|NO)",out)
            if not m or m.group(2)!="YES": raise SystemExit("Сортировка не прошла проверку!")
            rows.append(dict(n=n,threads=th,time_sec=float(m.group(1)),sorted=m.group(2)))
    save(rows,["n","threads","time_sec","sorted"])

elif LAB.startswith("ЛР6"):
    for alg,exe,n in (("Prim","prim",160),("Kernighan-Lin","kl",80)):
        for procs in (1,2,4,8):
            out=execute(["mpirun","-np",str(procs),"./"+exe,str(n)])
            m=re.search(r"time=([0-9.eE+-]+)",out)
            if not m: raise SystemExit(f"Не удалось разобрать время {alg}")
            rows.append(dict(algorithm=alg,processes=procs,n=n,time_sec=float(m.group(1))))
    save(rows,["algorithm","processes","n","time_sec"])

elif LAB.startswith("ЛР7"):
    for workers in (1,2,4,8):
        out=execute(["mpirun","-np",str(workers),"./mpi_matmul","384"])
        m=re.search(r"max_time=([0-9.eE+-]+).*checksum=([0-9.eE+-]+)",out)
        if not m: raise SystemExit("Не удалось разобрать MPI результат")
        rows.append(dict(mode="MPI",workers=workers,time_sec=float(m.group(1)),checksum=float(m.group(2))))
        out=execute(["./omp_matmul","384",str(workers)])
        m=re.search(r"time=([0-9.eE+-]+).*checksum=([0-9.eE+-]+)",out)
        if not m: raise SystemExit("Не удалось разобрать OpenMP результат")
        rows.append(dict(mode="OpenMP",workers=workers,time_sec=float(m.group(1)),checksum=float(m.group(2))))
    save(rows,["mode","workers","time_sec","checksum"])
else:
    raise SystemExit("Неизвестная лабораторная папка.")
if not rows:
    raise SystemExit("Нет измерений: CSV и график не созданы.")
plot()
