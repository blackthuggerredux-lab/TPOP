CC = gcc-16
MPICC = mpicc

CFLAGS = -O3 -std=c11 -Wall -Wextra
OMPFLAGS = -fopenmp

PYTHON = python3

.PHONY: all run clean plot

all: mpi_matmul omp_matmul

mpi_matmul: mpi_matmul.c
	$(MPICC) $(CFLAGS) $< -o $@ -lm

omp_matmul: omp_matmul.c
	$(CC) $(CFLAGS) $(OMPFLAGS) $< -o $@ -lm

run: all
	$(PYTHON) run_and_plot.py

plot:
	$(PYTHON) plot.py results.csv

clean:
	rm -f mpi_matmul omp_matmul
	rm -f results.csv results_raw.csv
	rm -f graph.png speedup.png memory.png
	rm -f run.log