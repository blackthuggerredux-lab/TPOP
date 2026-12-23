CC = gcc-16
MPICC = mpicc
CFLAGS ?= -O3 -std=c11 -Wall -Wextra
OMPFLAGS ?= -fopenmp
PYTHON = python3

.PHONY: all run clean plot
all: simpson

simpson: main.c
	$(CC) $(CFLAGS) $(OMPFLAGS) $< -o $@ -lm

run: all
	$(PYTHON) run_and_plot.py

plot:
	$(PYTHON) plot.py results.csv graph.png

clean:
	rm -f simpson results.csv graph.png run.log
