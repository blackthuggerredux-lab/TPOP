АВТОМАТИЧЕСКИЙ ЗАПУСК И ГРАФИКИ
1) Установите зависимости один раз: python3 -m pip install matplotlib
2) Сборка и полный эксперимент: make clean && make run
3) После успешного запуска автоматически создаются results.csv, graph.png и run.log.
   graph.png — график только по фактически полученным измерениям.
4) Для одной лишь компиляции: make. Для перестроения графика: make plot.

Сборка: make. MPI: mpirun -np P ./mpi_matmul N.
OpenMP: ./omp_matmul N THREADS.
Сравнивайте пары P=threads=1,2,4,8 при одинаковом N. В MPI время агрегируется
операцией MAX, что учитывает самый медленный процесс. Для оценки памяти используйте
/usr/bin/time -l (максимальный resident set size) для обоих запусков.

Построение графика: заполните results_template.csv реальными временами, сохраните как results.csv; затем выполните:
  python3 -m pip install matplotlib
  python3 plot.py results.csv graph.png
Сравнительный график времени MPI и OpenMP. CSV: mode (MPI/OpenMP),workers,time_s; N должен быть одинаковым. Пустые ячейки — намеренно: экспериментальные данные нельзя подменять вымышленными.
