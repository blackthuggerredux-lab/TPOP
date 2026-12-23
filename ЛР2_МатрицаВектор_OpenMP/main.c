
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <omp.h>

  
                                                             

                                                       
                                                        
                                        

           
                      
  

#define A(i, j) a[(size_t)(i) * (size_t)n + (size_t)(j)]

static double checksum(const double *v, int m)
{
  double sum = 0.0;

  for (int i = 0; i < m; i++)
    sum += v[i];

  return sum;
}

static double max_error(const double *x,
                        const double *y,
                        int m)
{
  double error = 0.0;

  for (int i = 0; i < m; i++)
  {
    double d = fabs(x[i] - y[i]);

    if (d > error)
      error = d;
  }

  return error;
}

int main(int argc, char **argv)
{
  int m = 1200;
  int n = 1200;
  int k = 32;
  int p = 32;
  int q = 32;

  if (argc > 1)
    m = atoi(argv[1]);
  if (argc > 2)
    n = atoi(argv[2]);
  if (argc > 3)
    k = atoi(argv[3]);
  if (argc > 4)
    p = atoi(argv[4]);
  if (argc > 5)
    q = atoi(argv[5]);

  if (m <= 0 || n <= 0 || k <= 0 || p <= 0 || q <= 0)
  {
    fprintf(stderr, "Все параметры должны быть положительными.\n");
    return 1;
  }

  const int thread_counts[] = {1, 2, 4, 16};
  const int repetitions = 5;

  omp_set_dynamic(0);

  double *a = malloc((size_t)m * n * sizeof(double));
  double *b = malloc((size_t)n * sizeof(double));
  double *reference = calloc((size_t)m, sizeof(double));
  double *y = calloc((size_t)m, sizeof(double));

  if (!a || !b || !reference || !y)
  {
    fprintf(stderr, "Ошибка выделения памяти.\n");
    free(a);
    free(b);
    free(reference);
    free(y);
    return 2;
  }

                                        
  for (int i = 0; i < m; i++)
  {
    for (int j = 0; j < n; j++)
    {
      A(i, j) = (double)((i * 17LL + j * 13LL) % 101) / 101.0;
    }
  }

  for (int j = 0; j < n; j++)
  {
    b[j] = (double)(j % 19) / 19.0;
  }

    
                                                       
                                                               
    
  for (int i = 0; i < m; i++)
  {
    double sum = 0.0;

    for (int j = 0; j < n; j++)
      sum += A(i, j) * b[j];

    reference[i] = sum;
  }

  double reference_checksum = checksum(reference, m);

  printf("algorithm,threads,time_sec,checksum\n");

    
                
                                    

                                           
                                                      
    
  for (int ti = 0; ti < 4; ti++)
  {
    int threads = thread_counts[ti];
    double total_time = 0.0;

    for (int rep = 0; rep < repetitions; rep++)
    {
      double start = omp_get_wtime();

#pragma omp parallel for num_threads(threads) schedule(static)
      for (int ib = 0; ib < m; ib += k)
      {
        int iend = ib + k;

        if (iend > m)
          iend = m;

        for (int i = ib; i < iend; i++)
        {
          double sum = 0.0;

          for (int j = 0; j < n; j++)
            sum += A(i, j) * b[j];

          y[i] = sum;
        }
      }

      total_time += omp_get_wtime() - start;
    }

    double error = max_error(reference, y, m);

    if (error > 1e-10)
    {
      fprintf(stderr, "Ошибка row-band: %.3e\n", error);
      return 3;
    }

    printf("row-band,%d,%.9f,%.12f\n",
           threads,
           total_time / repetitions,
           checksum(y, m));
  }

    
                
                                     

                                               
                                                          
                                                        

                                                    
    
  for (int ti = 0; ti < 4; ti++)
  {
    int threads = thread_counts[ti];

    double *partial = calloc(
        (size_t)threads * (size_t)m,
        sizeof(double));

    if (!partial)
    {
      fprintf(stderr, "Ошибка выделения временной памяти.\n");
      return 4;
    }

    double total_time = 0.0;

    for (int rep = 0; rep < repetitions; rep++)
    {
      for (int t = 0; t < threads * m; t++)
        partial[t] = 0.0;

      double start = omp_get_wtime();
      int used_threads = 0;

#pragma omp parallel num_threads(threads) shared(partial, used_threads)
      {
        int tid = omp_get_thread_num();

#pragma omp single
        {
          used_threads = omp_get_num_threads();
        }

        double *local =
            partial + (size_t)tid * (size_t)m;

  
                                             
                                                        
  
#pragma omp for schedule(static)
        for (int jb = 0; jb < n; jb += k)
        {
          int jend = jb + k;

          if (jend > n)
            jend = n;

          for (int i = 0; i < m; i++)
          {
            double sum = 0.0;

            for (int j = jb; j < jend; j++)
              sum += A(i, j) * b[j];

            local[i] += sum;
          }
        }
      }

  
                                     
  
#pragma omp parallel for num_threads(threads) schedule(static)
      for (int i = 0; i < m; i++)
      {
        double sum = 0.0;

        for (int t = 0; t < used_threads; t++)
        {
          sum += partial[(size_t)t * m + i];
        }

        y[i] = sum;
      }

      total_time += omp_get_wtime() - start;
    }

    double error = max_error(reference, y, m);

    if (error > 1e-10)
    {
      fprintf(stderr, "Ошибка column-band: %.3e\n", error);
      free(partial);
      return 5;
    }

    printf("column-band,%d,%.9f,%.12f\n",
           threads,
           total_time / repetitions,
           checksum(y, m));

    free(partial);
  }

    
                
                             

                                                   
                           

                                                  
                                                           
    
  for (int ti = 0; ti < 4; ti++)
  {
    int threads = thread_counts[ti];
    double total_time = 0.0;

    for (int rep = 0; rep < repetitions; rep++)
    {
      double start = omp_get_wtime();

#pragma omp parallel for num_threads(threads) schedule(static)
      for (int ib = 0; ib < m; ib += p)
      {
        int iend = ib + p;

        if (iend > m)
          iend = m;

        for (int i = ib; i < iend; i++)
        {
          double sum = 0.0;

          for (int jb = 0; jb < n; jb += q)
          {
            int jend = jb + q;

            if (jend > n)
              jend = n;

            for (int j = jb; j < jend; j++)
              sum += A(i, j) * b[j];
          }

          y[i] = sum;
        }
      }

      total_time += omp_get_wtime() - start;
    }

    double error = max_error(reference, y, m);

    if (error > 1e-10)
    {
      fprintf(stderr, "Ошибка block-pq: %.3e\n", error);
      return 6;
    }

    printf("block-pq,%d,%.9f,%.12f\n",
           threads,
           total_time / repetitions,
           checksum(y, m));
  }

  printf("\nПроверка корректности завершена.\n");
  printf("Эталонная контрольная сумма: %.12f\n",
         reference_checksum);

  free(a);
  free(b);
  free(reference);
  free(y);

  return 0;
}
