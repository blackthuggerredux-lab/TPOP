#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#include <stdint.h>

#define BLOCK_SIZE 32

static void initialize_matrix(double *A, double *B, int n)
{
   for (int i = 0; i < n; i++)
   {
      for (int j = 0; j < n; j++)
      {
         A[(size_t)i * n + j] =
             (double)(((i * 5 + j * 3) % 19)) / 19.0;

         B[(size_t)i * n + j] =
             (i == j)
                 ? 1.0
                 : (double)(((i * 7 + j * 11) % 17)) / 17.0;
      }
   }
}

static void multiply_reference(
    const double *A,
    const double *B,
    double *C,
    int n)
{
   for (int i = 0; i < n; i++)
   {
      for (int j = 0; j < n; j++)
      {
         double sum = 0.0;

         for (int k = 0; k < n; k++)
         {
            sum += A[(size_t)i * n + k] *
                   B[(size_t)k * n + j];
         }

         C[(size_t)i * n + j] = sum;
      }
   }
}

                                                               
static void multiply_row_band(
    const double *A,
    const double *B,
    double *C,
    int n)
{
#pragma omp parallel for schedule(static)
   for (int i = 0; i < n; i++)
   {
      for (int j = 0; j < n; j++)
      {
         double sum = 0.0;

         for (int k = 0; k < n; k++)
         {
            sum += A[(size_t)i * n + k] *
                   B[(size_t)k * n + j];
         }

         C[(size_t)i * n + j] = sum;
      }
   }
}

                                                               
static void multiply_blocked(
    const double *A,
    const double *B,
    double *C,
    int n)
{
   const int bs = BLOCK_SIZE;

#pragma omp parallel for collapse(2) schedule(static)
   for (int ii = 0; ii < n; ii += bs)
   {
      for (int jj = 0; jj < n; jj += bs)
      {
         int i_end = (ii + bs < n) ? ii + bs : n;
         int j_end = (jj + bs < n) ? jj + bs : n;

         for (int i = ii; i < i_end; i++)
         {
            for (int j = jj; j < j_end; j++)
            {
               double sum = 0.0;

               for (int k = 0; k < n; k++)
               {
                  sum += A[(size_t)i * n + k] *
                         B[(size_t)k * n + j];
               }

               C[(size_t)i * n + j] = sum;
            }
         }
      }
   }
}

  
                            
                            
                                                         
                                  
   
static void multiply_cache_blocked(
    const double *A,
    const double *B,
    double *C,
    int n)
{
   const int bs = BLOCK_SIZE;

#pragma omp parallel for collapse(2) schedule(static)
   for (int ii = 0; ii < n; ii += bs)
   {
      for (int jj = 0; jj < n; jj += bs)
      {
         int i_end = (ii + bs < n) ? ii + bs : n;
         int j_end = (jj + bs < n) ? jj + bs : n;

         for (int i = ii; i < i_end; i++)
         {
            for (int j = jj; j < j_end; j++)
            {
               C[(size_t)i * n + j] = 0.0;
            }
         }

         for (int kk = 0; kk < n; kk += bs)
         {
            int k_end = (kk + bs < n) ? kk + bs : n;

            for (int i = ii; i < i_end; i++)
            {
               for (int k = kk; k < k_end; k++)
               {
                  double a = A[(size_t)i * n + k];

                  for (int j = jj; j < j_end; j++)
                  {
                     C[(size_t)i * n + j] +=
                         a * B[(size_t)k * n + j];
                  }
               }
            }
         }
      }
   }
}

  
                         
                                      
                                                 
   
static void multiply_row_access(
    const double *A,
    const double *B,
    double *C,
    double *BT,
    int n)
{
#pragma omp parallel for schedule(static)
   for (int i = 0; i < n; i++)
   {
      for (int j = 0; j < n; j++)
      {
         BT[(size_t)j * n + i] = B[(size_t)i * n + j];
      }
   }

#pragma omp parallel for schedule(static)
   for (int i = 0; i < n; i++)
   {
      for (int j = 0; j < n; j++)
      {
         double sum = 0.0;

         const double *rowA = &A[(size_t)i * n];
         const double *rowBT = &BT[(size_t)j * n];

         for (int k = 0; k < n; k++)
         {
            sum += rowA[k] * rowBT[k];
         }

         C[(size_t)i * n + j] = sum;
      }
   }
}

static double calculate_checksum(const double *C, size_t count)
{
   double sum = 0.0;

   for (size_t i = 0; i < count; i++)
   {
      sum += C[i];
   }

   return sum;
}

static double calculate_max_error(
    const double *actual,
    const double *reference,
    size_t count)
{
   double max_error = 0.0;

   for (size_t i = 0; i < count; i++)
   {
      double error = fabs(actual[i] - reference[i]);

      if (error > max_error)
      {
         max_error = error;
      }
   }

   return max_error;
}

int main(int argc, char **argv)
{
   if (argc != 4)
   {
      fprintf(stderr,
              "Usage: %s <algorithm> <threads> <matrix_size>\n",
              argv[0]);
      return 1;
   }

   const char *algorithm = argv[1];
   int threads = atoi(argv[2]);
   int n = atoi(argv[3]);

   if (threads < 1 || n < 1)
   {
      fprintf(stderr, "Error: threads and matrix_size must be positive.\n");
      return 1;
   }

   int algorithm_id = -1;

   if (strcmp(algorithm, "row-band") == 0)
   {
      algorithm_id = 0;
   }
   else if (strcmp(algorithm, "blocked") == 0)
   {
      algorithm_id = 1;
   }
   else if (strcmp(algorithm, "cache-blocked") == 0)
   {
      algorithm_id = 2;
   }
   else if (strcmp(algorithm, "row-access") == 0)
   {
      algorithm_id = 3;
   }
   else
   {
      fprintf(stderr, "Unknown algorithm: %s\n", algorithm);
      return 1;
   }

   omp_set_dynamic(0);
   omp_set_num_threads(threads);

   size_t count = (size_t)n * (size_t)n;

   if (count > SIZE_MAX / sizeof(double))
   {
      fprintf(stderr, "Matrix is too large.\n");
      return 1;
   }

   double *A = malloc(count * sizeof(double));
   double *B = malloc(count * sizeof(double));
   double *C = malloc(count * sizeof(double));
   double *R = malloc(count * sizeof(double));
   double *BT = NULL;

   if (algorithm_id == 3)
   {
      BT = malloc(count * sizeof(double));
   }

   if (!A || !B || !C || !R ||
       (algorithm_id == 3 && !BT))
   {
      fprintf(stderr, "Memory allocation failed.\n");
      free(A);
      free(B);
      free(C);
      free(R);
      free(BT);
      return 1;
   }

   initialize_matrix(A, B, n);

                                             
   multiply_reference(A, B, R, n);

   double start = omp_get_wtime();

   switch (algorithm_id)
   {
   case 0:
      multiply_row_band(A, B, C, n);
      break;

   case 1:
      multiply_blocked(A, B, C, n);
      break;

   case 2:
      multiply_cache_blocked(A, B, C, n);
      break;

   case 3:
      multiply_row_access(A, B, C, BT, n);
      break;
   }

   double elapsed = omp_get_wtime() - start;

   double max_error = calculate_max_error(C, R, count);
   double checksum = calculate_checksum(C, count);

   int valid = (max_error <= 1e-9);

   printf("RESULT,%s,%d,%d,%.9f,%.12f,%.12e,%s\n",
          algorithm,
          threads,
          n,
          elapsed,
          checksum,
          max_error,
          valid ? "YES" : "NO");

   free(A);
   free(B);
   free(C);
   free(R);
   free(BT);

   return valid ? 0 : 2;
}