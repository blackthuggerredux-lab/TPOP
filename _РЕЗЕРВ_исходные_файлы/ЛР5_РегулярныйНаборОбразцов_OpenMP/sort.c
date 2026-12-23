
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <omp.h>

#define MAX_THREADS 64
#define MAX_SAMPLES (MAX_THREADS * (MAX_THREADS - 1))

static int cmp_int(const void *pa, const void *pb)
{
   int a = *(const int *)pa;
   int b = *(const int *)pb;
   return (a > b) - (a < b);
}

int main(int argc, char **argv)
{
   long n = argc > 1 ? atol(argv[1]) : 1000000;
   int nt = argc > 2 ? atoi(argv[2]) : 4;

   if (n < 1 || nt < 1 || nt > MAX_THREADS)
   {
      fprintf(stderr, "Usage: %s N THREADS (1..%d)\n",
              argv[0], MAX_THREADS);
      return 2;
   }

   if ((unsigned long)n > (size_t)-1 / sizeof(int))
   {
      fprintf(stderr, "Array is too large\n");
      return 2;
   }

   int *a = malloc((size_t)n * sizeof(int));
   int *tmp = malloc((size_t)n * sizeof(int));
   int *reference = malloc((size_t)n * sizeof(int));

   if (!a || !tmp || !reference)
   {
      fprintf(stderr, "Memory allocation failed\n");
      free(a);
      free(tmp);
      free(reference);
      return 3;
   }

   srand(42);

   for (long i = 0; i < n; i++)
   {
      a[i] = rand();
   }

   memcpy(reference, a, (size_t)n * sizeof(int));

   omp_set_dynamic(0);
   omp_set_num_threads(nt);

   double start_time = omp_get_wtime();

/*
   1. Divide the input array into contiguous segments.
   2. Sort each segment independently.
*/
#pragma omp parallel for schedule(static)
   for (int q = 0; q < nt; q++)
   {
      long lo = n * q / nt;
      long hi = n * (q + 1) / nt;

      qsort(a + lo, (size_t)(hi - lo), sizeof(int), cmp_int);
   }

   /*
      3. Select regular samples from each sorted segment.
   */
   int samples[MAX_SAMPLES];
   int sample_count = 0;

   for (int q = 0; q < nt; q++)
   {
      long lo = n * q / nt;
      long hi = n * (q + 1) / nt;
      long len = hi - lo;

      for (int s = 1; s < nt; s++)
      {
         long index = lo + len * s / nt;

         if (index < hi)
         {
            samples[sample_count++] = a[index];
         }
      }
   }

   /*
      4. Sort samples and select global splitters.
   */
   qsort(samples, (size_t)sample_count,
         sizeof(int), cmp_int);

   int splitters[MAX_THREADS];

   for (int q = 1; q < nt; q++)
   {
      long index = (long)q * sample_count / nt;

      if (index >= sample_count)
      {
         index = sample_count - 1;
      }

      splitters[q - 1] = samples[index];
   }

   /*
      5. Count elements belonging to each bucket.
   */
   long counts[MAX_THREADS] = {0};
   long offsets[MAX_THREADS] = {0};

   for (long i = 0; i < n; i++)
   {
      int bucket = 0;

      while (bucket < nt - 1 &&
             a[i] > splitters[bucket])
      {
         bucket++;
      }

      counts[bucket]++;
   }

   /*
      6. Calculate starting offsets of buckets.
   */
   long total = 0;

   for (int q = 0; q < nt; q++)
   {
      offsets[q] = total;
      total += counts[q];
   }

   /*
      7. Redistribute elements into the temporary array.
      This stage is sequential in this implementation.
   */
   long positions[MAX_THREADS];

   memcpy(positions, offsets, (size_t)nt * sizeof(long));

   for (long i = 0; i < n; i++)
   {
      int bucket = 0;

      while (bucket < nt - 1 &&
             a[i] > splitters[bucket])
      {
         bucket++;
      }

      tmp[positions[bucket]++] = a[i];
   }

/*
   8. Sort buckets in parallel.
   Each thread processes a separate memory region.
*/
#pragma omp parallel for schedule(static)
   for (int q = 0; q < nt; q++)
   {
      qsort(tmp + offsets[q], (size_t)counts[q],
            sizeof(int), cmp_int);
   }

   memcpy(a, tmp, (size_t)n * sizeof(int));

   double elapsed = omp_get_wtime() - start_time;

   /*
      9. Verify monotonic order.
   */
   int sorted = 1;

   for (long i = 1; i < n; i++)
   {
      if (a[i - 1] > a[i])
      {
         sorted = 0;
         break;
      }
   }

   /*
      10. Verify that every original element is preserved.
      Compare against an independently sorted reference array.
   */
   qsort(reference, (size_t)n, sizeof(int), cmp_int);

   int permutation_ok = 1;

   for (long i = 0; i < n; i++)
   {
      if (a[i] != reference[i])
      {
         permutation_ok = 0;
         break;
      }
   }

   printf("n=%ld threads=%d time=%.6f sorted=%s permutation=%s\n",
          n, nt, elapsed,
          sorted ? "YES" : "NO",
          permutation_ok ? "YES" : "NO");

   free(a);
   free(tmp);
   free(reference);

   return (sorted && permutation_ok) ? 0 : 1;
}
