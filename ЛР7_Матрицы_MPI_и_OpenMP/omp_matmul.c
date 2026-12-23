#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <omp.h>
#include <sys/resource.h>

#ifdef __APPLE__
#define RSS_TO_BYTES(x) ((uint64_t)(x))
#else
#define RSS_TO_BYTES(x) ((uint64_t)(x) * 1024ULL)
#endif

#define BLOCK_SIZE 32
#define EPSILON 1e-9

static double value_a(int i, int j)
{
    return (double)(((i * 5 + j * 3) % 19)) / 19.0;
}

static double value_b(int i, int j)
{
    if (i == j)
        return 1.0;

    return (double)(((i * 7 + j * 11) % 17)) / 17.0;
}

static double *allocate_matrix(size_t rows, size_t cols, int zero)
{
    if (rows == 0 || cols == 0 ||
        rows > SIZE_MAX / cols ||
        rows * cols > SIZE_MAX / sizeof(double))
        return NULL;

    if (zero)
        return calloc(rows * cols, sizeof(double));

    return malloc(rows * cols * sizeof(double));
}

static uint64_t peak_memory_bytes(void)
{
    struct rusage usage;

    if (getrusage(RUSAGE_SELF, &usage) != 0)
        return 0;

#ifdef __APPLE__
    return (uint64_t)usage.ru_maxrss;
#else
    return (uint64_t)usage.ru_maxrss * 1024ULL;
#endif
}

static int valid_algorithm(const char *name)
{
    return strcmp(name, "row-band") == 0 ||
           strcmp(name, "blocked") == 0 ||
           strcmp(name, "cache-blocked") == 0 ||
           strcmp(name, "row-access") == 0;
}

int main(int argc, char **argv)
{
    int n = (argc > 1) ? atoi(argv[1]) : 384;
    int threads = (argc > 2) ? atoi(argv[2]) : 4;
    const char *algorithm =
        (argc > 3) ? argv[3] : "row-band";

    if (n < 1 || threads < 1 || !valid_algorithm(algorithm))
    {
        fprintf(stderr,
                "Usage: ./omp_matmul N THREADS "
                "[row-band|blocked|cache-blocked|row-access]\n");
        return 2;
    }

    double *a = allocate_matrix((size_t)n, (size_t)n, 0);
    double *b = allocate_matrix((size_t)n, (size_t)n, 0);
    double *c = allocate_matrix((size_t)n, (size_t)n, 1);
    double *bt = NULL;

    if (strcmp(algorithm, "row-access") == 0)
        bt = allocate_matrix((size_t)n, (size_t)n, 0);

    if (a == NULL || b == NULL || c == NULL ||
        (strcmp(algorithm, "row-access") == 0 && bt == NULL))
    {
        fprintf(stderr, "Memory allocation failed.\n");
        free(a);
        free(b);
        free(c);
        free(bt);
        return 3;
    }

    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            a[(size_t)i * n + j] = value_a(i, j);
            b[(size_t)i * n + j] = value_b(i, j);

            if (bt != NULL)
                bt[(size_t)j * n + i] = value_b(i, j);
        }
    }

    omp_set_dynamic(0);
    omp_set_num_threads(threads);

    double start_time = omp_get_wtime();

    if (strcmp(algorithm, "row-band") == 0)
    {
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i)
        {
            for (int k = 0; k < n; ++k)
            {
                double x = a[(size_t)i * n + k];

                for (int j = 0; j < n; ++j)
                    c[(size_t)i * n + j] +=
                        x * b[(size_t)k * n + j];
            }
        }
    }
    else if (strcmp(algorithm, "blocked") == 0)
    {
#pragma omp parallel for schedule(static)
        for (int ii = 0; ii < n; ii += BLOCK_SIZE)
        {
            int i_end = ii + BLOCK_SIZE;
            if (i_end > n)
                i_end = n;

            for (int jj = 0; jj < n; jj += BLOCK_SIZE)
            {
                int j_end = jj + BLOCK_SIZE;
                if (j_end > n)
                    j_end = n;

                for (int kk = 0; kk < n; kk += BLOCK_SIZE)
                {
                    int k_end = kk + BLOCK_SIZE;
                    if (k_end > n)
                        k_end = n;

                    for (int i = ii; i < i_end; ++i)
                    {
                        for (int j = jj; j < j_end; ++j)
                        {
                            double sum = c[(size_t)i * n + j];

                            for (int k = kk; k < k_end; ++k)
                                sum += a[(size_t)i * n + k] *
                                       b[(size_t)k * n + j];

                            c[(size_t)i * n + j] = sum;
                        }
                    }
                }
            }
        }
    }
    else if (strcmp(algorithm, "cache-blocked") == 0)
    {
#pragma omp parallel for schedule(static)
        for (int ii = 0; ii < n; ii += BLOCK_SIZE)
        {
            int i_end = ii + BLOCK_SIZE;
            if (i_end > n)
                i_end = n;

            for (int kk = 0; kk < n; kk += BLOCK_SIZE)
            {
                int k_end = kk + BLOCK_SIZE;
                if (k_end > n)
                    k_end = n;

                for (int jj = 0; jj < n; jj += BLOCK_SIZE)
                {
                    int j_end = jj + BLOCK_SIZE;
                    if (j_end > n)
                        j_end = n;

                    for (int i = ii; i < i_end; ++i)
                    {
                        for (int k = kk; k < k_end; ++k)
                        {
                            double x = a[(size_t)i * n + k];

                            for (int j = jj; j < j_end; ++j)
                                c[(size_t)i * n + j] +=
                                    x * b[(size_t)k * n + j];
                        }
                    }
                }
            }
        }
    }
    else
    {
#pragma omp parallel for schedule(static)
        for (int i = 0; i < n; ++i)
        {
            for (int j = 0; j < n; ++j)
            {
                double sum = 0.0;

                for (int k = 0; k < n; ++k)
                    sum += a[(size_t)i * n + k] *
                           bt[(size_t)j * n + k];

                c[(size_t)i * n + j] = sum;
            }
        }
    }

    double elapsed = omp_get_wtime() - start_time;

    double checksum = 0.0;

    for (size_t i = 0; i < (size_t)n * n; ++i)
        checksum += c[i];

    double max_error = 0.0;

                                                             
    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            double expected = 0.0;

            for (int k = 0; k < n; ++k)
                expected += value_a(i, k) * value_b(k, j);

            double error =
                fabs(c[(size_t)i * n + j] - expected);

            if (error > max_error)
                max_error = error;
        }
    }

    uint64_t memory = peak_memory_bytes();
    int valid = (max_error <= EPSILON);

    printf("RESULT,%s,%d,%d,%.9f,%.15f,%.12e,%s,%llu\n",
           algorithm,
           threads,
           n,
           elapsed,
           checksum,
           max_error,
           valid ? "YES" : "NO",
           (unsigned long long)memory);

    free(a);
    free(b);
    free(c);
    free(bt);

    return valid ? 0 : 4;
}