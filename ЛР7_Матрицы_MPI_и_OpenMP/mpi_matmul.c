#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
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

    size_t count = rows * cols;

    if (zero)
        return calloc(count, sizeof(double));

    return malloc(count * sizeof(double));
}

static uint64_t peak_memory_bytes(void)
{
    struct rusage usage;

    if (getrusage(RUSAGE_SELF, &usage) != 0)
        return 0;

    return RSS_TO_BYTES(usage.ru_maxrss);
}

                                                    
static void multiply_row_band(
    const double *a, const double *b, double *c,
    int local_rows, int n)
{
    for (int i = 0; i < local_rows; ++i)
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

                                                  
static void multiply_blocked(
    const double *a, const double *b, double *c,
    int local_rows, int n)
{
    for (int ii = 0; ii < local_rows; ii += BLOCK_SIZE)
    {
        int i_end = ii + BLOCK_SIZE;
        if (i_end > local_rows)
            i_end = local_rows;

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

                                                      
static void multiply_cache_blocked(
    const double *a, const double *b, double *c,
    int local_rows, int n)
{
    for (int ii = 0; ii < local_rows; ii += BLOCK_SIZE)
    {
        int i_end = ii + BLOCK_SIZE;
        if (i_end > local_rows)
            i_end = local_rows;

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

                                                          
static void multiply_row_access(
    const double *a, const double *bt, double *c,
    int local_rows, int n)
{
    for (int i = 0; i < local_rows; ++i)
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

static int valid_algorithm(const char *name)
{
    return strcmp(name, "row-band") == 0 ||
           strcmp(name, "blocked") == 0 ||
           strcmp(name, "cache-blocked") == 0 ||
           strcmp(name, "row-access") == 0;
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);

    int rank, processes;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &processes);

    int n = (argc > 1) ? atoi(argv[1]) : 384;
    const char *algorithm =
        (argc > 2) ? argv[2] : "row-band";

    int args_ok = (n > 0 && valid_algorithm(algorithm));
    int all_args_ok = 0;

    MPI_Allreduce(&args_ok, &all_args_ok, 1, MPI_INT,
                  MPI_MIN, MPI_COMM_WORLD);

    if (!all_args_ok)
    {
        if (rank == 0)
        {
            fprintf(stderr,
                    "Usage: mpirun -np P ./mpi_matmul N "
                    "[row-band|blocked|cache-blocked|row-access]\n");
        }
        MPI_Finalize();
        return 2;
    }

    int base_rows = n / processes;
    int extra_rows = n % processes;

    int local_rows =
        base_rows + (rank < extra_rows ? 1 : 0);

    int start_row =
        rank * base_rows +
        (rank < extra_rows ? rank : extra_rows);

    double *a = allocate_matrix((size_t)local_rows, (size_t)n, 0);
    double *b = allocate_matrix((size_t)n, (size_t)n, 0);
    double *c = allocate_matrix((size_t)local_rows, (size_t)n, 1);
    double *bt = NULL;

    int allocation_ok = (a != NULL && b != NULL && c != NULL);

    if (strcmp(algorithm, "row-access") == 0)
    {
        bt = allocate_matrix((size_t)n, (size_t)n, 0);
        if (bt == NULL)
            allocation_ok = 0;
    }

    int all_allocations_ok = 0;

    MPI_Allreduce(&allocation_ok, &all_allocations_ok, 1,
                  MPI_INT, MPI_MIN, MPI_COMM_WORLD);

    if (!all_allocations_ok)
    {
        if (rank == 0)
            fprintf(stderr, "Memory allocation failed.\n");

        free(a);
        free(b);
        free(c);
        free(bt);
        MPI_Finalize();
        return 3;
    }

    for (int i = 0; i < n; ++i)
    {
        for (int j = 0; j < n; ++j)
        {
            b[(size_t)i * n + j] = value_b(i, j);

            if (bt != NULL)
                bt[(size_t)j * n + i] = value_b(i, j);
        }
    }

    for (int i = 0; i < local_rows; ++i)
    {
        for (int j = 0; j < n; ++j)
            a[(size_t)i * n + j] = value_a(start_row + i, j);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    double start_time = MPI_Wtime();

    if (strcmp(algorithm, "row-band") == 0)
    {
        multiply_row_band(a, b, c, local_rows, n);
    }
    else if (strcmp(algorithm, "blocked") == 0)
    {
        multiply_blocked(a, b, c, local_rows, n);
    }
    else if (strcmp(algorithm, "cache-blocked") == 0)
    {
        multiply_cache_blocked(a, b, c, local_rows, n);
    }
    else
    {
        multiply_row_access(a, bt, c, local_rows, n);
    }

    double local_time = MPI_Wtime() - start_time;
    double max_time = 0.0;

    MPI_Reduce(&local_time, &max_time, 1, MPI_DOUBLE,
               MPI_MAX, 0, MPI_COMM_WORLD);

    double local_checksum = 0.0;

    for (size_t i = 0; i < (size_t)local_rows * n; ++i)
        local_checksum += c[i];

    double checksum = 0.0;

    MPI_Reduce(&local_checksum, &checksum, 1, MPI_DOUBLE,
               MPI_SUM, 0, MPI_COMM_WORLD);

    double local_error = 0.0;

                                                                    
    for (int i = 0; i < local_rows; ++i)
    {
        int global_i = start_row + i;

        for (int j = 0; j < n; ++j)
        {
            double expected = 0.0;

            for (int k = 0; k < n; ++k)
                expected += value_a(global_i, k) * value_b(k, j);

            double actual = c[(size_t)i * n + j];
            double error = fabs(actual - expected);

            if (error > local_error)
                local_error = error;
        }
    }

    double max_error = 0.0;

    MPI_Allreduce(&local_error, &max_error, 1, MPI_DOUBLE,
                  MPI_MAX, MPI_COMM_WORLD);

    uint64_t local_memory = peak_memory_bytes();
    uint64_t total_memory = 0;

    MPI_Reduce(&local_memory, &total_memory, 1, MPI_UINT64_T,
               MPI_SUM, 0, MPI_COMM_WORLD);

    int valid = (max_error <= EPSILON);

    if (rank == 0)
    {
        printf("RESULT,%s,%d,%d,%.9f,%.15f,%.12e,%s,%llu\n",
               algorithm,
               processes,
               n,
               max_time,
               checksum,
               max_error,
               valid ? "YES" : "NO",
               (unsigned long long)total_memory);
        fflush(stdout);
    }

    free(a);
    free(b);
    free(c);
    free(bt);

    MPI_Finalize();
    return valid ? 0 : 4;
}