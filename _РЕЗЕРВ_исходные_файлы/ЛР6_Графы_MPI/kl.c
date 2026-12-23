
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <stdint.h>

/*
 * Parallel Kernighan-Lin graph partitioning using MPI.
 *
 * The graph is undirected and weighted.
 * The initial partition contains two equal-sized parts.
 *
 * MPI parallelizes:
 * 1. D-value calculation;
 * 2. search for the best pair of vertices;
 * 3. calculation of the final cut.
 */

static int edge_weight(int i, int j)
{
    if (i == j)
        return 0;

    uint64_t x = (uint64_t)(i < j ? i : j);
    uint64_t y = (uint64_t)(i < j ? j : i);

    return 1 + (int)((x * 31u + y * 17u + x * y * 3u) % 20u);
}

/* Calculate the graph cut in parallel. */
static long long parallel_cut(const int *part, int n,
                              int rank, int size)
{
    long long local_cut = 0;

    for (int i = rank; i < n; i += size)
    {
        for (int j = i + 1; j < n; j++)
        {
            if (part[i] != part[j])
                local_cut += edge_weight(i, j);
        }
    }

    long long global_cut = 0;

    MPI_Allreduce(&local_cut, &global_cut, 1,
                  MPI_LONG_LONG_INT, MPI_SUM,
                  MPI_COMM_WORLD);

    return global_cut;
}

/*
 * Compute D[v] = external_cost(v) - internal_cost(v).
 * Each process computes a disjoint subset of vertices.
 */
static void calculate_d_values(const int *part, int n,
                               int *D, int rank, int size)
{
    int *local_D = calloc((size_t)n, sizeof(int));

    if (!local_D)
    {
        fprintf(stderr, "Rank %d: D allocation failed\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 3);
    }

    for (int i = rank; i < n; i += size)
    {
        int external = 0;
        int internal = 0;

        for (int j = 0; j < n; j++)
        {
            if (i == j)
                continue;

            int w = edge_weight(i, j);

            if (part[i] != part[j])
                external += w;
            else
                internal += w;
        }

        local_D[i] = external - internal;
    }

    MPI_Allreduce(local_D, D, n, MPI_INT,
                  MPI_SUM, MPI_COMM_WORLD);

    free(local_D);
}

/*
 * Search for the best unlocked pair (a,b), where:
 * a belongs to partition 0;
 * b belongs to partition 1.
 *
 * Pair gain:
 * G(a,b) = D[a] + D[b] - 2*w(a,b).
 *
 * Ties are resolved by choosing the smallest encoded pair.
 */
static int find_best_pair(const int *part, const int *D,
                          const int *locked, int n,
                          int rank, int size,
                          int *best_a, int *best_b)
{
    int local_best_gain = INT_MIN;

    for (int a = rank; a < n; a += size)
    {
        if (part[a] != 0 || locked[a])
            continue;

        for (int b = 0; b < n; b++)
        {
            if (part[b] != 1 || locked[b])
                continue;

            int gain = D[a] + D[b] -
                       2 * edge_weight(a, b);

            if (gain > local_best_gain)
                local_best_gain = gain;
        }
    }

    int global_best_gain = INT_MIN;

    MPI_Allreduce(&local_best_gain, &global_best_gain, 1,
                  MPI_INT, MPI_MAX, MPI_COMM_WORLD);

    if (global_best_gain == INT_MIN)
        return 0;

    long long local_code = LLONG_MAX;

    for (int a = rank; a < n; a += size)
    {
        if (part[a] != 0 || locked[a])
            continue;

        for (int b = 0; b < n; b++)
        {
            if (part[b] != 1 || locked[b])
                continue;

            int gain = D[a] + D[b] -
                       2 * edge_weight(a, b);

            if (gain == global_best_gain)
            {
                long long code = (long long)a * n + b;

                if (code < local_code)
                    local_code = code;
            }
        }
    }

    long long global_code = LLONG_MAX;

    MPI_Allreduce(&local_code, &global_code, 1,
                  MPI_LONG_LONG_INT, MPI_MIN,
                  MPI_COMM_WORLD);

    if (global_code == LLONG_MAX)
        return 0;

    *best_a = (int)(global_code / n);
    *best_b = (int)(global_code % n);

    return global_best_gain;
}

/*
 * Update D values after a hypothetical exchange of a in A
 * with b in B. Locked vertices are not updated.
 *
 * Each process updates a disjoint subset of vertices.
 */
static void update_d_values(const int *part, const int *locked,
                            const int *D, int *new_D,
                            int n, int a, int b,
                            int rank, int size)
{
    int *local_D = calloc((size_t)n, sizeof(int));

    if (!local_D)
    {
        fprintf(stderr, "Rank %d: update allocation failed\n", rank);
        MPI_Abort(MPI_COMM_WORLD, 3);
    }

    for (int i = rank; i < n; i += size)
    {
        if (locked[i])
        {
            local_D[i] = 0;
            continue;
        }

        if (part[i] == 0)
        {
            local_D[i] = D[i] + 2 * edge_weight(i, a) - 2 * edge_weight(i, b);
        }
        else
        {
            local_D[i] = D[i] + 2 * edge_weight(i, b) - 2 * edge_weight(i, a);
        }
    }

    MPI_Allreduce(local_D, new_D, n, MPI_INT,
                  MPI_SUM, MPI_COMM_WORLD);

    free(local_D);

    /*
     * Locked vertices retain their previous D values.
     * Their values are irrelevant for the remaining pair search.
     */
    for (int i = 0; i < n; i++)
    {
        if (locked[i])
            new_D[i] = D[i];
    }
}

/* One complete Kernighan-Lin pass. */
static int kl_pass(int *part, int n, int rank, int size)
{
    int *D = malloc((size_t)n * sizeof(int));
    int *new_D = malloc((size_t)n * sizeof(int));
    int *locked = calloc((size_t)n, sizeof(int));

    int max_pairs = n / 2;

    int *pair_A = malloc((size_t)max_pairs * sizeof(int));
    int *pair_B = malloc((size_t)max_pairs * sizeof(int));
    int *gains = malloc((size_t)max_pairs * sizeof(int));

    if (!D || !new_D || !locked ||
        !pair_A || !pair_B || !gains)
    {
        fprintf(stderr, "Rank %d: allocation failed in KL pass\n",
                rank);
        MPI_Abort(MPI_COMM_WORLD, 3);
    }

    calculate_d_values(part, n, D, rank, size);

    int pair_count = 0;

    for (int step = 0; step < max_pairs; step++)
    {
        int a = -1;
        int b = -1;

        int gain = find_best_pair(part, D, locked, n,
                                  rank, size, &a, &b);

        if (a < 0 || b < 0)
            break;

        pair_A[pair_count] = a;
        pair_B[pair_count] = b;
        gains[pair_count] = gain;

        locked[a] = 1;
        locked[b] = 1;

        pair_count++;

        update_d_values(part, locked, D, new_D,
                        n, a, b, rank, size);

        int *tmp = D;
        D = new_D;
        new_D = tmp;
    }

    /*
     * Find the prefix of exchanges with maximum positive
     * cumulative gain.
     */
    long long cumulative_gain = 0;
    long long best_gain = 0;
    int best_prefix = -1;

    for (int i = 0; i < pair_count; i++)
    {
        cumulative_gain += gains[i];

        if (cumulative_gain > best_gain)
        {
            best_gain = cumulative_gain;
            best_prefix = i;
        }
    }

    /*
     * All processes have the same pair sequence and therefore
     * apply exactly the same best prefix.
     */
    if (best_prefix >= 0)
    {
        for (int i = 0; i <= best_prefix; i++)
        {
            int a = pair_A[i];
            int b = pair_B[i];

            part[a] = 1;
            part[b] = 0;
        }
    }

    free(D);
    free(new_D);
    free(locked);
    free(pair_A);
    free(pair_B);
    free(gains);

    return best_prefix >= 0;
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int n = (argc > 1) ? atoi(argv[1]) : 80;
    int max_passes = (argc > 2) ? atoi(argv[2]) : 20;

    if (n < 4 || n % 2 != 0 || n > 2000 ||
        max_passes < 1 || max_passes > 100)
    {
        if (rank == 0)
        {
            fprintf(stderr,
                    "Usage: %s N [MAX_PASSES]\n"
                    "N must be even and between 4 and 2000.\n",
                    argv[0]);
        }

        MPI_Finalize();
        return 2;
    }

    int *part = malloc((size_t)n * sizeof(int));

    if (!part)
    {
        fprintf(stderr, "Rank %d: partition allocation failed\n",
                rank);
        MPI_Abort(MPI_COMM_WORLD, 3);
    }

    /*
     * Deterministic balanced initial partition.
     */
    for (int i = 0; i < n; i++)
        part[i] = (i < n / 2) ? 0 : 1;

    MPI_Barrier(MPI_COMM_WORLD);

    double start = MPI_Wtime();

    long long initial_cut = parallel_cut(part, n, rank, size);

    int passes = 0;

    for (int p = 0; p < max_passes; p++)
    {
        int changed = kl_pass(part, n, rank, size);

        if (!changed)
            break;

        passes++;
    }

    long long final_cut = parallel_cut(part, n, rank, size);

    double elapsed = MPI_Wtime() - start;

    int local_A = 0;
    int local_B = 0;

    for (int i = rank; i < n; i += size)
    {
        if (part[i] == 0)
            local_A++;
        else
            local_B++;
    }

    int count_A = 0;
    int count_B = 0;

    MPI_Allreduce(&local_A, &count_A, 1,
                  MPI_INT, MPI_SUM, MPI_COMM_WORLD);

    MPI_Allreduce(&local_B, &count_B, 1,
                  MPI_INT, MPI_SUM, MPI_COMM_WORLD);

    int valid = (count_A == n / 2 &&
                 count_B == n / 2 &&
                 final_cut <= initial_cut);

    int global_valid = 0;

    MPI_Allreduce(&valid, &global_valid, 1,
                  MPI_INT, MPI_MIN, MPI_COMM_WORLD);

    if (rank == 0)
    {
        printf("KL MPI n=%d processes=%d "
               "initial_cut=%lld final_cut=%lld "
               "passes=%d A=%d B=%d "
               "time=%.6f valid=%s\n",
               n, size, initial_cut, final_cut,
               passes, count_A, count_B,
               elapsed, global_valid ? "YES" : "NO");
    }

    free(part);

    MPI_Finalize();

    return global_valid ? 0 : 1;
}
