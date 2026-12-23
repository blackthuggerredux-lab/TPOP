
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <limits.h>
#include <stdint.h>

#define INF (LLONG_MAX / 4)

/* Symmetric weight function: the graph is undirected. */
static int weight(int i, int j)
{
    if (i == j)
        return 0;

    uint64_t x = (uint64_t)(i < j ? i : j);
    uint64_t y = (uint64_t)(i < j ? j : i);

    return 1 + (int)((x * 37u + y * 19u + x * y * 7u) % 100u);
}

/* Independent sequential Prim implementation for verification. */
static long long serial_prim(int n)
{
    long long *best = malloc((size_t)n * sizeof(long long));
    int *used = calloc((size_t)n, sizeof(int));

    if (!best || !used)
    {
        free(best);
        free(used);
        return -1;
    }

    for (int i = 0; i < n; i++)
        best[i] = INF;

    best[0] = 0;
    long long total = 0;

    for (int step = 0; step < n; step++)
    {
        int v = -1;

        for (int i = 0; i < n; i++)
        {
            if (!used[i] &&
                (v == -1 || best[i] < best[v]))
            {
                v = i;
            }
        }

        if (v == -1 || best[v] == INF)
        {
            total = -1;
            break;
        }

        used[v] = 1;
        total += best[v];

        for (int u = 0; u < n; u++)
        {
            if (!used[u])
            {
                int w = weight(v, u);
                if (w < best[u])
                    best[u] = w;
            }
        }
    }

    free(best);
    free(used);
    return total;
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    int n = (argc > 1) ? atoi(argv[1]) : 160;

    if (n < 2 || n > 100000)
    {
        if (rank == 0)
            fprintf(stderr, "Usage: %s N (2 <= N <= 100000)\n", argv[0]);

        MPI_Finalize();
        return 2;
    }

    long long *best = malloc((size_t)n * sizeof(long long));
    int *parent = malloc((size_t)n * sizeof(int));
    int *used = calloc((size_t)n, sizeof(int));

    if (!best || !parent || !used)
    {
        fprintf(stderr, "Rank %d: memory allocation failed\n", rank);
        free(best);
        free(parent);
        free(used);
        MPI_Abort(MPI_COMM_WORLD, 3);
    }

    for (int i = 0; i < n; i++)
    {
        best[i] = INF;
        parent[i] = -1;
    }

    best[0] = 0;

    long long total = 0;
    int connected = 1;

    MPI_Barrier(MPI_COMM_WORLD);
    double start = MPI_Wtime();

    for (int step = 0; step < n; step++)
    {
        /*
         * Each process searches its own subset of vertices.
         */
        long long local_min = INF;

        for (int v = rank; v < n; v += size)
        {
            if (!used[v] && best[v] < local_min)
                local_min = best[v];
        }

        /*
         * First determine the global minimum key.
         */
        long long global_min = INF;

        MPI_Allreduce(&local_min, &global_min, 1,
                      MPI_LONG_LONG_INT, MPI_MIN,
                      MPI_COMM_WORLD);

        if (global_min == INF)
        {
            connected = 0;
            break;
        }

        /*
         * Then determine the smallest vertex index having
         * that key. Two reductions avoid an invalid MPI pair type.
         */
        int local_vertex = INT_MAX;

        for (int v = rank; v < n; v += size)
        {
            if (!used[v] && best[v] == global_min &&
                v < local_vertex)
            {
                local_vertex = v;
            }
        }

        int v = INT_MAX;

        MPI_Allreduce(&local_vertex, &v, 1,
                      MPI_INT, MPI_MIN, MPI_COMM_WORLD);

        if (v == INT_MAX)
        {
            connected = 0;
            break;
        }

        /*
         * Every process has identical arrays, so every process
         * performs the same deterministic update.
         */
        used[v] = 1;
        total += best[v];

        for (int u = 0; u < n; u++)
        {
            if (!used[u])
            {
                int w = weight(v, u);

                if ((long long)w < best[u])
                {
                    best[u] = w;
                    parent[u] = v;
                }
            }
        }
    }

    double elapsed = MPI_Wtime() - start;

    int edge_count = 0;
    int tree_valid = connected;

    for (int i = 1; i < n; i++)
    {
        if (parent[i] >= 0 && parent[i] < n)
            edge_count++;
        else
            tree_valid = 0;
    }

    /*
     * Check that every parent edge exists and that the sum of
     * the selected parent-edge weights equals the accumulated cost.
     */
    long long parent_cost = 0;

    for (int i = 1; i < n; i++)
    {
        if (parent[i] >= 0 && parent[i] < n)
            parent_cost += weight(i, parent[i]);
    }

    long long reference = -1;

    if (rank == 0)
        reference = serial_prim(n);

    MPI_Bcast(&reference, 1, MPI_LONG_LONG_INT,
              0, MPI_COMM_WORLD);

    if (rank == 0)
    {
        int valid = tree_valid &&
                    edge_count == n - 1 &&
                    parent_cost == total &&
                    total == reference;

        printf("Prim MPI n=%d processes=%d "
               "mst_cost=%lld reference=%lld "
               "edges=%d time=%.6f valid=%s\n",
               n, size, total, reference,
               edge_count, elapsed,
               valid ? "YES" : "NO");
    }

    free(best);
    free(parent);
    free(used);

    MPI_Finalize();
    return 0;
}
