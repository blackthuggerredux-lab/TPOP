#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdint.h>
#include <omp.h>

#define TOLERANCE 1.0e-10

typedef struct
{
    double matvec_time;
    double dot_time;
    double update_time;
} Profile;

static double dot_seq(const double *x, const double *y, int n)
{
    double sum = 0.0;

    for (int i = 0; i < n; i++)
    {
        sum += x[i] * y[i];
    }

    return sum;
}

static double dot_omp(const double *x, const double *y, int n)
{
    double sum = 0.0;

#pragma omp parallel for reduction(+ : sum) schedule(static)
    for (int i = 0; i < n; i++)
    {
        sum += x[i] * y[i];
    }

    return sum;
}

static void matvec_seq(
    const double *A,
    const double *x,
    double *y,
    int n)
{
    for (int i = 0; i < n; i++)
    {
        double sum = 0.0;

        for (int j = 0; j < n; j++)
        {
            sum += A[(size_t)i * n + j] * x[j];
        }

        y[i] = sum;
    }
}

static void matvec_omp(
    const double *A,
    const double *x,
    double *y,
    int n)
{
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++)
    {
        double sum = 0.0;

        for (int j = 0; j < n; j++)
        {
            sum += A[(size_t)i * n + j] * x[j];
        }

        y[i] = sum;
    }
}

static void update_seq(
    double *x,
    double *r,
    const double *p,
    const double *Ap,
    int n,
    double alpha)
{
    for (int i = 0; i < n; i++)
    {
        x[i] += alpha * p[i];
        r[i] -= alpha * Ap[i];
    }
}

static void update_omp(
    double *x,
    double *r,
    const double *p,
    const double *Ap,
    int n,
    double alpha)
{
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++)
    {
        x[i] += alpha * p[i];
        r[i] -= alpha * Ap[i];
    }
}

static void direction_seq(
    double *p,
    const double *r,
    int n,
    double beta)
{
    for (int i = 0; i < n; i++)
    {
        p[i] = r[i] + beta * p[i];
    }
}

static void direction_omp(
    double *p,
    const double *r,
    int n,
    double beta)
{
#pragma omp parallel for schedule(static)
    for (int i = 0; i < n; i++)
    {
        p[i] = r[i] + beta * p[i];
    }
}

/*
 * Матрица:
 *  2 -1  0  0 ...
 * -1  2 -1  0 ...
 *  0 -1  2 -1 ...
 * ...
 *
 * Она симметричная и положительно определённая.
 * Правая часть b[i] = 1.
 *
 * Точное решение:
 * x[i] = (i + 1) * (n - i) / 2.
 */
static void initialize_system(
    double *A,
    double *b,
    int n)
{
    for (int i = 0; i < n; i++)
    {
        A[(size_t)i * n + i] = 2.0;

        if (i > 0)
        {
            A[(size_t)i * n + (i - 1)] = -1.0;
        }

        if (i < n - 1)
        {
            A[(size_t)i * n + (i + 1)] = -1.0;
        }

        b[i] = 1.0;
    }
}

static double calculate_max_error(
    const double *x,
    int n)
{
    double max_error = 0.0;

    for (int i = 0; i < n; i++)
    {
        double exact =
            ((double)(i + 1) * (double)(n - i)) / 2.0;

        double error = fabs(x[i] - exact);

        if (error > max_error)
        {
            max_error = error;
        }
    }

    return max_error;
}

static int solve_cg(
    const double *A,
    const double *b,
    double *x,
    double *r,
    double *p,
    double *Ap,
    int n,
    int max_iterations,
    int use_openmp,
    int *iterations,
    double *residual,
    Profile *profile)
{
    for (int i = 0; i < n; i++)
    {
        x[i] = 0.0;
        r[i] = b[i];
        p[i] = r[i];
    }

    double start = omp_get_wtime();

    double rr;

    double t0 = omp_get_wtime();

    if (use_openmp)
    {
        rr = dot_omp(r, r, n);
    }
    else
    {
        rr = dot_seq(r, r, n);
    }

    profile->dot_time += omp_get_wtime() - t0;

    double initial_norm = sqrt(rr);
    double target_norm = TOLERANCE * initial_norm;

    int it = 0;

    for (; it < max_iterations && sqrt(rr) > target_norm; it++)
    {
        t0 = omp_get_wtime();

        if (use_openmp)
        {
            matvec_omp(A, p, Ap, n);
        }
        else
        {
            matvec_seq(A, p, Ap, n);
        }

        profile->matvec_time += omp_get_wtime() - t0;

        double denominator;

        t0 = omp_get_wtime();

        if (use_openmp)
        {
            denominator = dot_omp(p, Ap, n);
        }
        else
        {
            denominator = dot_seq(p, Ap, n);
        }

        profile->dot_time += omp_get_wtime() - t0;

        if (denominator <= 0.0 || !isfinite(denominator))
        {
            fprintf(stderr, "Ошибка: матрица не является SPD или возникла численная проблема.\n");
            return 0;
        }

        double alpha = rr / denominator;

        t0 = omp_get_wtime();

        if (use_openmp)
        {
            update_omp(x, r, p, Ap, n, alpha);
        }
        else
        {
            update_seq(x, r, p, Ap, n, alpha);
        }

        profile->update_time += omp_get_wtime() - t0;

        double next_rr;

        t0 = omp_get_wtime();

        if (use_openmp)
        {
            next_rr = dot_omp(r, r, n);
        }
        else
        {
            next_rr = dot_seq(r, r, n);
        }

        profile->dot_time += omp_get_wtime() - t0;

        if (next_rr < 0.0 || !isfinite(next_rr))
        {
            fprintf(stderr, "Ошибка: некорректная норма невязки.\n");
            return 0;
        }

        double beta = next_rr / rr;

        t0 = omp_get_wtime();

        if (use_openmp)
        {
            direction_omp(p, r, n, beta);
        }
        else
        {
            direction_seq(p, r, n, beta);
        }

        profile->update_time += omp_get_wtime() - t0;

        rr = next_rr;
    }

    *iterations = it;
    *residual = sqrt(rr);

    (void)start;

    return isfinite(*residual);
}

int main(int argc, char **argv)
{
    int n = (argc > 1) ? atoi(argv[1]) : 700;
    int threads = (argc > 2) ? atoi(argv[2]) : 4;
    int max_iterations = (argc > 3) ? atoi(argv[3]) : 5000;
    const char *mode = (argc > 4) ? argv[4] : "omp";

    if (n < 2 || threads < 1 || max_iterations < 1)
    {
        fprintf(stderr,
                "Использование: %s N THREADS MAX_ITER seq|omp\n",
                argv[0]);
        return 1;
    }

    int use_openmp;

    if (strcmp(mode, "seq") == 0)
    {
        use_openmp = 0;
    }
    else if (strcmp(mode, "omp") == 0)
    {
        use_openmp = 1;
    }
    else
    {
        fprintf(stderr, "Режим должен быть seq или omp.\n");
        return 1;
    }

    omp_set_dynamic(0);
    omp_set_num_threads(threads);

    if ((size_t)n > SIZE_MAX / (size_t)n / sizeof(double))
    {
        fprintf(stderr, "Размер матрицы слишком велик.\n");
        return 1;
    }

    size_t matrix_count = (size_t)n * (size_t)n;

    double *A = calloc(matrix_count, sizeof(double));
    double *b = malloc((size_t)n * sizeof(double));
    double *x = malloc((size_t)n * sizeof(double));
    double *r = malloc((size_t)n * sizeof(double));
    double *p = malloc((size_t)n * sizeof(double));
    double *Ap = malloc((size_t)n * sizeof(double));

    if (!A || !b || !x || !r || !p || !Ap)
    {
        fprintf(stderr, "Ошибка выделения памяти.\n");
        free(A);
        free(b);
        free(x);
        free(r);
        free(p);
        free(Ap);
        return 2;
    }

    initialize_system(A, b, n);

    Profile profile = {0.0, 0.0, 0.0};

    int iterations = 0;
    double residual = 0.0;

    double total_start = omp_get_wtime();

    int success = solve_cg(
        A, b, x, r, p, Ap,
        n, max_iterations, use_openmp,
        &iterations, &residual, &profile);

    double total_time = omp_get_wtime() - total_start;

    double max_error = calculate_max_error(x, n);
    double relative_residual = residual / sqrt((double)n);

    int valid =
        success &&
        relative_residual <= 1.0e-9 &&
        max_error <= 1.0e-7;

    printf(
        "RESULT,%s,%d,%d,%d,%.9f,%.9f,%.9f,%.9f,%.12e,%.12e,%s\n",
        mode,
        n,
        threads,
        iterations,
        total_time,
        profile.matvec_time,
        profile.dot_time,
        profile.update_time,
        residual,
        max_error,
        valid ? "YES" : "NO");

    free(A);
    free(b);
    free(x);
    free(r);
    free(p);
    free(Ap);

    return valid ? 0 : 3;
}