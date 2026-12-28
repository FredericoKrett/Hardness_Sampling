// Gower distance cache and Usefulness (U) score for the active pool.
// Exact arithmetic order matching gower_distance and usefulness_sampling in hardness.py.
#include <math.h>
#include <float.h>

void build(double *restrict D, const double *restrict F, const double *restrict range,
           const int *restrict lab, long n, long m) {
    // F: feature-major (m x n), lab[i] < 0 means instance is no longer in the pool
    for (long i = 0; i < n; i++) {
        if (lab[i] < 0) continue;
        double *restrict r = D + i * n;
        for (long j = i; j < n; j++) r[j] = 0.0;
        const double inv_m = 1.0 / (double)m;
        for (long f = 0; f < m; f++) {
            const double *restrict x = F + f * n;
            const double a = x[i];
            const double g = range[f];
            for (long j = i; j < n; j++) {
                r[j] += (fabs(a - x[j]) / g) * inv_m;
            }
        }
        for (long j = i + 1; j < n; j++) D[j * n + i] = r[j];
        r[i] = 0.0;
    }
}

void u_score(const double *restrict D, const int *restrict on_idx, const int *restrict y_cod,
             long m_on, long n_full, double *restrict u_out, int *restrict tie_rows) {
    for (long b = 0; b < m_on; b++) {
        u_out[b] = 0.0;
        tie_rows[b] = 0;
    }
    for (long a = 0; a < m_on; a++) {
        const long i = on_idx[a];
        const int c = y_cod[a];
        const double *restrict r = D + i * n_full;

        double d_enemy = INFINITY;
        for (long b = 0; b < m_on; b++) {
            if (y_cod[b] != c) {
                const double d = r[on_idx[b]];
                if (d < d_enemy) d_enemy = d;
            }
        }

        if (!isfinite(d_enemy)) {
            // Single class predicted: no enemy exists -> empty local set
            continue;
        }

        int has_tie = 0;
        for (long b = 0; b < m_on; b++) {
            if (b != a && y_cod[b] == c && r[on_idx[b]] == d_enemy) {
                has_tie = 1;
                break;
            }
        }

        if (has_tie) {
            tie_rows[a] = 1;
        } else {
            for (long b = 0; b < m_on; b++) {
                if (b != a && r[on_idx[b]] < d_enemy) {
                    u_out[b] += 1.0;
                }
            }
        }
    }
}
