// Expected error reduction (log loss) for an RBF C-SVC with Platt scaling and pairwise coupling, following libsvm.
// Exact dual warm-starting from the base pair (a^(0), G^(0)) when appending 1 candidate point (a_new = 0):
//   - Buffers raised to MAXN=2048 for L0 up to 1000 (+50 queries).
//   - Precomputes base K_base (n0 x n0) read-only per pair; smo_plus1 reads K_base + k_new[n0] with zero O(n0^2) copying.
//   - Warm-starts both the 4 Platt CV folds containing x (5th fold = 0 SMO solves) and the full (n0+1) binary SVM.
#include <cmath>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <numeric>
#include <random>
#include <cstring>
#include <omp.h>
using namespace std;
typedef vector<double> vd;
typedef vector<float> vf;
#define MAXN 2048

// Cold or warm SMO on dense n x n kernel K (C=1, eps=1e-3). Returns number of iterations.
static int smo_dense(const double *K, const int *y, int n, double *a, double *G,
                     double *coef, double &rho, bool warm) {
  if (n >= MAXN) abort();
  if (!warm) {
    for (int i = 0; i < n; i++) { a[i] = 0.0; G[i] = -1.0; }
  }
  int it = 0;
  for (; it < 100000; it++) {
    double Gm = -1e300, GM = -1e300, best = 1e300;
    int i = -1, j = -1;
    for (int t = 0; t < n; t++) {
      if (y[t] > 0 ? a[t] < 1.0 : a[t] > 0.0) {
        double v = -y[t] * G[t];
        if (v >= Gm) { Gm = v; i = t; }
      }
    }
    if (i < 0) break;
    const double *Ki = K + (size_t)i * n;
    for (int t = 0; t < n; t++) {
      if (y[t] > 0 ? a[t] > 0.0 : a[t] < 1.0) {
        double v = y[t] * G[t];
        if (v >= GM) GM = v;
        double g = Gm + v;
        if (g > 0.0) {
          double q = 2.0 - 2.0 * Ki[t];
          if (q <= 0.0) q = 1e-12;
          double o = -g * g / q;
          if (o <= best) { best = o; j = t; }
        }
      }
    }
    if (Gm + GM < 1e-3 || j < 0) break;
    const double *Kj = K + (size_t)j * n;
    double q = 2.0 - 2.0 * Ki[j];
    if (q <= 0.0) q = 1e-12;
    double oi = a[i], oj = a[j];
    if (y[i] != y[j]) {
      double d = (-G[i] - G[j]) / q, df = a[i] - a[j];
      a[i] += d; a[j] += d;
      if (df > 0.0) { if (a[j] < 0.0) { a[j] = 0.0; a[i] = df; } }
      else if (a[i] < 0.0) { a[i] = 0.0; a[j] = -df; }
      if (df > 0.0) { if (a[i] > 1.0) { a[i] = 1.0; a[j] = 1.0 - df; } }
      else if (a[j] > 1.0) { a[j] = 1.0; a[i] = 1.0 + df; }
    } else {
      double d = (G[i] - G[j]) / q, s = a[i] + a[j];
      a[i] -= d; a[j] += d;
      if (s > 1.0) { if (a[i] > 1.0) { a[i] = 1.0; a[j] = s - 1.0; } }
      else if (a[j] < 0.0) { a[j] = 0.0; a[i] = s; }
      if (s > 1.0) { if (a[j] > 1.0) { a[j] = 1.0; a[i] = s - 1.0; } }
      else if (a[i] < 0.0) { a[i] = 0.0; a[j] = s; }
    }
    double di = (a[i] - oi) * y[i], dj = (a[j] - oj) * y[j];
    for (int t = 0; t < n; t++) G[t] += y[t] * (di * Ki[t] + dj * Kj[t]);
  }
  double ub = 1e300, lb = -1e300, sf = 0.0;
  int nf = 0;
  for (int t = 0; t < n; t++) {
    double g = y[t] * G[t];
    if (a[t] >= 1.0) { if (y[t] < 0) ub = min(ub, g); else lb = max(lb, g); }
    else if (a[t] <= 0.0) { if (y[t] > 0) ub = min(ub, g); else lb = max(lb, g); }
    else { nf++; sf += g; }
  }
  rho = nf ? sf / nf : (ub + lb) * 0.5;
  for (int t = 0; t < n; t++) coef[t] = a[t] * y[t];
  return it;
}

// Warm-started (or cold) SMO on (n0 + 1) points whose top-left n0 x n0 block is read-only K_base
// and whose last row/col is k_new[0..n0-1] with diagonal 1.0. Zero O(n0^2) copies!
static int smo_plus1(const double *K_base, int n0, const double *k_new, const int *y,
                     double *a, double *G, double *coef, double &rho, bool warm) {
  const int n = n0 + 1;
  if (n >= MAXN) abort();
  if (!warm) {
    for (int i = 0; i < n; i++) { a[i] = 0.0; G[i] = -1.0; }
  }
  int it = 0;
  for (; it < 100000; it++) {
    double Gm = -1e300, GM = -1e300, best = 1e300;
    int i = -1, j = -1;
    for (int t = 0; t < n; t++) {
      if (y[t] > 0 ? a[t] < 1.0 : a[t] > 0.0) {
        double v = -y[t] * G[t];
        if (v >= Gm) { Gm = v; i = t; }
      }
    }
    if (i < 0) break;
    const double *Ki = (i < n0) ? (K_base + (size_t)i * n0) : k_new;
    const double Ki_last = (i < n0) ? k_new[i] : 1.0;
    for (int t = 0; t < n; t++) {
      if (y[t] > 0 ? a[t] > 0.0 : a[t] < 1.0) {
        double v = y[t] * G[t];
        if (v >= GM) GM = v;
        double g = Gm + v;
        if (g > 0.0) {
          double kit = (t < n0) ? Ki[t] : Ki_last;
          double q = 2.0 - 2.0 * kit;
          if (q <= 0.0) q = 1e-12;
          double o = -g * g / q;
          if (o <= best) { best = o; j = t; }
        }
      }
    }
    if (Gm + GM < 1e-3 || j < 0) break;
    const double *Kj = (j < n0) ? (K_base + (size_t)j * n0) : k_new;
    const double Kj_last = (j < n0) ? k_new[j] : 1.0;
    double Kij = (j < n0) ? Ki[j] : Ki_last;
    double q = 2.0 - 2.0 * Kij;
    if (q <= 0.0) q = 1e-12;
    double oi = a[i], oj = a[j];
    if (y[i] != y[j]) {
      double d = (-G[i] - G[j]) / q, df = a[i] - a[j];
      a[i] += d; a[j] += d;
      if (df > 0.0) { if (a[j] < 0.0) { a[j] = 0.0; a[i] = df; } }
      else if (a[i] < 0.0) { a[i] = 0.0; a[j] = -df; }
      if (df > 0.0) { if (a[i] > 1.0) { a[i] = 1.0; a[j] = 1.0 - df; } }
      else if (a[j] > 1.0) { a[j] = 1.0; a[i] = 1.0 + df; }
    } else {
      double d = (G[i] - G[j]) / q, s = a[i] + a[j];
      a[i] -= d; a[j] += d;
      if (s > 1.0) { if (a[i] > 1.0) { a[i] = 1.0; a[j] = s - 1.0; } }
      else if (a[j] < 0.0) { a[j] = 0.0; a[i] = s; }
      if (s > 1.0) { if (a[j] > 1.0) { a[j] = 1.0; a[i] = s - 1.0; } }
      else if (a[i] < 0.0) { a[i] = 0.0; a[j] = s; }
    }
    double di = (a[i] - oi) * y[i], dj = (a[j] - oj) * y[j];
    for (int t = 0; t < n0; t++) G[t] += y[t] * (di * Ki[t] + dj * Kj[t]);
    G[n0] += y[n0] * (di * Ki_last + dj * Kj_last);
  }
  double ub = 1e300, lb = -1e300, sf = 0.0;
  int nf = 0;
  for (int t = 0; t < n; t++) {
    double g = y[t] * G[t];
    if (a[t] >= 1.0) { if (y[t] < 0) ub = min(ub, g); else lb = max(lb, g); }
    else if (a[t] <= 0.0) { if (y[t] > 0) ub = min(ub, g); else lb = max(lb, g); }
    else { nf++; sf += g; }
  }
  rho = nf ? sf / nf : (ub + lb) * 0.5;
  for (int t = 0; t < n; t++) coef[t] = a[t] * y[t];
  return it;
}

static void sigmoid_train(int l, const double *dec, const int *lab, double &A, double &B) {
  if (l >= MAXN) abort();
  double p1 = 0, p0 = 0;
  for (int i = 0; i < l; i++) if (lab[i] > 0) p1++; else p0++;
  double hi = (p1 + 1) / (p1 + 2), lo = 1 / (p0 + 2);
  double t[MAXN];
  A = 0; B = log((p0 + 1) / (p1 + 1));
  auto obj = [&](double A_, double B_) {
    double f = 0;
    for (int i = 0; i < l; i++) {
      double z = dec[i] * A_ + B_;
      f += z >= 0 ? t[i] * z + log1p(exp(-z)) : (t[i] - 1) * z + log1p(exp(z));
    }
    return f;
  };
  for (int i = 0; i < l; i++) t[i] = lab[i] > 0 ? hi : lo;
  double f = obj(A, B);
  for (int it = 0; it < 100; it++) {
    double h11 = 1e-12, h22 = 1e-12, h21 = 0, g1 = 0, g2 = 0;
    for (int i = 0; i < l; i++) {
      double z = dec[i] * A + B, p, q;
      if (z >= 0) { p = exp(-z) / (1 + exp(-z)); q = 1 / (1 + exp(-z)); }
      else { p = 1 / (1 + exp(z)); q = exp(z) / (1 + exp(z)); }
      double d2 = p * q;
      h11 += dec[i] * dec[i] * d2; h22 += d2; h21 += dec[i] * d2;
      double d1 = t[i] - p; g1 += dec[i] * d1; g2 += d1;
    }
    if (fabs(g1) < 1e-5 && fabs(g2) < 1e-5) break;
    double det = h11 * h22 - h21 * h21;
    double dA = -(h22 * g1 - h21 * g2) / det;
    double dB = -(-h21 * g1 + h11 * g2) / det;
    double gd = g1 * dA + g2 * dB, s = 1;
    bool ok = false;
    while (s >= 1e-10) {
      double nA = A + s * dA, nB = B + s * dB, nf = obj(nA, nB);
      if (nf < f + 1e-4 * s * gd) { A = nA; B = nB; f = nf; ok = true; break; }
      s /= 2;
    }
    if (!ok) break;
  }
}

struct Pair {
  vector<int> id;
  vd coef;
  double rho, A, B;
};

struct BaseFold {
  vector<int> tr, va, yy;
  vd Kf, af, Gf, coeff;
  double rhof = 0.0;
  int m = 0, np = 0;
  bool one_cls = false;
};

struct BasePair {
  int n0 = 0;
  vector<int> id, y;
  vd K_full, a_full, G_full, coef_full, dec_base;
  double rho_full = 0.0, A_full = 0.0, B_full = 0.0;
  BaseFold folds[5];
};

template <class KF>
static void build_basepair(const vector<int> &I, const vector<int> &J, KF kf, mt19937 &g, BasePair &BP) {
  int ni = (int)I.size(), n0 = ni + (int)J.size();
  if (n0 + 1 >= MAXN) abort();
  BP.n0 = n0;
  BP.id = I;
  BP.id.insert(BP.id.end(), J.begin(), J.end());
  BP.y.resize(n0);
  BP.K_full.resize((size_t)n0 * n0);
  for (int a = 0; a < n0; a++) {
    BP.y[a] = a < ni ? 1 : -1;
    BP.K_full[(size_t)a * n0 + a] = 1.0;
    for (int b = 0; b < a; b++) {
      double v = kf(BP.id[a], BP.id[b]);
      BP.K_full[(size_t)a * n0 + b] = BP.K_full[(size_t)b * n0 + a] = v;
    }
  }
  vector<int> pm(n0);
  iota(pm.begin(), pm.end(), 0);
  for (int i = 0; i < n0; i++) swap(pm[i], pm[i + g() % (n0 - i)]);
  BP.dec_base.resize(n0);
  for (int f = 0; f < 5; f++) {
    int b = f * n0 / 5, e = (f + 1) * n0 / 5;
    BaseFold &F = BP.folds[f];
    F.tr.clear(); F.va.clear(); F.yy.clear();
    F.np = 0;
    for (int i = 0; i < n0; i++) {
      if (i < b || i >= e) {
        F.tr.push_back(pm[i]);
        int yi = BP.y[pm[i]];
        F.yy.push_back(yi);
        if (yi > 0) F.np++;
      } else {
        F.va.push_back(pm[i]);
      }
    }
    F.m = (int)F.tr.size();
    F.Kf.resize((size_t)F.m * F.m);
    for (int a = 0; a < F.m; a++) {
      for (int c = 0; c < F.m; c++) {
        F.Kf[(size_t)a * F.m + c] = BP.K_full[(size_t)F.tr[a] * n0 + F.tr[c]];
      }
    }
    if (F.np == 0 || F.np == F.m) {
      F.one_cls = true;
      double v = F.m == 0 ? 0.0 : (F.np ? 1.0 : -1.0);
      for (int u : F.va) BP.dec_base[u] = v;
    } else {
      F.one_cls = false;
      F.af.resize(F.m); F.Gf.resize(F.m); F.coeff.resize(F.m);
      smo_dense(F.Kf.data(), F.yy.data(), F.m, F.af.data(), F.Gf.data(), F.coeff.data(), F.rhof, false);
      for (int u : F.va) {
        double s = -F.rhof;
        const double *Ku = BP.K_full.data() + (size_t)u * n0;
        for (int a = 0; a < F.m; a++) s += F.coeff[a] * Ku[F.tr[a]];
        BP.dec_base[u] = s;
      }
    }
  }
  sigmoid_train(n0, BP.dec_base.data(), BP.y.data(), BP.A_full, BP.B_full);
  BP.a_full.resize(n0); BP.G_full.resize(n0); BP.coef_full.resize(n0);
  smo_dense(BP.K_full.data(), BP.y.data(), n0, BP.a_full.data(), BP.G_full.data(),
            BP.coef_full.data(), BP.rho_full, false);
}

static Pair base_to_pair(const BasePair &BP) {
  Pair P;
  P.id = BP.id;
  P.coef = BP.coef_full;
  P.rho = BP.rho_full;
  P.A = BP.A_full;
  P.B = BP.B_full;
  return P;
}

template <class KFCol>
static void fitpair_warm(const BasePair &BP, int y_new, int new_id, int fx, KFCol kf_col, Pair &P) {
  const int n0 = BP.n0, n = n0 + 1;
  double k_all[MAXN], dec[MAXN], a_buf[MAXN], G_buf[MAXN], co_buf[MAXN], k_fold[MAXN];
  int y_all[MAXN], yy_fold[MAXN];
  for (int t = 0; t < n0; t++) {
    y_all[t] = BP.y[t];
    k_all[t] = kf_col(BP.id[t]);
  }
  y_all[n0] = y_new;

  for (int f = 0; f < 5; f++) {
    const BaseFold &F = BP.folds[f];
    const int m = F.m;
    if (f == fx) {
      for (int u : F.va) dec[u] = BP.dec_base[u];
      if (F.one_cls) {
        dec[n0] = m == 0 ? 0.0 : (F.np ? 1.0 : -1.0);
      } else {
        double s = -F.rhof;
        for (int t = 0; t < m; t++) s += F.coeff[t] * k_all[F.tr[t]];
        dec[n0] = s;
      }
      continue;
    }
    for (int t = 0; t < m; t++) {
      yy_fold[t] = F.yy[t];
      k_fold[t] = k_all[F.tr[t]];
    }
    yy_fold[m] = y_new;
    if (F.one_cls) {
      int np_new = F.np + (y_new > 0 ? 1 : 0);
      if (np_new == 0 || np_new == m + 1) {
        double v = np_new ? 1.0 : -1.0;
        for (int u : F.va) dec[u] = v;
      } else {
        double rho_f = 0.0;
        smo_plus1(F.Kf.data(), m, k_fold, yy_fold, a_buf, G_buf, co_buf, rho_f, false);
        for (int u : F.va) {
          double s = -rho_f + co_buf[m] * k_all[u];
          const double *Ku = BP.K_full.data() + (size_t)u * n0;
          for (int t = 0; t < m; t++) s += co_buf[t] * Ku[F.tr[t]];
          dec[u] = s;
        }
      }
    } else {
      memcpy(a_buf, F.af.data(), sizeof(double) * m);
      memcpy(G_buf, F.Gf.data(), sizeof(double) * m);
      a_buf[m] = 0.0;
      double dot = 0.0;
      for (int t = 0; t < m; t++) dot += F.coeff[t] * k_fold[t];
      G_buf[m] = -1.0 + y_new * dot;
      double rho_f = 0.0;
      int n_it = smo_plus1(F.Kf.data(), m, k_fold, yy_fold, a_buf, G_buf, co_buf, rho_f, true);
      if (n_it == 0) {
        for (int u : F.va) dec[u] = BP.dec_base[u];
      } else {
        for (int u : F.va) {
          double s = -rho_f + co_buf[m] * k_all[u];
          const double *Ku = BP.K_full.data() + (size_t)u * n0;
          for (int t = 0; t < m; t++) s += co_buf[t] * Ku[F.tr[t]];
          dec[u] = s;
        }
      }
    }
  }
  sigmoid_train(n, dec, y_all, P.A, P.B);

  memcpy(a_buf, BP.a_full.data(), sizeof(double) * n0);
  memcpy(G_buf, BP.G_full.data(), sizeof(double) * n0);
  a_buf[n0] = 0.0;
  double dot = 0.0;
  for (int t = 0; t < n0; t++) dot += BP.coef_full[t] * k_all[t];
  G_buf[n0] = -1.0 + y_new * dot;
  P.id = BP.id;
  P.id.push_back(new_id);
  P.coef.resize(n);
  smo_plus1(BP.K_full.data(), n0, k_all, y_all, a_buf, G_buf, P.coef.data(), P.rho, true);
}

// Fast triage fit: reuses base Platt (A_full, B_full) and runs only 1 warm-started full (n0+1) SMO.
// Returns number of SMO iterations (0 means support vectors unchanged -> caller reuses RS[q]).
template <class KFCol>
static int fitpair_triage(const BasePair &BP, int y_new, int new_id, KFCol kf_col, Pair &P) {
  const int n0 = BP.n0, n = n0 + 1;
  double k_all[MAXN], a_buf[MAXN], G_buf[MAXN];
  int y_all[MAXN];
  double dot = 0.0;
  for (int t = 0; t < n0; t++) {
    y_all[t] = BP.y[t];
    double kv = kf_col(BP.id[t]);
    k_all[t] = kv;
    dot += BP.coef_full[t] * kv;
  }
  y_all[n0] = y_new;
  memcpy(a_buf, BP.a_full.data(), sizeof(double) * n0);
  memcpy(G_buf, BP.G_full.data(), sizeof(double) * n0);
  a_buf[n0] = 0.0;
  G_buf[n0] = -1.0 + y_new * dot;
  P.coef.resize(n);
  int n_it = smo_plus1(BP.K_full.data(), n0, k_all, y_all, a_buf, G_buf, P.coef.data(), P.rho, true);
  if (n_it > 0) {
    P.id = BP.id;
    P.id.push_back(new_id);
    P.A = BP.A_full;
    P.B = BP.B_full;
  }
  return n_it;
}

#define W 16
static void couple(int k, const vector<const float *> &R, int n, float *H, float *Pout) {
  vector<float> Qb(k * k * W);
  float *Q = Qb.data();
  const float eps = 0.005f / k;
  for (int s = 0; s < n; s += W) {
    int w = min(W, n - s);
    alignas(64) float p[64][W], Qp[64][W], pQp[W], act[W];
    if (k == 2) {
      for (int l = 0; l < W; l++) { float v = l < w ? R[0][s + l] : .5f; p[0][l] = v; p[1][l] = 1 - v; }
    } else {
      memset(Q, 0, sizeof(float) * k * k * W);
      int c = 0;
      for (int i = 0; i < k; i++)
        for (int j = i + 1; j < k; j++, c++) {
          const float *r = R[c] + s;
          float *Qij = Q + (i * k + j) * W, *Qji = Q + (j * k + i) * W,
                *Qi = Q + (i * k + i) * W, *Qj = Q + (j * k + j) * W;
          for (int l = 0; l < w; l++) {
            float a = r[l], b = 1 - a;
            Qij[l] = Qji[l] = -a * b; Qi[l] += b * b; Qj[l] += a * a;
          }
        }
      for (int i = 0; i < k; i++) for (int l = w; l < W; l++) Q[(i * k + i) * W + l] = 1;
      for (int i = 0; i < k; i++) for (int l = 0; l < W; l++) p[i][l] = 1.f / k;
      for (int it = 0; it < 100; it++) {
        for (int l = 0; l < W; l++) pQp[l] = 0;
        for (int t = 0; t < k; t++) {
          float *q = Qp[t];
          for (int l = 0; l < W; l++) q[l] = 0;
          for (int j = 0; j < k; j++) {
            const float *Qt = Q + (t * k + j) * W;
            for (int l = 0; l < W; l++) q[l] += Qt[l] * p[j][l];
          }
          for (int l = 0; l < W; l++) pQp[l] += p[t][l] * q[l];
        }
        float me[W] = {0};
        for (int t = 0; t < k; t++) for (int l = 0; l < W; l++) me[l] = max(me[l], fabsf(Qp[t][l] - pQp[l]));
        float any = 0;
        for (int l = 0; l < W; l++) { act[l] = (l < w && me[l] >= eps) ? 1.f : 0.f; any += act[l]; }
        if (any == 0) break;
        for (int t = 0; t < k; t++) {
          const float *Qtt = Q + (t * k + t) * W;
          float d[W], iv[W];
          for (int l = 0; l < W; l++) {
            d[l] = act[l] * (pQp[l] - Qp[t][l]) / Qtt[l];
            p[t][l] += d[l]; iv[l] = 1 / (1 + d[l]);
            pQp[l] = (pQp[l] + d[l] * (d[l] * Qtt[l] + 2 * Qp[t][l])) * iv[l] * iv[l];
          }
          for (int j = 0; j < k; j++) {
            const float *Qt = Q + (t * k + j) * W;
            for (int l = 0; l < W; l++) { Qp[j][l] = (Qp[j][l] + d[l] * Qt[l]) * iv[l]; p[j][l] *= iv[l]; }
          }
        }
      }
    }
    float h[W] = {0}, sm[W] = {0};
    for (int t = 0; t < k; t++) for (int l = 0; l < W; l++) {
      float v = max(p[t][l], 1e-12f); h[l] -= v * logf(v); sm[l] += v;
    }
    for (int l = 0; l < w; l++) H[s + l] = h[l] / sm[l] + logf(sm[l]);
    if (Pout) for (int t = 0; t < k; t++) for (int l = 0; l < w; l++) Pout[(size_t)(s + l) * k + t] = p[t][l];
  }
}

static void probcol(const Pair &P, const float *const *Kc, int n, float *r) {
  for (int i = 0; i < n; i++) r[i] = -P.rho;
  for (size_t a = 0; a < P.id.size(); a++) if (P.coef[a] != 0) {
    float c = P.coef[a]; const float *k = Kc[P.id[a]];
    for (int i = 0; i < n; i++) r[i] += c * k[i];
  }
  float A = P.A, B = P.B;
  for (int i = 0; i < n; i++) {
    float z = min(max(r[i] * A + B, -80.f), 80.f);
    float v = 1 / (1 + expf(z));
    r[i] = min(max(v, 1e-7f), 1 - 1e-7f);
  }
}

// Unit-test hook: verifies warm SMO against cold SMO on (n0 + 1) kernel matrix Kfull ((n0+1)x(n0+1)).
extern "C" double test_smo_warm(const double *Kfull, const int *y, int n0) {
  const int n = n0 + 1;
  vd Kb((size_t)n0 * n0), kn(n0), a0(n0), G0(n0), c0(n0);
  for (int i = 0; i < n0; i++) {
    kn[i] = Kfull[(size_t)i * n + n0];
    for (int j = 0; j < n0; j++) Kb[(size_t)i * n0 + j] = Kfull[(size_t)i * n + j];
  }
  double rho0 = 0.0;
  smo_dense(Kb.data(), y, n0, a0.data(), G0.data(), c0.data(), rho0, false);

  vd aw(n), Gw(n), cw(n), ac(n), Gc(n), cc(n);
  memcpy(aw.data(), a0.data(), sizeof(double) * n0);
  memcpy(Gw.data(), G0.data(), sizeof(double) * n0);
  aw[n0] = 0.0;
  double dot = 0.0;
  for (int t = 0; t < n0; t++) dot += c0[t] * kn[t];
  Gw[n0] = -1.0 + y[n0] * dot;
  double rhow = 0.0, rhoc = 0.0;
  smo_plus1(Kb.data(), n0, kn.data(), y, aw.data(), Gw.data(), cw.data(), rhow, true);
  smo_dense(Kfull, y, n, ac.data(), Gc.data(), cc.data(), rhoc, false);
  double md = fabs(rhow - rhoc);
  for (int i = 0; i < n; i++) md = max(md, fabs(cw[i] - cc[i]));
  return md;
}

extern "C"
long eer(const float *X, int nl, int nu, int d, const int *y, int k, int B,
         double frac, int m, unsigned seed, int *out, double *score) {
  if (nl + 1 >= MAXN) abort();
  int N = nl + nu;
  vector<vf> D2(nl, vf(N));
  vd sx(N, 0), sxx(N, 0);
  #pragma omp parallel for
  for (int i = 0; i < N; i++) {
    double a = 0, b = 0;
    for (int j = 0; j < d; j++) { double v = X[(size_t)i * d + j]; a += v; b += v * v; }
    sx[i] = a; sxx[i] = b;
  }
  #pragma omp parallel for
  for (int l = 0; l < nl; l++)
    for (int i = 0; i < N; i++) {
      float s = 0;
      const float *a = X + (size_t)l * d, *b = X + (size_t)i * d;
      for (int j = 0; j < d; j++) { float t = a[j] - b[j]; s += t * t; }
      D2[l][i] = s;
    }
  double s1 = 0, s2 = 0;
  for (int l = 0; l < nl; l++) { s1 += sx[l]; s2 += sxx[l]; }
  auto gam = [&](double a, double b, int n) {
    double M = (double)n * d, mu = a / M, v = b / M - mu * mu;
    return v > 0 ? 1 / (d * v) : 1.0;
  };
  vector<vector<int>> cls(k);
  for (int l = 0; l < nl; l++) cls[y[l]].push_back(l);
  int np = k * (k - 1) / 2;
  double gL = gam(s1, s2, nl);

  // Precompute nl x nl base kernel at gL once per query
  vd KLL((size_t)nl * nl);
  #pragma omp parallel for
  for (int a = 0; a < nl; a++) {
    KLL[(size_t)a * nl + a] = 1.0;
    for (int b = 0; b < a; b++) {
      double v = exp(-gL * D2[a][b]);
      KLL[(size_t)a * nl + b] = KLL[(size_t)b * nl + a] = v;
    }
  }

  vf P((size_t)nu * k);
  vector<int> sub(nu);
  iota(sub.begin(), sub.end(), 0);
  mt19937 g0(seed);
  for (int i = 0; i < min(m, nu); i++) swap(sub[i], sub[i + g0() % (nu - i)]);
  m = min(m, nu);

  vector<vf> KL(nl, vf(nu)), KS(nl, vf(m));
  #pragma omp parallel for
  for (int l = 0; l < nl; l++) {
    for (int i = 0; i < nu; i++) KL[l][i] = expf(-(float)gL * D2[l][nl + i]);
    for (int i = 0; i < m; i++) KS[l][i] = KL[l][sub[i]];
  }

  // Solve all np base pairs at gL ONCE (used both for base probabilities P and to warm-start triage)
  vector<BasePair> base_L(np);
  vector<vf> RS(np, vf(m));
  {
    vector<const float *> kc(nl), rp(np);
    for (int l = 0; l < nl; l++) kc[l] = KL[l].data();
    vector<vf> R(np, vf(nu));
    int c = 0;
    for (int i = 0; i < k; i++)
      for (int j = i + 1; j < k; j++, c++) {
        build_basepair(cls[i], cls[j], [&](int a, int b) { return KLL[(size_t)a * nl + b]; }, g0, base_L[c]);
        Pair q = base_to_pair(base_L[c]);
        probcol(q, kc.data(), nu, R[c].data());
        rp[c] = R[c].data();
        for (int t = 0; t < m; t++) RS[c][t] = R[c][sub[t]];
      }
    vf H(nu);
    couple(k, rp, nu, H.data(), P.data());
  }

  double H_base_sum = 0.0;
  if (frac < 1.0) {
    vector<const float *> rp0(np);
    for (int q = 0; q < np; q++) rp0[q] = RS[q].data();
    vf H0(m);
    couple(k, rp0, m, H0.data(), 0);
    for (int t = 0; t < m; t++) H_base_sum += H0[t];
  }

  vd s0(nu, 0);
  vector<int> ord(nu);
  iota(ord.begin(), ord.end(), 0);
  int nc = nu;

  if (frac < 1.0) {
    #pragma omp parallel
    {
      vf kx(m), H(m);
      vector<vf> Rn(k, vf(m));
      vector<const float *> kc(nl + 1), rp(np);
      for (int l = 0; l < nl; l++) kc[l] = KS[l].data();
      kc[nl] = kx.data();
      #pragma omp for schedule(dynamic, 16)
      for (int x = 0; x < nu; x++) {
        const float *xx = X + (size_t)(nl + x) * d;
        for (int t = 0; t < m; t++) {
          float s = 0;
          const float *b = X + (size_t)(nl + sub[t]) * d;
          for (int j = 0; j < d; j++) { float v = xx[j] - b[j]; s += v * v; }
          kx[t] = expf(-(float)gL * s);
        }
        for (int c = 0; c < k; c++) {
          bool any_chg = false;
          int q = 0;
          for (int i = 0; i < k; i++)
            for (int j = i + 1; j < k; j++, q++) {
              if (i != c && j != c) { rp[q] = RS[q].data(); continue; }
              Pair pr;
              int y_new = (i == c) ? 1 : -1;
              int n_it = fitpair_triage(base_L[q], y_new, nl, [&](int a) { return (double)KL[a][x]; }, pr);
              if (n_it == 0) {
                rp[q] = RS[q].data();
              } else {
                any_chg = true;
                int o = (i == c) ? j : i;
                probcol(pr, kc.data(), m, Rn[o].data());
                rp[q] = Rn[o].data();
              }
            }
          if (!any_chg) {
            s0[x] += P[(size_t)x * k + c] * H_base_sum;
          } else {
            couple(k, rp, m, H.data(), 0);
            double h = 0;
            for (int t = 0; t < m; t++) h += H[t];
            s0[x] += P[(size_t)x * k + c] * h;
          }
        }
      }
    }
    nc = min(nu, max((int)(frac * nu), max(60, 6 * B)));
    partial_sort(ord.begin(), ord.begin() + nc, ord.end(), [&](int a, int b) { return s0[a] < s0[b]; });
  }

  vd fin(nu, 1e300);
  vd bestB(B, 1e300);
  long ev = 0;
  #pragma omp parallel reduction(+:ev)
  {
    vector<vf> K(nl + 1, vf(nu)), R(np, vf(nu)), Rb(np, vf(nu));
    vf H(nu);
    vector<const float *> kc(nl + 1), rp(np);
    for (int l = 0; l <= nl; l++) kc[l] = K[l].data();
    for (int q = 0; q < np; q++) rp[q] = R[q].data();
    vd Kgm((size_t)nl * nl), Kgm_x(nl);
    vector<BasePair> base_gm(np);
    #pragma omp for schedule(dynamic, 1)
    for (int z = 0; z < nc; z++) {
      int x = ord[z];
      mt19937 g(seed * 7919u + x);
      const float *xx = X + (size_t)(nl + x) * d;
      double gm = gam(s1 + sx[nl + x], s2 + sxx[nl + x], nl + 1);
      float gf = (float)gm;
      for (int a = 0; a < nl; a++) {
        Kgm[(size_t)a * nl + a] = 1.0;
        Kgm_x[a] = exp(-gm * D2[a][nl + x]);
        for (int b = 0; b < a; b++) {
          double v = exp(-gm * D2[a][b]);
          Kgm[(size_t)a * nl + b] = Kgm[(size_t)b * nl + a] = v;
        }
      }
      for (int l = 0; l < nl; l++) {
        const float *D = D2[l].data() + nl;
        float *o = K[l].data();
        for (int i = 0; i < nu; i++) o[i] = expf(-gf * D[i]);
      }
      for (int i = 0; i < nu; i++) {
        float s = 0;
        const float *b = X + (size_t)(nl + i) * d;
        for (int j = 0; j < d; j++) { float v = xx[j] - b[j]; s += v * v; }
        K[nl][i] = expf(-gf * s);
      }
      vector<int> co(k);
      iota(co.begin(), co.end(), 0);
      sort(co.begin(), co.end(), [&](int a, int b) { return P[(size_t)x * k + a] > P[(size_t)x * k + b]; });

      int q = 0;
      for (int i = 0; i < k; i++)
        for (int j = i + 1; j < k; j++, q++) {
          build_basepair(cls[i], cls[j], [&](int a, int b) { return Kgm[(size_t)a * nl + b]; }, g, base_gm[q]);
          Pair pr = base_to_pair(base_gm[q]);
          probcol(pr, kc.data(), nu, Rb[q].data());
        }

      double tot = 0;
      bool cut = false;
      int fx = x % 5;
      for (int c : co) {
        double pc = P[(size_t)x * k + c];
        q = 0;
        for (int i = 0; i < k; i++)
          for (int j = i + 1; j < k; j++, q++) {
            if (i != c && j != c) { rp[q] = Rb[q].data(); continue; }
            Pair pr;
            int y_new = (i == c) ? 1 : -1;
            fitpair_warm(base_gm[q], y_new, nl, fx, [&](int a) { return Kgm_x[a]; }, pr);
            probcol(pr, kc.data(), nu, R[q].data());
            rp[q] = R[q].data();
          }
        couple(k, rp, nu, H.data(), 0);
        ev++;
        double h = 0;
        for (int i = 0; i < nu; i++) h += H[i];
        h -= H[x];
        tot += pc * h;
        double bb;
        #pragma omp atomic read
        bb = bestB[B - 1];
        if (tot > bb) { cut = true; break; }
      }
      if (!cut) {
        #pragma omp critical
        {
          fin[x] = tot;
          if (tot < bestB[B - 1]) {
            bestB[B - 1] = tot;
            for (int i = B - 1; i > 0 && bestB[i] < bestB[i - 1]; i--) swap(bestB[i], bestB[i - 1]);
          }
        }
      }
    }
  }
  partial_sort(ord.begin(), ord.begin() + min(B, nu), ord.end(), [&](int a, int b) { return fin[a] < fin[b]; });
  for (int i = 0; i < B; i++) { out[i] = ord[i]; score[i] = fin[ord[i]]; }
  return ev;
}
