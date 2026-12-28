"""Run unselected active learning strategies on warm-start (L0=100,500,1000) or cold-start (L0=5) setups.

Exact protocol matching experiments/active_learning_experiment.py, experiments/main_resume.py,
scripts/reexecucao/id_tu.py, scripts/reexecucao/n2i.py, and scripts/reexecucao/eer_triagem.py.
"""
from __future__ import annotations

import argparse
import ctypes
import itertools
import os
import subprocess
import sys
import time
import warnings
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ["PYHARD_SEED"] = "42"
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import cohen_kappa_score, pairwise_distances
from sklearn.model_selection import StratifiedKFold, check_cv
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).resolve().parent

ALL_UNSELECTED = [
    "margin_sampling",
    "density_weighted_sampling",
    "training_utility_sampling",
    "usefulness_sampling",
    "class_likelihood_sampling",
    "tree_depth_unpruned_sampling",
    "disjunct_class_percentage_sampling",
    "tree_depth_pruned_sampling",
    "f1_sampling",
    "f2_sampling",
    "f3_sampling",
    "f4_sampling",
    "class_balance_sampling",
    "minority_value_sampling",
    "expected_error_reduction",
]

_U_LIB = None
_EER_LIB = None


def get_u_lib():
    global _U_LIB
    if _U_LIB is None:
        so = HERE / f"u_gower_{os.uname().nodename}.so"
        if not so.exists():
            tmp = HERE / f"u_gower_{os.uname().nodename}.{os.getpid()}.so"
            subprocess.run(
                ["gcc", "-O3", "-march=native", "-ffp-contract=off", "-fopenmp-simd", "-shared", "-fPIC",
                 str(HERE / "u_gower.c"), "-o", str(tmp), "-lm"],
                check=True,
            )
            os.replace(tmp, so)
        L = ctypes.CDLL(str(so))
        f64 = np.ctypeslib.ndpointer(np.float64, flags="C")
        i32 = np.ctypeslib.ndpointer(np.int32, flags="C")
        L.build.argtypes = [f64, f64, f64, i32, ctypes.c_long, ctypes.c_long]
        L.build.restype = None
        L.u_score.argtypes = [f64, i32, i32, ctypes.c_long, ctypes.c_long, f64, i32]
        L.u_score.restype = None
        _U_LIB = L
    return _U_LIB


def get_eer_lib():
    global _EER_LIB
    if _EER_LIB is None:
        so = HERE / f"eer_fast_{os.uname().nodename}.so"
        if not so.exists():
            tmp = HERE / f"eer_fast_{os.uname().nodename}.{os.getpid()}.so"
            subprocess.run(
                ["g++", "-O3", "-march=native", "-ffast-math", "-fopenmp", "-shared", "-fPIC",
                 str(HERE / "eer_fast.cpp"), "-o", str(tmp)],
                check=True,
            )
            os.replace(tmp, so)
        L = ctypes.CDLL(str(so))
        L.eer.restype = ctypes.c_long
        _EER_LIB = L
    return _EER_LIB


def eer_select(X, lab, u, y_int, k, B, frac, m, seed):
    L = get_eer_lib()
    A = np.ascontiguousarray(np.vstack([X[lab], X[u]]), dtype=np.float32)
    yy = np.ascontiguousarray(y_int, dtype=np.int32)
    o = np.zeros(B, dtype=np.int32)
    s = np.zeros(B, dtype=np.float64)
    ptr = lambda a: a.ctypes.data_as(ctypes.c_void_p)
    ev = L.eer(
        ptr(A), len(lab), len(u), A.shape[1], ptr(yy), k, B,
        ctypes.c_double(frac), m, ctypes.c_uint(seed), ptr(o), ptr(s),
    )
    return o, s, ev


def init_labeled(X, y, tr, fold, l0):
    Xt, yt = X[tr], y[tr]
    rng = np.random.default_rng(seed=42 + fold)
    l = [rng.choice(np.where(yt == c)[0]) for c in np.unique(yt)]
    if (m := l0 - len(l)) > 0:
        l.extend(rng.choice(np.setdiff1d(np.arange(yt.size), l), size=m, replace=False))
    return Xt, yt, np.array(l, dtype=int)


def dataset_is_valid(X, y, l0, budget):
    eff_init = max(l0, len(np.unique(y)))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for tr, _ in skf.split(X, y):
        if len(tr) < eff_init + budget:
            return False
    return True


def expected_rows_for(budget, B):
    return 5 * (budget // B + 1)


def csv_is_complete(path: Path, expected_rows: int) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        df = pd.read_csv(path, usecols=["fold", "query", "kappa"])
        if len(df) != expected_rows or df["kappa"].isna().any():
            return False
        return True
    except Exception:
        return False


def out_csv_path(out_root: Path, l0: int, B: int, ds: str, method: str) -> Path:
    if l0 == 5:
        d = out_root / f"svc_batch{B}"
    else:
        d = out_root / f"init{l0}" / f"svc_batch{B}"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{ds}_1x5_SVC_{method}.csv"


def write_rows_atomic(path: Path, rows: list[tuple]):
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")
    df = pd.DataFrame(
        [(ts, ds, "SVC", meth, 0, fold, q, kap) for (ds, meth, fold, q, kap) in rows],
        columns=["time", "dataset", "classifier", "method", "run", "fold", "query", "kappa"],
    )
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def _random_fallback(n_pool: int, B: int) -> np.ndarray:
    return np.random.choice(range(n_pool), size=B, replace=False)


def _multi_argmax(scores: np.ndarray, B: int) -> np.ndarray:
    return np.argpartition(-scores, B - 1, axis=0)[:B]


def _fit_pruned_tree_fast(X_pool: np.ndarray, y_pred: np.ndarray):
    if len(X_pool) < 5:
        return None
    alphas = np.linspace(0.001, 0.1, num=100)
    cv = check_cv(5, y_pred, classifier=True)
    try:
        splits = list(cv.split(X_pool, y_pred))
    except ValueError:
        return None
    cv_scores = np.zeros(len(alphas), dtype=float)
    for tr, va in splits:
        dt = DecisionTreeClassifier(criterion="gini", ccp_alpha=0.0, random_state=42)
        dt.fit(X_pool[tr], y_pred[tr])
        X_va, y_va = X_pool[va], y_pred[va]
        for j, a in enumerate(alphas):
            dt.ccp_alpha = float(a)
            dt._prune_tree()
            sc = dt.score(X_va, y_va)
            cv_scores[j] += sc
            if dt.tree_.node_count == 1:
                if j + 1 < len(alphas):
                    cv_scores[j + 1:] += sc
                break
    best_alpha = float(alphas[int(np.argmax(cv_scores))])
    dtc = DecisionTreeClassifier(criterion="gini", ccp_alpha=best_alpha, random_state=42)
    dtc.fit(X_pool, y_pred)
    return dtc


def _do_t_fast(X_pool: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    classes = pd.unique(y_pred)
    k = len(classes)
    N, n_feat = X_pool.shape
    if k < 2:
        return np.full((N, n_feat), np.nan, dtype=float)
    dot = np.zeros((N, n_feat), dtype=float)
    for c1, c2 in itertools.combinations(classes, 2):
        m1_mask = y_pred == c1
        m2_mask = y_pred == c2
        mask = m1_mask | m2_mask
        x1 = X_pool[m1_mask]
        x2 = X_pool[m2_mask]
        m1 = np.maximum(x1.min(axis=0), x2.min(axis=0))
        m2 = np.minimum(x1.max(axis=0), x2.max(axis=0))
        sub = X_pool[mask]
        with np.errstate(divide="ignore", invalid="ignore"):
            do = (m2 - sub) / (m2 - m1)
            val = 1.0 / (1.0 + np.abs(0.5 - do))
        val = np.where(np.isnan(val), 0.0, val)
        dot[mask] += val
    dot /= (k * (k - 1) / 2.0)
    return dot


def score_simple_method(method: str, clf: SVC, X_pool: np.ndarray, B: int) -> np.ndarray:
    N = len(X_pool)
    if method == "margin_sampling":
        proba = clf.predict_proba(X_pool)
        if proba.shape[1] == 1:
            margin = np.zeros(N, dtype=float)
        else:
            part = np.partition(-proba, 1, axis=1)
            margin = -part[:, 0] + part[:, 1]
        return np.argpartition(margin, B - 1, axis=0)[:B]

    y = clf.predict(X_pool)

    if method == "minority_value_sampling":
        _, inv, cnts = np.unique(y, return_inverse=True, return_counts=True)
        mv_c = cnts / cnts.max()
        return _multi_argmax(1.0 - mv_c[inv], B)

    if method == "class_balance_sampling":
        vals, inv, cnts = np.unique(y, return_inverse=True, return_counts=True)
        n_c = len(vals)
        cb_c = cnts / len(y) - 1.0 / n_c
        scores = (1.0 - cb_c[inv]) * n_c / (n_c + 1.0)
        return _multi_argmax(scores, B)

    if method == "class_likelihood_sampling":
        n_c = len(np.unique(y))
        if n_c < 2:
            return _random_fallback(N, B)
        priors = np.ones((n_c,), dtype=float) / n_c
        nb = GaussianNB(priors=priors)
        cal = CalibratedClassifierCV(estimator=nb, method="sigmoid", cv=3, ensemble=False, n_jobs=1)
        try:
            cal.fit(X_pool, y)
            proba = cal.predict_proba(X_pool)
        except ValueError:
            return _random_fallback(N, B)
        col_idx = np.searchsorted(cal.classes_, y)
        cl = proba[np.arange(N), col_idx]
        return _multi_argmax(1.0 - cl, B)

    if method == "tree_depth_unpruned_sampling":
        dtc = DecisionTreeClassifier(min_samples_split=2, criterion="gini", random_state=42)
        dtc.fit(X_pool, y)
        depth = dtc.get_depth()
        if depth == 0:
            return _random_fallback(N, B)
        scores = (np.asarray(dtc.decision_path(X_pool).sum(axis=1)).ravel() - 1) / depth
        return _multi_argmax(scores, B)

    if method == "tree_depth_pruned_sampling":
        dtc = _fit_pruned_tree_fast(X_pool, y)
        if dtc is None or dtc.get_depth() == 0:
            return _random_fallback(N, B)
        depth = dtc.get_depth()
        scores = (np.asarray(dtc.decision_path(X_pool).sum(axis=1)).ravel() - 1) / depth
        return _multi_argmax(scores, B)

    if method == "disjunct_class_percentage_sampling":
        dtc = _fit_pruned_tree_fast(X_pool, y)
        if dtc is None:
            return _random_fallback(N, B)
        leaves = dtc.apply(X_pool)
        df_ly = pd.DataFrame({"leaf": leaves, "y": y})
        cnt_ly = df_ly.groupby(["leaf", "y"])["y"].transform("size").to_numpy(dtype=float)
        cnt_l = df_ly.groupby("leaf")["y"].transform("size").to_numpy(dtype=float)
        return _multi_argmax(1.0 - (cnt_ly / cnt_l), B)

    if method == "f1_sampling":
        classes = pd.unique(y)
        n_c = len(classes)
        n_feat = X_pool.shape[1]
        if n_c < 2:
            scores = np.full(N, np.nan, dtype=float)
        else:
            f1 = np.zeros(N, dtype=float)
            for c1, c2 in itertools.combinations(classes, 2):
                m1_mask = y == c1
                m2_mask = y == c2
                mask = m1_mask | m2_mask
                x1 = X_pool[m1_mask]
                x2 = X_pool[m2_mask]
                m1 = np.maximum(x1.min(axis=0), x2.min(axis=0))
                m2 = np.minimum(x1.max(axis=0), x2.max(axis=0))
                sub = X_pool[mask]
                f1[mask] += ((sub >= m1) & (sub <= m2)).sum(axis=1) / n_feat
            scores = f1 / (n_c - 1)
        return _multi_argmax(scores, B)

    if method in ("f2_sampling", "f3_sampling", "f4_sampling"):
        dot = _do_t_fast(X_pool, y)
        if method == "f2_sampling":
            scores = dot.min(axis=1)
        elif method == "f3_sampling":
            scores = dot.mean(axis=1)
        else:
            scores = dot.max(axis=1)
        return _multi_argmax(scores, B)

    raise ValueError(f"Unknown simple method: {method}")


def run_id_tu_for_dataset(ds: str, X: np.ndarray, y: np.ndarray, l0: int, budget: int,
                          batches: tuple[int, ...], methods: list[str], out_root: Path):
    todo = {}
    for meth in methods:
        bs = [B for B in batches if not csv_is_complete(out_csv_path(out_root, l0, B, ds, meth), expected_rows_for(budget, B))]
        if bs:
            todo[meth] = bs
    if not todo:
        return

    sim = lambda A, B_: 1.0 / (1.0 + pairwise_distances(A, B_, metric="euclidean"))
    results = {(meth, B): [] for meth, bs in todo.items() for B in bs}

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (tr, te) in enumerate(skf.split(X, y)):
        Xt, yt, l = init_labeled(X, y, tr, fold, l0)
        Xe, ye = X[te], y[te]
        u0 = np.delete(np.arange(len(yt)), l)
        P0 = Xt[u0]
        S0 = np.concatenate([sim(P0[i:i + 1000], P0).sum(axis=1) for i in range(0, len(u0), 1000)])
        SL0 = sim(P0, Xt[l]).sum(axis=1)

        for meth, bs in todo.items():
            is_tu = meth == "training_utility_sampling"
            for B in bs:
                np.random.seed(fold)
                lab = list(l)
                u = u0.copy()
                S = S0.copy()
                SL = SL0.copy()
                clf = SVC(probability=True).fit(Xt[lab], yt[lab])
                results[(meth, B)].append((ds, meth, fold, 0, cohen_kappa_score(ye, clf.predict(Xe))))
                for q in range(1, budget // B + 1):
                    if len(u) == 0:
                        break
                    if len(u) > B:
                        proba = clf.predict_proba(Xt[u])
                        if proba.shape[1] == 1:
                            mg = np.zeros(len(u), dtype=float)
                        else:
                            pp = -np.partition(-proba, 1, axis=1)
                            mg = pp[:, 0] - pp[:, 1]
                        v = (1.0 - mg) * (S / len(u))
                        if is_tu:
                            v = v / (SL / len(lab))
                        k = np.argpartition(-v, B - 1)[:B]
                    else:
                        k = np.arange(len(u))
                    new = u[k]
                    keep = np.ones(len(u), dtype=bool)
                    keep[k] = False
                    u = u[keep]
                    s = sim(Xt[u], Xt[new]).sum(axis=1) if len(u) else 0.0
                    S = S[keep] - s
                    SL = SL[keep] + s
                    lab.extend(new.tolist())
                    clf = SVC(probability=True).fit(Xt[lab], yt[lab])
                    results[(meth, B)].append((ds, meth, fold, q, cohen_kappa_score(ye, clf.predict(Xe))))

    for (meth, B), rows in results.items():
        write_rows_atomic(out_csv_path(out_root, l0, B, ds, meth), rows)


def run_usefulness_for_dataset(ds: str, X: np.ndarray, y: np.ndarray, l0: int, budget: int,
                               batches: tuple[int, ...], out_root: Path):
    meth = "usefulness_sampling"
    bs = [B for B in batches if not csv_is_complete(out_csv_path(out_root, l0, B, ds, meth), expected_rows_for(budget, B))]
    if not bs:
        return

    C = get_u_lib()
    results = {B: [] for B in bs}
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (tr, te) in enumerate(skf.split(X, y)):
        Xt, yt, l = init_labeled(X, y, tr, fold, l0)
        Xe, ye = X[te], y[te]
        u0 = np.delete(np.arange(len(yt)), l)
        P = Xt[u0]
        n, m = P.shape
        F = np.ascontiguousarray(P.T, dtype=np.float64)
        G = np.empty((n, n), dtype=np.float64)
        used = None
        whole = False

        for B in bs:
            np.random.seed(fold)
            lab = list(l)
            on = np.arange(n, dtype=np.int32)
            clf = SVC().fit(Xt[lab], yt[lab])
            results[B].append((ds, meth, fold, 0, cohen_kappa_score(ye, clf.predict(Xe))))
            for q in range(1, budget // B + 1):
                if len(on) == 0:
                    break
                if len(on) > B:
                    yp = clf.predict(P[on])
                    vals, y_cod, cnts = np.unique(yp, return_inverse=True, return_counts=True)
                    if len(vals) < 2:
                        scores = np.ones(len(on), dtype=np.float64)
                    else:
                        R = np.maximum(np.ptp(P[on], axis=0), 1e-8).astype(np.float64)
                        if used is None or not np.array_equal(R, used):
                            L_mask = np.full(n, -1, dtype=np.int32)
                            L_mask[on] = y_cod.astype(np.int32)
                            C.build(G, F, R, L_mask, n, m)
                            used = R
                            whole = (len(on) == n)
                        u_out = np.empty(len(on), dtype=np.float64)
                        tie_rows = np.empty(len(on), dtype=np.int32)
                        y_cod32 = np.ascontiguousarray(y_cod, dtype=np.int32)
                        on32 = np.ascontiguousarray(on, dtype=np.int32)
                        C.u_score(G, on32, y_cod32, len(on), n, u_out, tie_rows)
                        for a in np.flatnonzero(tie_rows):
                            row = G[on[a], on].copy()
                            row[a] = -1.0
                            ord_r = np.argsort(row)
                            ne_pos = int(np.argmax(y_cod[ord_r] != y_cod[a]))
                            if ne_pos > 1:
                                u_out[ord_r[1:ne_pos]] += 1.0
                        scores = 1.0 - (u_out / cnts[y_cod])
                    k = _multi_argmax(scores, B)
                else:
                    k = np.arange(len(on))
                lab.extend(u0[on[k]].tolist())
                on = np.delete(on, k)
                clf = SVC().fit(Xt[lab], yt[lab])
                results[B].append((ds, meth, fold, q, cohen_kappa_score(ye, clf.predict(Xe))))
            if not whole:
                used = None

    for B, rows in results.items():
        write_rows_atomic(out_csv_path(out_root, l0, B, ds, meth), rows)


def run_eer_for_dataset(ds: str, X: np.ndarray, y_raw: np.ndarray, l0: int, budget: int,
                        batches: tuple[int, ...], out_root: Path):
    meth = "expected_error_reduction"
    bs = [B for B in batches if not csv_is_complete(out_csv_path(out_root, l0, B, ds, meth), expected_rows_for(budget, B))]
    if not bs:
        return

    y = np.unique(y_raw, return_inverse=True)[1]
    results = {B: [] for B in bs}
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (tr, te) in enumerate(skf.split(X, y)):
        Xt, yt, l0_idx = init_labeled(X, y, tr, fold, l0)
        Xe, ye = X[te], y[te]
        u0 = np.delete(np.arange(len(yt)), l0_idx)

        for B in bs:
            lab = list(l0_idx)
            u = u0.copy()
            clf = SVC().fit(Xt[lab], yt[lab])
            results[B].append((ds, meth, fold, 0, cohen_kappa_score(ye, clf.predict(Xe))))
            for q in range(1, budget // B + 1):
                if len(u) == 0:
                    break
                if len(u) > B:
                    cl, yy = np.unique(yt[lab], return_inverse=True)
                    frac = 1.0 if len(u) <= max(60, 6 * B) else 0.02
                    o, _, _ = eer_select(Xt, np.array(lab, dtype=int), u, yy, len(cl), B, frac, 512, 1000 * fold + q)
                    lab.extend(u[o].tolist())
                    u = np.delete(u, o)
                else:
                    lab.extend(u.tolist())
                    u = np.array([], dtype=int)
                clf = SVC().fit(Xt[lab], yt[lab])
                results[B].append((ds, meth, fold, q, cohen_kappa_score(ye, clf.predict(Xe))))

    for B, rows in results.items():
        write_rows_atomic(out_csv_path(out_root, l0, B, ds, meth), rows)


def run_simple_method_for_dataset(ds: str, X: np.ndarray, y: np.ndarray, l0: int, budget: int,
                                  batches: tuple[int, ...], meth: str, out_root: Path):
    bs = [B for B in batches if not csv_is_complete(out_csv_path(out_root, l0, B, ds, meth), expected_rows_for(budget, B))]
    if not bs:
        return

    need_proba = (meth == "margin_sampling")
    results = {B: [] for B in bs}
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (tr, te) in enumerate(skf.split(X, y)):
        Xt, yt, l0_idx = init_labeled(X, y, tr, fold, l0)
        Xe, ye = X[te], y[te]
        u0 = np.delete(np.arange(len(yt)), l0_idx)
        P = Xt[u0]

        for B in bs:
            np.random.seed(fold)
            lab = list(l0_idx)
            on = np.arange(len(u0), dtype=int)
            clf = SVC(probability=need_proba).fit(Xt[lab], yt[lab])
            results[B].append((ds, meth, fold, 0, cohen_kappa_score(ye, clf.predict(Xe))))
            for q in range(1, budget // B + 1):
                if len(on) == 0:
                    break
                if len(on) > B:
                    k = score_simple_method(meth, clf, P[on], B)
                else:
                    k = np.arange(len(on))
                lab.extend(u0[on[k]].tolist())
                on = np.delete(on, k)
                clf = SVC(probability=need_proba).fit(Xt[lab], yt[lab])
                results[B].append((ds, meth, fold, q, cohen_kappa_score(ye, clf.predict(Xe))))

    for B, rows in results.items():
        write_rows_atomic(out_csv_path(out_root, l0, B, ds, meth), rows)


def _worker_task(task):
    csv_dir, out_root, ds, l0, budget, batches, methods = task
    t0 = time.time()
    df = pd.read_csv(Path(csv_dir) / f"{ds}.csv")
    X = df.iloc[:, :-1].to_numpy(dtype=float)
    y = df.iloc[:, -1].to_numpy()
    if not dataset_is_valid(X, y, l0, budget):
        return ds, l0, "skip", 0.0

    id_tu = [m for m in methods if m in ("density_weighted_sampling", "training_utility_sampling")]
    if id_tu:
        run_id_tu_for_dataset(ds, X, y, l0, budget, batches, id_tu, Path(out_root))

    if "usefulness_sampling" in methods:
        run_usefulness_for_dataset(ds, X, y, l0, budget, batches, Path(out_root))

    if "expected_error_reduction" in methods:
        run_eer_for_dataset(ds, X, y, l0, budget, batches, Path(out_root))

    simple = [m for m in methods if m not in ("density_weighted_sampling", "training_utility_sampling",
                                              "usefulness_sampling", "expected_error_reduction")]
    for meth in simple:
        run_simple_method_for_dataset(ds, X, y, l0, budget, batches, meth, Path(out_root))

    return ds, l0, "ok", time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv-dir", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--methods", nargs="+", default=ALL_UNSELECTED)
    ap.add_argument("--init-sizes", nargs="+", type=int, default=[100, 500, 1000])
    ap.add_argument("--batches", nargs="+", type=int, default=[1, 10, 25])
    ap.add_argument("--budget", type=int, default=50)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--datasets", nargs="+", default=None)
    args = ap.parse_args()

    csv_dir = Path(args.csv_dir)
    if args.datasets:
        ds_list = list(args.datasets)
    else:
        # Sort descending by file size so largest datasets start first and shards are balanced
        all_csvs = sorted(csv_dir.glob("*.csv"), key=lambda p: -p.stat().st_size)
        ds_list = [p.stem for p in all_csvs]

    if args.num_shards > 1:
        ds_list = [d for i, d in enumerate(ds_list) if i % args.num_shards == args.shard_idx]

    # Pre-compile shared libs once in parent before forking
    if "usefulness_sampling" in args.methods:
        get_u_lib()
    if "expected_error_reduction" in args.methods:
        get_eer_lib()

    tasks = []
    for ds in ds_list:
        for l0 in args.init_sizes:
            tasks.append((str(csv_dir), str(args.out_root), ds, l0, args.budget, tuple(args.batches), args.methods))

    t_start = time.time()
    print(f"Starting {len(tasks)} (dataset, L0) tasks | methods={len(args.methods)} | workers={args.workers} | shard={args.shard_idx}/{args.num_shards}", flush=True)
    if args.workers == 1:
        for i, task in enumerate(tasks, 1):
            ds, l0, st, dt = _worker_task(task)
            print(f"[{i}/{len(tasks)}] {ds} L0={l0} {st} {dt:.1f}s (total {time.time()-t_start:.1f}s)", flush=True)
    else:
        with Pool(args.workers) as pool:
            for i, (ds, l0, st, dt) in enumerate(pool.imap_unordered(_worker_task, tasks), 1):
                if st == "ok":
                    print(f"[{i}/{len(tasks)}] {ds} L0={l0} {dt:.1f}s (total {time.time()-t_start:.1f}s)", flush=True)
    print(f"DONE in {time.time()-t_start:.1f}s", flush=True)


if __name__ == "__main__":
    main()
