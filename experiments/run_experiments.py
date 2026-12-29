"""Multiprocessing active learning experiment runner with checkpoint validation and resume.

Executes or resumes stratified 5-fold pool-based active learning experiments
across initial labeled pool sizes (`L0 in {5, 100, 500, 1000}`), query batch
sizes (`B in {1, 5, 10, 25}`), and registered query strategies. Completed CSV
logs in `results_svc/` are automatically detected and skipped, while interrupted
or truncated CSV files are safely removed and re-executed.
"""

import argparse
import csv
import math
from multiprocessing import Pool
import os
from pathlib import Path
import sys
import traceback
import warnings

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["PYTHONWARNINGS"] = "ignore"
warnings.filterwarnings("ignore")

EXP_DIR = Path(__file__).resolve().parent
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm

from active_learning_experiment import ActiveLearningExperiment
import config

DEFAULT_REPO_ROOT = EXP_DIR.parent


def _init_worker() -> None:
    """Suppress redundant convergence/runtime warnings inside worker processes."""
    warnings.filterwarnings("ignore")


def get_results_subdir(results_root: Path, batch_size: int, initial_size: int) -> Path:
    """Return (and create if needed) the output folder for ``(initial_size, batch_size)``."""
    if initial_size == 5:
        results_dir = results_root / f"svc_batch{batch_size}"
    else:
        results_dir = results_root / f"init{initial_size}" / f"svc_batch{batch_size}"
    results_dir.mkdir(parents=True, exist_ok=True)
    return results_dir


def get_canonical_result_file(
    results_root: Path,
    dataset_file: str,
    classifier_name: str,
    query_strategy,
    batch_size: int,
    initial_size: int,
) -> Path:
    """Build the canonical CSV filename ``<dataset>_1x5_SVC_<strategy>.csv``."""
    results_dir = get_results_subdir(results_root, batch_size, initial_size)
    dataset_name = Path(dataset_file).stem
    filename = (
        "_".join(
            [
                dataset_name,
                f"{config.N_RUNS}x{config.N_SPLITS}",
                classifier_name,
                query_strategy.__name__,
            ]
        )
        + ".csv"
    )
    return results_dir / filename


def find_existing_result_file(
    results_root: Path,
    dataset_file: str,
    classifier_name: str,
    query_strategy,
    batch_size: int,
    initial_size: int,
) -> Path:
    """Locate an existing result CSV under either canonical or legacy batch-prefixed naming."""
    canonical = get_canonical_result_file(
        results_root, dataset_file, classifier_name, query_strategy, batch_size, initial_size
    )
    if canonical.exists():
        return canonical

    results_dir = canonical.parent
    dataset_name = Path(dataset_file).stem
    legacy = results_dir / (
        "_".join(
            [
                dataset_name,
                f"{config.N_RUNS}x{config.N_SPLITS}",
                classifier_name,
                f"batch{batch_size}",
                query_strategy.__name__,
            ]
        )
        + ".csv"
    )
    if legacy.exists():
        return legacy

    return canonical


def inspect_dataset(dataset_file: str, batch_size: int, initial_size: int):
    """Check whether every training fold has enough instances for ``max(L0, c) + budget``."""
    data = pd.read_csv(dataset_file)
    X = data.iloc[:, :-1].to_numpy()
    y = data.iloc[:, -1].to_numpy()

    n_classes = len(np.unique(y))
    effective_init = max(initial_size, n_classes)
    total_queries = config.QUERIES_BY_INIT[initial_size]
    n_queries = total_queries // batch_size

    skf = StratifiedKFold(
        n_splits=config.N_SPLITS,
        shuffle=True,
        random_state=config.RANDOM_STATE,
    )

    total_rows = 0
    for train_index, _ in skf.split(X, y):
        train_size = len(train_index)
        if train_size < effective_init + total_queries:
            return False, 0

        pool_size = train_size - effective_init
        executed_queries = min(n_queries, math.ceil(pool_size / batch_size))
        total_rows += 1 + executed_queries

    return True, total_rows * config.N_RUNS


def csv_is_complete(result_file: Path, expected_rows: int) -> bool:
    """Validate that a result CSV contains all expected folds and contiguous query indices."""
    if not result_file.exists() or result_file.stat().st_size == 0:
        return False

    required_columns = {
        "time",
        "dataset",
        "classifier",
        "method",
        "run",
        "fold",
        "query",
        "kappa",
    }

    try:
        with open(result_file, "r", newline="", encoding="utf-8") as file:
            reader = csv.DictReader(file)
            if reader.fieldnames is None or not required_columns.issubset(
                set(reader.fieldnames)
            ):
                return False
            rows = list(reader)

        if len(rows) != expected_rows:
            return False

        df = pd.DataFrame(rows)
        df["run"] = df["run"].astype(int)
        df["fold"] = df["fold"].astype(int)
        df["query"] = df["query"].astype(int)
        df["kappa"] = df["kappa"].astype(float)

        if df["kappa"].isna().any() or df.duplicated(subset=["run", "fold", "query"]).any():
            return False

        for (_, _), group in df.groupby(["run", "fold"]):
            queries = sorted(group["query"].tolist())
            if not queries or queries[0] != 0:
                return False
            if queries != list(range(queries[-1] + 1)):
                return False

        return True
    except Exception:
        return False


def resolve_methods(initial_size: int, method_names=None, all_methods: bool = False):
    """Resolve the list of query strategy callables to execute."""
    base_methods = (
        config.ALL_SAMPLING_METHODS
        if (initial_size == 5 or all_methods)
        else config.TOP_SAMPLING_METHODS
    )
    if not method_names:
        return base_methods

    all_known = {
        fn.__name__: fn
        for fn in list(config.ALL_SAMPLING_METHODS) + list(config.TOP_SAMPLING_METHODS)
    }
    selected = []
    for name in method_names:
        if name not in all_known:
            raise ValueError(f"Unknown query strategy '{name}' in config.py.")
        selected.append(all_known[name])
    return selected


def prepare_experiments(
    datasets_dir: Path,
    results_root: Path,
    batch_size: int,
    initial_size: int,
    method_names=None,
    all_methods: bool = False,
):
    """Scan ``datasets_dir`` and partition pending runs into incomplete repairs vs. new jobs."""
    datasets = sorted(str(file) for file in datasets_dir.glob("*.csv"))
    if not datasets:
        raise RuntimeError(f"No CSV datasets found in {datasets_dir}.")

    classifier_name = "SVC"
    repair_jobs = []
    new_jobs = []
    valid_datasets = 0
    methods = resolve_methods(initial_size, method_names, all_methods=all_methods)

    for dataset_file in datasets:
        is_valid, expected_rows = inspect_dataset(dataset_file, batch_size, initial_size)
        if not is_valid:
            continue

        valid_datasets += 1
        for query_strategy in methods:
            existing_file = find_existing_result_file(
                results_root,
                dataset_file,
                classifier_name,
                query_strategy,
                batch_size,
                initial_size,
            )
            if csv_is_complete(existing_file, expected_rows):
                continue

            job = (
                str(results_root),
                dataset_file,
                classifier_name,
                query_strategy,
                batch_size,
                initial_size,
                str(existing_file),
            )
            if existing_file.exists():
                repair_jobs.append(job)
            else:
                new_jobs.append(job)

    return repair_jobs, new_jobs, valid_datasets, len(datasets), methods


def run_experiment(args):
    """Worker entry point executing a single ``(dataset, strategy, L0, B)`` configuration."""
    (
        results_root_str,
        dataset_file,
        classifier_name,
        query_strategy,
        batch_size,
        initial_size,
        _,
    ) = args
    results_root = Path(results_root_str)
    estimator = config.CLASSIFIER_DICT[classifier_name]
    results_dir = get_results_subdir(results_root, batch_size, initial_size)
    total_queries = config.QUERIES_BY_INIT[initial_size]
    n_queries = total_queries // batch_size

    try:
        experiment = ActiveLearningExperiment(
            dataset_file,
            estimator=estimator,
            query_strategy=query_strategy,
            n_queries=n_queries,
            n_runs=config.N_RUNS,
            n_folds=config.N_SPLITS,
            initial_labeled_size=initial_size,
            batch_size=batch_size,
            results_dir=str(results_dir),
            random_state=config.RANDOM_STATE,
            estimator_name=classifier_name,
        )
        experiment.run_strategy()
        return (True, dataset_file, query_strategy.__name__, batch_size, "")
    except Exception:
        return (
            False,
            dataset_file,
            query_strategy.__name__,
            batch_size,
            traceback.format_exc(),
        )


def run_jobs_and_report(jobs, desc: str, n_workers: int):
    """Dispatch jobs across a multiprocessing worker pool with live progress reporting."""
    failures = []
    with Pool(n_workers, initializer=_init_worker) as pool:
        for ok, dataset_file, method_name, batch, error in tqdm(
            pool.imap_unordered(run_experiment, jobs),
            total=len(jobs),
            desc=desc,
        ):
            if not ok:
                failures.append((dataset_file, method_name, batch, error))
                print(f"[ERROR] {Path(dataset_file).stem} | {method_name} | batch{batch}")
    return failures


def save_failure_log(failures, log_dir: Path, batch_size: int, initial_size: int) -> None:
    """Persist worker stack traces to ``experiments/logs/`` if any task failed."""
    if not failures:
        return
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / f"failures_init{initial_size}_batch{batch_size}.log"
    with open(log_path, "w", encoding="utf-8") as file:
        for dataset_file, method_name, batch, error in failures:
            file.write(
                f"{'=' * 70}\n{Path(dataset_file).stem} | {method_name} | batch{batch}\n"
            )
            file.write(error + "\n")
    print(f"\n{len(failures)} failure(s) logged to: {log_path}")


def execute_single_setup(
    datasets_dir: Path,
    results_root: Path,
    log_dir: Path,
    batch_size: int,
    initial_size: int,
    n_workers: int,
    method_names=None,
    all_methods: bool = False,
) -> None:
    """Prepare, repair, and execute all pending tasks for one ``(L0, B)`` setup."""
    total_queries = config.QUERIES_BY_INIT[initial_size]
    repair_jobs, new_jobs, valid_ds, total_ds, methods = prepare_experiments(
        datasets_dir=datasets_dir,
        results_root=results_root,
        batch_size=batch_size,
        initial_size=initial_size,
        method_names=method_names,
        all_methods=all_methods,
    )
    results_dir = get_results_subdir(results_root, batch_size, initial_size)
    existing_csvs = len(list(results_dir.glob("*.csv")))

    print()
    print("=" * 72)
    print(
        f"SVC EXPERIMENT | L0 = {initial_size} | BATCH = {batch_size} | BUDGET = {total_queries}"
    )
    print("=" * 72)
    print(f"Strategies:       {len(methods)}")
    print(
        f"Eligible datasets:{valid_ds}/{total_ds} (min {initial_size + total_queries} train instances)"
    )
    print(f"Workers:          {n_workers} (CPU cores: {os.cpu_count()})")
    print(f"Output directory: {results_dir}")
    print(f"Existing CSVs:    {existing_csvs}")
    print(f"Incomplete CSVs:  {len(repair_jobs)}")
    print(f"Pending new CSVs: {len(new_jobs)}")
    print("=" * 72)

    all_failures = []

    if repair_jobs:
        print("\nRepairing incomplete CSV files...")
        for job in repair_jobs:
            stale_path = Path(job[-1])
            if stale_path.exists():
                stale_path.unlink()
        all_failures.extend(
            run_jobs_and_report(
                repair_jobs,
                desc=f"Repair L0={initial_size} B={batch_size}",
                n_workers=n_workers,
            )
        )

    if new_jobs:
        print("\nRunning pending experiments...")
        all_failures.extend(
            run_jobs_and_report(
                new_jobs,
                desc=f"New L0={initial_size} B={batch_size}",
                n_workers=n_workers,
            )
        )

    if not repair_jobs and not new_jobs:
        print("\nAll CSV results for this configuration are already complete.")

    save_failure_log(all_failures, log_dir, batch_size, initial_size)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run or resume stratified 5-fold pool-based active learning experiments."
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=DEFAULT_REPO_ROOT,
        help="Path to the repository root directory.",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="Override output root directory (default: <repo-root>/results_svc).",
    )
    parser.add_argument(
        "--initial-sizes",
        "--initial-size",
        dest="initial_sizes",
        type=int,
        nargs="+",
        default=config.INITIAL_SIZES,
        choices=config.INITIAL_SIZES,
        help="Initial labeled set sizes L0 (default: 5 100 500 1000).",
    )
    parser.add_argument(
        "--batches",
        "--batch",
        dest="batches",
        type=int,
        nargs="+",
        default=config.BATCH_SIZES,
        choices=config.BATCH_SIZES,
        help="Query batch sizes B (default: 1 5 10 25).",
    )
    parser.add_argument(
        "--methods",
        type=str,
        nargs="+",
        default=None,
        help="Optional subset of strategy function names (e.g., hier_kdn_sampling max_herding_sampling).",
    )
    parser.add_argument(
        "--all-methods",
        action="store_true",
        help="Evaluate all 29 strategies even when L0 >= 100.",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=min(config.N_WORKERS, max(1, (os.cpu_count() or 4))),
        help="Number of parallel worker processes.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    repo_root = args.repo_root.resolve()
    datasets_dir = repo_root / "datasets" / "csv"
    results_root = (
        args.results_dir.resolve()
        if args.results_dir is not None
        else (repo_root / "results_svc")
    )
    log_dir = EXP_DIR / "logs"

    for init_size in args.initial_sizes:
        for batch_size in args.batches:
            execute_single_setup(
                datasets_dir=datasets_dir,
                results_root=results_root,
                log_dir=log_dir,
                batch_size=batch_size,
                initial_size=init_size,
                n_workers=args.workers,
                method_names=args.methods,
                all_methods=args.all_methods,
            )
