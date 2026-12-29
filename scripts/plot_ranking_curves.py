"""Plot mean Cohen's kappa ranking curves across query budgets.

Generates per-batch ranking trajectory plots over query iterations for all
evaluated initial labeled pool sizes (`L0 in {5, 100, 500, 1000}`) and batch
sizes (`B in {1, 5, 10, 25}`), automatically evaluating all strategies present
in each `results_svc/` subfolder and excluding the 10 lowest-ceiling datasets
in the cold-start regime (`L0 = 5`).
"""

import argparse
from pathlib import Path
import re
import sys
import warnings

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = REPO_ROOT / "experiments"
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import colorcet as cc
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

import config

SMOOTHING_WINDOW = {
    1: 1,
    5: 5,
    10: 3,
    25: 1,
}

METHODS = list(config.METHOD_ABBR.keys())
COLOR_LIST = sns.color_palette(cc.glasbey_dark, n_colors=len(METHODS))
COLOR_DICT = dict(zip(METHODS, COLOR_LIST))
COLOR_DICT["random_sampling"] = "firebrick"


def get_hm_type(method: str) -> str:
    """Return the taxonomy group identifier of ``method``."""
    if method == "random_sampling":
        return "baseline"
    if method in config.CLASSIC_METHODS:
        return "classic"
    if method in config.NEIGHBORHOOD_METHODS:
        return "neighborhood"
    if method in config.LIKELIHOOD_METHODS:
        return "likelihood"
    if method in config.FEATURE_METHODS:
        return "feature"
    if method in config.TREE_METHODS:
        return "tree"
    if method in config.CLASS_BALANCE_METHODS:
        return "class-balance"
    raise ValueError(f"Unclassified strategy: {method}")


def get_style(method: str) -> str:
    """Return matplotlib line/marker style encoding the taxonomy family of ``method``."""
    if method == "random_sampling":
        return "--"
    if method in config.CLASSIC_METHODS:
        return "-"
    if method in config.NEIGHBORHOOD_METHODS:
        return "^-"
    if method in config.LIKELIHOOD_METHODS:
        return "s-"
    if method in config.FEATURE_METHODS:
        return "*-"
    if method in config.TREE_METHODS:
        return "h-"
    return "d-"


def get_results_subdir(results_root: Path, batch_size: int, initial_size: int) -> Path:
    """Return the CSV folder corresponding to ``(initial_size, batch_size)``."""
    if initial_size == 5:
        return results_root / f"svc_batch{batch_size}"
    return results_root / f"init{initial_size}" / f"svc_batch{batch_size}"


def get_output_subdir(output_root: Path, initial_size: int) -> Path:
    """Return the output figure folder corresponding to ``initial_size``."""
    if initial_size == 5:
        return output_root
    return output_root / f"init{initial_size}"


def load_results(results_root: Path, batch_size: int, initial_size: int):
    """Load and validate all SVC result CSVs available in ``(initial_size, batch_size)``."""
    results_dir = get_results_subdir(results_root, batch_size, initial_size)

    print()
    print("=" * 75)
    print(f"L0 = {initial_size} | BATCH = {batch_size}")
    print("=" * 75)
    print(f"Directory: {results_dir}")

    if not results_dir.exists():
        print("Directory not found.")
        return None

    frames = []
    for csv_file in sorted(results_dir.glob("*.csv")):
        match = re.match(r"(.+)_1x5_SVC_(.+)\.csv", csv_file.name)
        if not match:
            continue
        dataset, method = match.groups()
        method = re.sub(r"^batch\d+_", "", method)
        if method not in config.METHOD_ABBR:
            continue
        try:
            df = pd.read_csv(csv_file, usecols=["fold", "query", "kappa"])
            if df.empty:
                continue
            frames.append(
                df.assign(dataset=dataset, classifier="SVC", method=method)
            )
        except Exception as exc:
            print(f"[SKIPPED] {csv_file.name}: {exc}")

    if not frames:
        print("No valid CSV files found.")
        return None

    results_df = pd.concat(frames, ignore_index=True)
    results_df["query"] = pd.to_numeric(results_df["query"], errors="coerce")
    results_df["kappa"] = pd.to_numeric(results_df["kappa"], errors="coerce")
    results_df = results_df.dropna(subset=["query", "kappa"])

    found_methods = sorted(results_df["method"].unique())
    if initial_size != 5:
        expected_steps = config.QUERIES_BY_INIT[initial_size] // batch_size + 1
        counts = results_df.groupby(["dataset", "fold", "method"]).size().unstack()
        complete_folds = counts.index[(counts == expected_steps).all(axis=1)]
        results_df = (
            results_df.set_index(["dataset", "fold"])
            .loc[complete_folds]
            .reset_index()
        )
    else:
        ds_method_counts = results_df.groupby("dataset")["method"].nunique()
        valid_datasets = ds_method_counts[ds_method_counts == len(found_methods)].index
        results_df = results_df[results_df["dataset"].isin(valid_datasets)].copy()

    print(f"Datasets matched:   {results_df['dataset'].nunique()}")
    print(f"Strategies matched: {len(found_methods)}")

    return results_df


def remove_worst_datasets(
    results_df: pd.DataFrame, initial_size: int, remove_n: int = 10
):
    """Discard the ``remove_n`` datasets with lowest maximum AULC in cold-start (`L0 = 5`)."""
    if initial_size != 5 or remove_n <= 0 or results_df["dataset"].nunique() <= 15:
        return results_df.copy(), []

    results_df = results_df.sort_values(["dataset", "method", "fold", "query"])
    trapz_fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

    datasets_to_rm = (
        results_df.groupby(["dataset", "method", "fold"])
        .kappa.apply(trapz_fn)
        .groupby(["dataset", "method"])
        .mean()
        .groupby("dataset")
        .max()
        .sort_values()
        .head(remove_n)
        .index
    )

    filtered = results_df[~results_df["dataset"].isin(datasets_to_rm)].copy()
    return filtered, list(datasets_to_rm)


def get_avg_ranks(results_df: pd.DataFrame) -> pd.Series:
    """Compute per-iteration mean rank of 5-fold mean Cohen's kappa across datasets."""
    avg_kappa = (
        results_df.groupby(["classifier", "method", "query", "dataset"])
        .kappa.mean()
    )
    ranks_df = avg_kappa.to_frame(name="kappa")
    ranks_df["rank"] = ranks_df.groupby(["query", "dataset"]).kappa.rank(
        ascending=False
    )
    return ranks_df.groupby(["classifier", "method", "query"])["rank"].mean()


def plot_learning_curves(avg_ranks_df: pd.Series, batch_size: int, initial_size: int):
    """Render mean rank trajectory plot with strategies sorted by area under rank curve."""
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.grid(True)
    ax.invert_yaxis()

    max_q = config.QUERIES_BY_INIT.get(initial_size, 50)
    step_x = 10 if max_q == 100 else 5

    ax.set_xticks(np.arange(0, max_q + 1, step_x))
    ax.set_xlim(0, int(max_q * 1.1))
    ax.set_xlabel("Queries ($t$)")
    ax.set_ylabel(r"Mean $\bar{\kappa}$ rank")

    if "SVC" not in avg_ranks_df.index:
        plt.close(fig)
        return None

    clf_ranks = avg_ranks_df.loc["SVC"]
    auc_scores = {}
    trapz_fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz

    for method, data in clf_ranks.groupby("method", sort=False):
        data = data.sort_index(level="query")
        temp = data.reset_index(name="rank").sort_values("query")

        window = SMOOTHING_WINDOW[batch_size]
        smoothed = (
            temp["rank"]
            .rolling(window=window, min_periods=1)
            .mean()
            .to_numpy()
        )

        label = config.METHOD_ABBR[method]
        auc_scores[label] = trapz_fn(smoothed)

        queries = temp["query"].astype(int).to_numpy()
        x = queries * batch_size

        ax.plot(
            x,
            smoothed,
            get_style(method),
            label=label,
            color=COLOR_DICT[method],
            markevery=(0.3, 0.2),
            linewidth=(
                0.5 if get_hm_type(method) not in ["classic", "baseline"] else 1.5
            ),
        )

    handles, labels = ax.get_legend_handles_labels()
    label_to_handle = dict(zip(labels, handles))
    sorted_labels = [
        lbl for lbl in sorted(auc_scores, key=auc_scores.get) if lbl in label_to_handle
    ]

    ax.legend(
        [label_to_handle[lbl] for lbl in sorted_labels],
        sorted_labels,
        loc="upper right",
        bbox_to_anchor=(1.22, 1.01),
        ncols=1,
        prop={"size": 7.5 if len(sorted_labels) > 15 else 8},
        framealpha=1,
    )
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Plot mean Cohen's kappa ranking curves across query budgets."
    )
    parser.add_argument(
        "--initial-sizes",
        "--initial-size",
        dest="initial_sizes",
        type=int,
        nargs="+",
        default=config.INITIAL_SIZES,
        choices=config.INITIAL_SIZES,
        help="Initial labeled pool sizes L0 (default: 5 100 500 1000).",
    )
    parser.add_argument(
        "--batches",
        type=int,
        nargs="+",
        default=config.BATCH_SIZES,
        choices=config.BATCH_SIZES,
        help="Query batch sizes B (default: 1 5 10 25).",
    )
    parser.add_argument(
        "--remove-worst",
        type=int,
        default=10,
        help="Number of lowest-ceiling datasets excluded in cold-start L0=5 (default: 10).",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=REPO_ROOT / "results_svc",
        help="Root directory containing SVC CSV results (default: results_svc).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "figures" / "ranking_curves",
        help="Directory to save ranking curve figures.",
    )
    parser.add_argument(
        "--save-eps",
        action="store_true",
        help="Also export vector .eps figures alongside 300-DPI .png files.",
    )
    args = parser.parse_args()

    for initial_size in args.initial_sizes:
        plot_dir = get_output_subdir(args.output_dir, initial_size)
        plot_dir.mkdir(parents=True, exist_ok=True)

        for batch_size in args.batches:
            results_df = load_results(args.results_dir, batch_size, initial_size)
            if results_df is None or results_df.empty:
                continue

            results_df, _ = remove_worst_datasets(
                results_df, initial_size, args.remove_worst
            )
            avg_ranks_df = get_avg_ranks(results_df)
            fig = plot_learning_curves(avg_ranks_df, batch_size, initial_size)
            if fig is None:
                continue

            suffix = f"_init{initial_size}" if initial_size != 5 else ""
            output_base = plot_dir / f"ranking_curve_SVC_batch{batch_size}{suffix}"

            fig.savefig(f"{output_base}.png", dpi=300, bbox_inches="tight")
            if args.save_eps:
                fig.savefig(f"{output_base}.eps", format="eps", bbox_inches="tight")
            plt.close(fig)
            print(f"Saved: {output_base}.png")
