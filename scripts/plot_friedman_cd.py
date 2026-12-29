"""Generate Friedman-Nemenyi Critical Difference (CD) diagrams and rank summaries.

Computes trapezoidal AULC scores from the raw CSV logs in ``results_svc/``,
performs the non-parametric Friedman test, renders Nemenyi post-hoc Critical
Difference diagrams (Demsar, 2006), and exports summary CSV tables across
batch sizes (`B`) and initial labeled pool sizes (`L0`).
"""

import argparse
import math
from pathlib import Path
import re
import sys
import warnings

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parent.parent
EXP_DIR = REPO_ROOT / "experiments"
if str(EXP_DIR) not in sys.path:
    sys.path.insert(0, str(EXP_DIR))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, studentized_range

import config

ABBR = dict(config.METHOD_ABBR)
ABBR.update(
    {
        "expected_error_reduction": r"$\mathrm{EER}_{ent}$",
        "tree_depth_unpruned_sampling": r"$\mathrm{TD}_u$",
        "tree_depth_pruned_sampling": r"$\mathrm{TD}_p$",
    }
)


def compute_cd_nemenyi(k: int, n_obs: int, alpha: float = 0.05) -> float:
    """Compute Demsar's (2006) Critical Difference for Nemenyi two-tailed post-hoc test."""
    q_alpha = studentized_range.ppf(1.0 - alpha, k, np.inf) / np.sqrt(2.0)
    return float(q_alpha * np.sqrt(k * (k + 1.0) / (6.0 * n_obs)))


def find_maximal_cliques(mean_ranks: pd.Series, cd: float):
    """Identify maximal contiguous groups of strategies within one Critical Difference."""
    ranks = mean_ranks.values
    k = len(ranks)
    cliques = []
    for i in range(k):
        j = i
        while j + 1 < k and (ranks[j + 1] - ranks[i]) <= cd + 1e-9:
            j += 1
        if j > i:
            is_sub = any(prev_i <= i and j <= prev_j for prev_i, prev_j in cliques)
            if not is_sub:
                cliques.append((i, j))
    return cliques


def load_observations(
    results_root: Path,
    batch_size: int,
    initial_size: int = 5,
    classifier: str = "SVC",
    remove_n_worst: int = 10,
    by_fold: bool = True,
    max_queries: int = None,
):
    """Load trapezoidal AULC matrix (observations x strategies) from ``results_svc/``."""
    folder = (
        results_root / f"svc_batch{batch_size}"
        if initial_size == 5
        else results_root / f"init{initial_size}" / f"svc_batch{batch_size}"
    )

    if not folder.exists():
        print(f"Directory not found: {folder}")
        return pd.DataFrame(), [], 0

    dfs = []
    for csv_path in sorted(folder.glob("*.csv")):
        match = re.match(rf"(.+)_1x5_{classifier}_(.+)\.csv", csv_path.name)
        if not match:
            continue
        dataset, method = match.groups()
        method = re.sub(r"^batch\d+_", "", method)
        if method not in config.METHOD_ABBR:
            continue
        try:
            df = pd.read_csv(csv_path, usecols=["fold", "query", "kappa"])
            if not df.empty:
                dfs.append(df.assign(dataset=dataset, method=method))
        except Exception:
            continue

    if not dfs:
        return pd.DataFrame(), [], 0

    results_df = pd.concat(dfs, ignore_index=True)
    results_df = results_df.sort_values(["dataset", "method", "fold", "query"])

    if initial_size != 5:
        expected_steps = config.QUERIES_BY_INIT[initial_size] // batch_size + 1
        counts = results_df.groupby(["dataset", "fold", "method"]).size().unstack()
        complete_folds = counts.index[(counts == expected_steps).all(axis=1)]
        results_df = (
            results_df.set_index(["dataset", "fold"])
            .loc[complete_folds]
            .reset_index()
        )

    if max_queries is not None and max_queries > 0:
        results_df["step"] = results_df.groupby(["dataset", "method", "fold"]).cumcount()
        max_steps = max(2, max_queries // batch_size)
        results_df = results_df[results_df["step"] <= max_steps]

    trapz_fn = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    alp_df = (
        results_df.groupby(["dataset", "method", "fold"])["kappa"]
        .apply(trapz_fn)
        .rename("ALP")
        .reset_index()
    )

    total_methods = alp_df["method"].nunique()
    ds_method_counts = alp_df.groupby("dataset")["method"].nunique()
    valid_datasets = ds_method_counts[ds_method_counts == total_methods].index
    alp_df = alp_df[alp_df["dataset"].isin(valid_datasets)]

    removed_datasets = []
    if remove_n_worst > 0 and alp_df["dataset"].nunique() > remove_n_worst:
        datasets_to_rm = (
            alp_df.groupby(["dataset", "method"])["ALP"]
            .mean()
            .groupby("dataset")
            .max()
            .sort_values()
            .head(remove_n_worst)
            .index
        )
        removed_datasets = list(datasets_to_rm)
        alp_df = alp_df[~alp_df["dataset"].isin(datasets_to_rm)]

    n_datasets = alp_df["dataset"].nunique()

    if by_fold:
        observations_df = alp_df.pivot(
            index=["dataset", "fold"], columns="method", values="ALP"
        ).dropna(axis=0, how="any")
    else:
        observations_df = (
            alp_df.groupby(["dataset", "method"])["ALP"]
            .mean()
            .unstack("method")
            .dropna(axis=0, how="any")
        )

    return observations_df, removed_datasets, n_datasets


def draw_cd_diagram(ax, mean_ranks: pd.Series, cd: float, title: str = "") -> None:
    """Draw a Demsar Critical Difference diagram onto matplotlib Axes ``ax``."""
    mean_ranks = mean_ranks.sort_values(ascending=True)
    k = len(mean_ranks)
    methods = list(mean_ranks.index)
    ranks = mean_ranks.values

    n_right = math.ceil(k / 2.0)
    n_left = k - n_right

    cliques = find_maximal_cliques(mean_ranks, cd)
    n_cliques = len(cliques)

    y_axis = 1.0
    y_cd = 1.45
    clique_start_y = 0.68
    clique_step_y = 0.22
    label_start_y = clique_start_y - max(1, n_cliques) * clique_step_y - 0.25
    label_step_y = 0.36

    n_rows = max(n_right, n_left)
    y_min = label_start_y - n_rows * label_step_y - 0.4
    y_max = 2.05

    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(y_min, y_max)
    ax.axis("off")

    x0, x1 = 0.22, 0.78

    def rank_to_x(r):
        return x0 + (k - r) / max(1.0, (k - 1.0)) * (x1 - x0)

    ax.plot([x0, x1], [y_axis, y_axis], color="black", lw=1.2)

    tick_step = 1 if k <= 30 else 2
    ticks = sorted(set(list(range(1, k + 1, tick_step)) + [1, k]))
    for t in ticks:
        xt = rank_to_x(t)
        ax.plot([xt, xt], [y_axis, y_axis + 0.08], color="black", lw=1.0)
        ax.text(
            xt, y_axis + 0.13, f"{t}", ha="center", va="bottom", fontsize=8.5, color="black"
        )

    cd_width = (cd / max(1.0, (k - 1.0))) * (x1 - x0)
    x_cd_start = x0
    x_cd_end = min(x1, x0 + cd_width)
    ax.plot([x_cd_start, x_cd_end], [y_cd, y_cd], color="black", lw=1.8)
    ax.plot([x_cd_start, x_cd_start], [y_cd - 0.06, y_cd + 0.06], color="black", lw=1.4)
    ax.plot([x_cd_end, x_cd_end], [y_cd - 0.06, y_cd + 0.06], color="black", lw=1.4)
    ax.text(
        (x_cd_start + x_cd_end) / 2.0,
        y_cd + 0.10,
        f"CD = {cd:.2f}",
        ha="center",
        va="bottom",
        fontsize=9,
        color="black",
    )

    if title:
        ax.text(
            0.5,
            y_max - 0.05,
            title,
            ha="center",
            va="top",
            fontsize=11,
            fontweight="bold",
            color="black",
        )

    for idx_c, (i, j) in enumerate(cliques):
        yc = clique_start_y - idx_c * clique_step_y
        xi = rank_to_x(ranks[i])
        xj = rank_to_x(ranks[j])
        ax.plot([xj, xi], [yc, yc], color="black", lw=3.0, solid_capstyle="butt")

    for idx in range(n_right):
        m = methods[idx]
        r = ranks[idx]
        xm = rank_to_x(r)
        ym = label_start_y - idx * label_step_y
        label = ABBR.get(m, m)

        ax.plot([xm, xm], [y_axis, ym], color="black", lw=0.7, ls="-")
        ax.plot([xm, x1 + 0.03], [ym, ym], color="black", lw=0.7, ls="-")
        ax.plot(xm, y_axis, "o", color="black", markersize=3.5)
        ax.text(
            x1 + 0.04, ym, f"{r:.2f}  {label}", ha="left", va="center", fontsize=9, color="black"
        )

    for idx_l in range(n_left):
        idx = k - 1 - idx_l
        m = methods[idx]
        r = ranks[idx]
        xm = rank_to_x(r)
        ym = label_start_y - idx_l * label_step_y
        label = ABBR.get(m, m)

        ax.plot([xm, xm], [y_axis, ym], color="black", lw=0.7, ls="-")
        ax.plot([x0 - 0.03, xm], [ym, ym], color="black", lw=0.7, ls="-")
        ax.plot(xm, y_axis, "o", color="black", markersize=3.5)
        ax.text(
            x0 - 0.04, ym, f"{label}  {r:.2f}", ha="right", va="center", fontsize=9, color="black"
        )


def run_friedman_analysis(
    results_root: Path,
    output_root: Path,
    batches=(1, 5, 10, 25),
    initial_size: int = 5,
    classifier: str = "SVC",
    remove_n_worst: int = 10,
    by_fold: bool = True,
    max_queries: int = None,
    alpha: float = 0.05,
    save_eps: bool = False,
    save_csv: bool = False,
) -> None:
    """Run Friedman-Nemenyi analysis and export CD figures for ``initial_size``."""
    eff_rm = remove_n_worst if initial_size == 5 else 0
    mode_tag = "byfold" if by_fold else "bydataset"
    suffix = f"{classifier}_{mode_tag}_init{initial_size}_rm{eff_rm}"
    out_dir = output_root / suffix
    out_dir.mkdir(parents=True, exist_ok=True)

    all_ranks = {}
    fig_grid, axes_grid = plt.subplots(2, 2, figsize=(18, 15), dpi=300)
    axes_flat = axes_grid.flatten()

    for idx_b, b in enumerate(batches):
        obs_df, _, n_ds = load_observations(
            results_root=results_root,
            batch_size=b,
            initial_size=initial_size,
            classifier=classifier,
            remove_n_worst=eff_rm,
            by_fold=by_fold,
            max_queries=max_queries,
        )
        if obs_df.empty:
            print(f"[L0={initial_size} | Batch {b}] Insufficient observations.")
            continue

        n_obs, k = obs_df.shape
        ranks_df = obs_df.rank(axis=1, ascending=False, method="average")
        mean_ranks = ranks_df.mean(axis=0).sort_values(ascending=True)
        all_ranks[f"batch_{b}"] = mean_ranks

        stat, p_val = friedmanchisquare(*[obs_df[col].values for col in obs_df.columns])
        cd = compute_cd_nemenyi(k=k, n_obs=n_obs, alpha=alpha)

        print("=" * 75)
        print(
            f"BATCH {b} ({classifier}) | L0={initial_size} | Datasets={n_ds} (N={n_obs}) | k={k} strategies"
        )
        print(f"Friedman chi2 = {stat:.2f} | p-value = {p_val:.2e} | CD = {cd:.2f}")
        print("-" * 75)
        for pos, (m, r_val) in enumerate(mean_ranks.head(13).items(), 1):
            print(
                f"  {pos:2d}. {ABBR.get(m, m):18s} ({m:35s}) -> Mean Rank: {r_val:.2f}"
            )

        fig_single, ax_single = plt.subplots(figsize=(10, 7.5), dpi=300)
        title_str = (
            f"Batch {b} - {classifier} (L0={initial_size} | {n_ds} datasets, N={n_obs} | CD={cd:.2f})"
        )
        draw_cd_diagram(ax_single, mean_ranks, cd, title=title_str)
        plt.tight_layout()
        fig_single.savefig(
            out_dir / f"friedman_cd_batch{b}.png", dpi=300, bbox_inches="tight"
        )
        if save_eps:
            fig_single.savefig(
                out_dir / f"friedman_cd_batch{b}.eps", format="eps", bbox_inches="tight"
            )
        plt.close(fig_single)

        if idx_b < 4:
            draw_cd_diagram(axes_flat[idx_b], mean_ranks, cd, title=title_str)

    if all_ranks:
        plt.tight_layout()
        fig_grid.savefig(
            out_dir / f"friedman_cd_all_batches_{suffix}.png",
            dpi=300,
            bbox_inches="tight",
        )
        if save_eps:
            fig_grid.savefig(
                out_dir / f"friedman_cd_all_batches_{suffix}.eps",
                format="eps",
                bbox_inches="tight",
            )
        plt.close(fig_grid)

        if save_csv:
            ranks_table = pd.DataFrame(all_ranks)
            ranks_table["mean_across_batches"] = ranks_table.mean(axis=1)
            ranks_table = ranks_table.sort_values("mean_across_batches", ascending=True)
            ranks_table.to_csv(out_dir / f"friedman_ranks_summary_{suffix}.csv")

        print(f"\nSaved CD diagrams to: {out_dir}")
    else:
        plt.close(fig_grid)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run Friedman-Nemenyi statistical tests and plot Critical Difference diagrams."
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
        default=REPO_ROOT / "figures" / "friedman_cd",
        help="Directory to save Critical Difference diagrams.",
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
        "--classifier",
        type=str,
        default="SVC",
        help="Base classifier identifier (default: SVC).",
    )
    parser.add_argument(
        "--remove-worst",
        type=int,
        default=10,
        help="Number of lowest-ceiling datasets excluded in cold-start L0=5 (default: 10).",
    )
    parser.add_argument(
        "--by-dataset",
        action="store_true",
        help="Aggregate across folds first (one AULC observation per dataset).",
    )
    parser.add_argument(
        "--max-queries",
        type=int,
        default=None,
        help="Optional query budget truncation horizon.",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Significance level alpha (default: 0.05).",
    )
    parser.add_argument(
        "--save-eps",
        action="store_true",
        help="Also export vector .eps figures alongside 300-DPI .png files.",
    )
    parser.add_argument(
        "--save-csv",
        action="store_true",
        help="Also export consolidated rank summary .csv tables.",
    )
    args = parser.parse_args()

    for init_sz in args.initial_sizes:
        run_friedman_analysis(
            results_root=args.results_dir,
            output_root=args.output_dir,
            batches=tuple(args.batches),
            initial_size=init_sz,
            classifier=args.classifier,
            remove_n_worst=args.remove_worst,
            by_fold=not args.by_dataset,
            max_queries=args.max_queries,
            alpha=args.alpha,
            save_eps=args.save_eps,
            save_csv=args.save_csv,
        )
