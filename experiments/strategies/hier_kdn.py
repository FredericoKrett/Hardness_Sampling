"""Proposed HierKDN hybrid active learning query strategy.

Integrates exploration via adaptive cluster-tree sampling (Dasgupta & Hsu, 2008)
with intra-cluster exploitation via proxy-label k-Disagreeing Neighbors (kDN;
Smith, Martinez & Giraud-Carrier, 2014).

References
----------
- Dasgupta, S., & Hsu, D. (2008). Hierarchical sampling for active learning.
  In *ICML 2008* (pp. 208-215).
- Smith, M. R., Martinez, T., & Giraud-Carrier, C. (2014). An instance level
  analysis of data complexity. *Machine Learning*, 95(2), 225-256.
"""

import numpy as np
import pandas as pd
from modAL import ActiveLearner
from pyhard import get_seed

from .hardness import gower_distance
from .hierarchical import _HierTreeSampler


def _compute_kdn_scores_cached(
    learner: ActiveLearner,
    X_pool: np.ndarray,
    pool_leaves: np.ndarray,
    k: int = 10,
) -> dict:
    """Compute proxy-label k-Disagreeing Neighbors (kDN) scores across ``U``.

    Precomputes the pairwise Gower distance matrix over ``L_0 U U_0`` once on the
    first query of each fold (cached as ``learner._gower_full_matrix``) and slices
    the active unlabeled pool ``U`` on subsequent iterations. Using the current
    base classifier predictions ``y_hat = M(U)`` as proxy labels, each candidate
    receives the fraction of its ``k_eff = min(k, |U| - 1)`` nearest unlabeled
    neighbors assigned to an opposing predicted class (Equation 6 in the manuscript).
    """
    n_pool = len(X_pool)
    if n_pool <= 1:
        return {int(leaf): 0.0 for leaf in pool_leaves}

    k_eff = min(k, n_pool - 1)
    y_pred = learner.predict(X_pool)

    # Precompute full Gower distance matrix once per fold and slice active pool indices
    if not hasattr(learner, "_gower_full_matrix"):
        X_full = learner._hier_X_full
        learner._gower_full_matrix = gower_distance(pd.DataFrame(X_full))

    dist_sub = learner._gower_full_matrix[np.ix_(pool_leaves, pool_leaves)].copy()
    np.fill_diagonal(dist_sub, -1.0)
    indices_gower = np.argsort(dist_sub, axis=1)[:, 1 : k_eff + 1]

    neighbor_preds = y_pred[indices_gower]
    kdn_scores = np.mean(neighbor_preds != y_pred[:, None], axis=1)

    return {int(leaf): float(score) for leaf, score in zip(pool_leaves, kdn_scores)}


class _HierKDNTreeSampler(_HierTreeSampler):
    """Hierarchical cluster sampler selecting maximum-kDN candidates per drawn cluster."""

    def select_leaves_kdn(
        self,
        labeled_leaves: np.ndarray,
        y_labeled: np.ndarray,
        available_leaves: np.ndarray,
        batch_size: int,
        leaf_kdn_scores: dict,
    ) -> list:
        """Update active pruning ``P`` once per batch and query ``batch_size`` leaves.

        For each slot in the batch:
        1. Samples an active cluster ``v* in P`` (restricted to clusters with
           remaining unlabeled leaves) with probability proportional to
           ``w_{v*} * (1 - p^{LB}_{v*, y_hat_{v*}})``.
        2. Selects an unlabeled, unqueried leaf ``x* in v*_U`` maximizing
           ``phi_kDN(x)``, breaking ties uniformly at random.
        """
        p_lb, best_label = self._update_tree(labeled_leaves, y_labeled)
        avail_set = set(map(int, available_leaves))
        chosen_leaves = []

        for _ in range(batch_size):
            valid_clusters = []
            cluster_leaves = []
            for v in self.pruning:
                unlabeled_in_v = [leaf for leaf in self.sub_leaves[v] if leaf in avail_set]
                if unlabeled_in_v:
                    valid_clusters.append(v)
                    cluster_leaves.append(unlabeled_in_v)

            if not valid_clusters:
                break

            probs = np.array(
                [self.weights[v] * (1.0 - p_lb[v, best_label[v]]) for v in valid_clusters],
                dtype=float,
            )

            if probs.sum() <= 0:
                probs = np.array([self.weights[v] for v in valid_clusters], dtype=float)
            probs /= probs.sum()

            # Stage 1 (Exploration): impurity-weighted cluster draw from active pruning P
            c_idx = self.rng.choice(len(valid_clusters), p=probs)
            candidates = cluster_leaves[c_idx]

            # Stage 2 (Exploitation): highest proxy-label kDN instance inside drawn cluster
            cand_scores = np.array([leaf_kdn_scores.get(leaf, 0.0) for leaf in candidates])
            max_score = cand_scores.max()
            best_candidates = [
                candidates[i]
                for i in range(len(candidates))
                if np.isclose(cand_scores[i], max_score, atol=1e-9)
            ]
            leaf = int(self.rng.choice(best_candidates))

            chosen_leaves.append(leaf)
            avail_set.remove(leaf)

        return chosen_leaves


def hier_kdn_sampling(
    learner: ActiveLearner,
    X: np.ndarray,
    n_instances: int = 1,
    k: int = 10,
) -> np.ndarray:
    """Select ``n_instances`` candidates via the proposed HierKDN strategy (Section 3).

    Constructs a Ward dendrogram over ``L_0 U U_0`` (Euclidean distance,
    ``beta = 2.0``) once per fold, evaluates proxy-label ``kDN`` scores (``k = 10``,
    Gower's distance) over ``U`` once per query iteration, and draws ``n_instances``
    queries by pairing hierarchical cluster sampling with intra-cluster ``kDN``
    maximization.

    Parameters
    ----------
    learner : ActiveLearner
        Current ``modAL`` active learner holding ``(X_training, y_training)``.
    X : np.ndarray of shape (n_unlabeled, n_features)
        Current unlabeled candidate pool ``U``.
    n_instances : int, default=1
        Query batch size ``B``.
    k : int, default=10
        Number of nearest neighbors used in ``kDN`` (Table 3 in the manuscript).

    Returns
    -------
    local_indices : np.ndarray of shape (n_instances,)
        Selected candidate indices relative to ``X``.
    """
    if len(X) <= n_instances:
        return np.arange(len(X), dtype=int)

    y_tr = np.asarray(learner.y_training).ravel()
    n_l = len(y_tr)
    n_u = len(X)

    if not hasattr(learner, "_hier_kdn_sampler") or learner._hier_kdn_sampler.n != (n_l + n_u):
        X_full = np.vstack([learner.X_training, X])
        learner._hier_X_full = X_full
        learner._hier_kdn_sampler = _HierKDNTreeSampler(X_full, random_state=get_seed())
        learner._hier_kdn_labeled_leaves = list(range(n_l))
        learner._hier_kdn_pool_leaves = np.arange(n_l, n_l + n_u, dtype=int)
        learner._hier_kdn_pending_leaves = []
        learner._hier_kdn_pending_local = np.array([], dtype=int)
        if hasattr(learner, "_gower_full_matrix"):
            delattr(learner, "_gower_full_matrix")

    if len(learner._hier_kdn_labeled_leaves) < n_l and len(learner._hier_kdn_pending_leaves) > 0:
        learner._hier_kdn_labeled_leaves.extend(learner._hier_kdn_pending_leaves)
        learner._hier_kdn_pool_leaves = np.delete(
            learner._hier_kdn_pool_leaves, learner._hier_kdn_pending_local
        )
        learner._hier_kdn_pending_leaves = []
        learner._hier_kdn_pending_local = np.array([], dtype=int)

    if (
        len(learner._hier_kdn_pending_local) == n_instances
        and len(learner._hier_kdn_labeled_leaves) == n_l
    ):
        return learner._hier_kdn_pending_local

    leaf_kdn_scores = _compute_kdn_scores_cached(
        learner=learner,
        X_pool=X,
        pool_leaves=learner._hier_kdn_pool_leaves,
        k=k,
    )

    chosen_leaves = learner._hier_kdn_sampler.select_leaves_kdn(
        labeled_leaves=np.array(learner._hier_kdn_labeled_leaves[:n_l], dtype=int),
        y_labeled=y_tr,
        available_leaves=learner._hier_kdn_pool_leaves,
        batch_size=n_instances,
        leaf_kdn_scores=leaf_kdn_scores,
    )

    leaf_to_local = {int(leaf): idx for idx, leaf in enumerate(learner._hier_kdn_pool_leaves)}
    local_indices = np.array([leaf_to_local[leaf] for leaf in chosen_leaves], dtype=int)

    learner._hier_kdn_pending_leaves = chosen_leaves
    learner._hier_kdn_pending_local = local_indices

    return local_indices
