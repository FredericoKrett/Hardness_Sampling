"""Marginal Cluster Margin (MCM) representative uncertainty query strategy.

References
----------
- Xu, Z., Yu, K., Tresp, V., Xu, X., & Wang, J. (2003). Representative sampling
  for text classification using support vector machines. In *ECIR 2003*
  (LNCS, Vol. 2633, pp. 393-407). Springer.
"""

import numpy as np
from modAL import ActiveLearner
from pyhard import get_seed
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances_argmin_min


def mcm_sampling(
    learner: ActiveLearner,
    X: np.ndarray,
    n_instances: int = 1,
    pool_factor: int = 5,
) -> np.ndarray:
    """Select ``n_instances`` diverse uncertain candidates via Marginal Cluster Margin.

    Mitigates query redundancy in batch-mode Margin Sampling (Algorithm 2 in the
    manuscript):
    1. Computes the multiclass top-2 probability margin ``phi_MS(x) = p(y_1|x) - p(y_2|x)``
       across ``U`` and retains the ``S = min(|U|, max(pool_factor * B, B + 1))``
       most uncertain instances (smallest margins).
    2. For ``B = 1``, directly returns the single smallest-margin instance (equivalent
       to Margin Sampling, Equation 1).
    3. For ``B > 1``, partitions the ``S`` candidates into ``k = B`` clusters using
       Euclidean ``KMeans`` and queries the candidate closest to each centroid. If
       multiple centroids map to the same discrete candidate, remaining slots are
       deterministically backfilled in ascending order of margin.

    Parameters
    ----------
    learner : ActiveLearner
        Current ``modAL`` active learner fitted on ``L``.
    X : np.ndarray of shape (n_unlabeled, n_features)
        Unlabeled candidate pool ``U``.
    n_instances : int, default=1
        Query batch size ``B`` (also sets ``k = B`` in ``KMeans``).
    pool_factor : int, default=5
        Multiplier defining the candidate pre-filter size ``S = 5B`` (Table 3).

    Returns
    -------
    selected : np.ndarray of shape (n_instances,)
        Indices within ``X`` of the selected batch ``Q``.
    """
    if len(X) <= n_instances:
        return np.arange(len(X))

    proba = learner.predict_proba(X)
    if proba.shape[1] < 2:
        rng = np.random.default_rng(get_seed())
        return rng.choice(len(X), size=n_instances, replace=False)

    # Top-2 class probability margin (Equation 1): lower values indicate higher uncertainty
    part = np.partition(-proba, 1, axis=1)
    margin = -part[:, 0] + part[:, 1]

    n_candidates = min(len(X), max(n_instances * pool_factor, n_instances + 1))
    candidate_idx = np.argsort(margin)[:n_candidates]

    # Single-instance shortcut: skip k-means when B = 1
    if n_instances == 1:
        return candidate_idx[:1]

    X_cand = np.asarray(X, dtype=float)[candidate_idx]
    n_unique = len(np.unique(X_cand, axis=0))
    if n_unique <= n_instances:
        return candidate_idx[:n_instances]

    kmeans = KMeans(n_clusters=n_instances, n_init=10, random_state=get_seed())
    kmeans.fit(X_cand)
    closest, _ = pairwise_distances_argmin_min(kmeans.cluster_centers_, X_cand)

    # Deduplicate centroid matches and backfill with smallest-margin candidates if needed
    selected = list(dict.fromkeys(candidate_idx[closest]))
    for idx in candidate_idx:
        if len(selected) >= n_instances:
            break
        if idx not in selected:
            selected.append(int(idx))

    return np.array(selected[:n_instances], dtype=int)
