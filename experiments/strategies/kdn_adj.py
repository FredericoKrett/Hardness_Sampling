"""Adjusted (label-agnostic) k-Disagreeing Neighbors (kDN_adj) query strategy.

References
----------
- Ueda, P. S. M., Rivolli, A., & Lorena, A. C. (2024). An instance level analysis
  of classification difficulty for unlabeled data. In *BRACIS 2024* (LNCS,
  pp. 141-155). Springer.
"""

import numpy as np
from modAL.models import ActiveLearner
from sklearn.neighbors import NearestNeighbors


def kdn_adj(
    classifier: ActiveLearner,
    X_pool: np.ndarray,
    n_instances: int = 1,
    k: int = 5,
) -> np.ndarray:
    """Select ``n_instances`` candidates with highest labeled-neighborhood entropy.

    Unlike conventional Instance Hardness measures that require proxy predictions on
    ``U``, ``kDN_adj`` estimates local class overlap directly from the ground-truth
    labels of ``L``. For each candidate ``x in U``, it locates its ``k_eff = min(k, |L|)``
    nearest Euclidean neighbors in ``L`` and computes the Shannon entropy (natural
    logarithm) of their empirical class distribution (Equations 7-8 in the manuscript):

        p_y(x) = |{x_i in kNN_L(x) : y_i = y}| / k_eff
        phi_{kDN_adj}(x) = - sum_{y in Y} p_y(x) ln p_y(x)

    Parameters
    ----------
    classifier : ActiveLearner
        Active learner holding the current labeled set ``(X_training, y_training)``.
    X_pool : np.ndarray of shape (n_unlabeled, n_features)
        Feature matrix of the unlabeled pool ``U``.
    n_instances : int, default=1
        Query batch size ``B``.
    k : int, default=5
        Neighborhood size in ``L`` (Table 3 in the manuscript).

    Returns
    -------
    query_idx : np.ndarray of shape (n_instances,)
        Indices in ``X_pool`` of the ``n_instances`` candidates with highest entropy.
    """
    X_pool_arr = np.asarray(X_pool)
    n_pool = len(X_pool_arr)
    if n_instances >= n_pool:
        return np.arange(n_pool)

    X_labeled = np.asarray(classifier.X_training)
    y_labeled = np.asarray(classifier.y_training)

    k_adj = min(k, len(X_labeled))

    nn = NearestNeighbors(n_neighbors=k_adj, metric="euclidean", n_jobs=1)
    nn.fit(X_labeled)
    _, neighbor_indices = nn.kneighbors(X_pool_arr)

    neighbor_labels = y_labeled[neighbor_indices]

    classes = np.unique(y_labeled)
    entropies = np.zeros(n_pool, dtype=float)

    for c in classes:
        p_c = np.mean(neighbor_labels == c, axis=1)
        mask = p_c > 0
        entropies[mask] -= p_c[mask] * np.log(p_c[mask])

    query_idx = np.argsort(entropies, kind="stable")[-n_instances:][::-1]
    return query_idx
