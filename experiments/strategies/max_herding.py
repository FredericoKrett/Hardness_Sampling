import numpy as np
from modAL import ActiveLearner
from pyhard import get_seed
from sklearn.metrics.pairwise import rbf_kernel


def _resolve_gamma(X_arr: np.ndarray, gamma):
    """Resolve o parâmetro gamma do kernel RBF ('scale', 'auto'/None ou float)."""
    if gamma == "scale":
        d = X_arr.shape[1]
        var = float(X_arr.var())
        return 1.0 / (d * var) if (d > 0 and var > 0) else 1.0 / max(1, d)
    if gamma in (None, "auto"):
        return 1.0 / max(1, X_arr.shape[1])
    return float(gamma)


class _MaxHerdingSampler:
    """
    Implementação eficiente com programação dinâmica e cache de kernel por fold
    do algoritmo MaxHerding (Bae, Noh & Sutherland, ECCV 2024 - Algorithm 1).
    """

    def __init__(
        self,
        X_full: np.ndarray,
        gamma="scale",
        random_state: int = 42,
        chunk_size: int = 512,
    ):
        self.n = len(X_full)
        self.chunk_size = chunk_size
        self.rng = np.random.default_rng(random_state)

        # Matriz de kernel Gaussiano (RBF) pré-computada uma única vez por fold.
        # Por padrão ("scale"), usa gamma = 1 / (d * Var(X)), idêntico ao kernel RBF
        # do classificador base SVC (Eq. gamma do artigo), adaptando-se tanto a
        # atributos numéricos padronizados quanto a colunas one-hot em alta dimensão.
        X_arr = np.asarray(X_full, dtype=float)
        eff_gamma = _resolve_gamma(X_arr, gamma)
        self.K = rbf_kernel(X_arr, gamma=eff_gamma)

    def select_batch(
        self,
        labeled_indices: np.ndarray,
        available_indices: np.ndarray,
        batch_size: int,
    ) -> list:
        # Linha 1 (Algorithm 1): k_i = max_{x' in L} k(x_i, x') para todo x_i em L U U
        if len(labeled_indices) > 0:
            k_cov = self.K[:, labeled_indices].max(axis=1).copy()
        else:
            k_cov = np.zeros(self.n, dtype=float)

        avail = list(map(int, available_indices))
        chosen = []

        # Linhas 4-6 (Algorithm 1): seleção gulosa com atualização O(N) de k_cov
        for _ in range(min(batch_size, len(avail))):
            cand = np.asarray(avail, dtype=int)
            gains = np.empty(len(cand), dtype=float)

            # Cálculo em blocos para evitar pico de memória em datasets grandes com multiprocessing
            for start in range(0, len(cand), self.chunk_size):
                end = min(start + self.chunk_size, len(cand))
                sub_K = self.K[:, cand[start:end]]
                gains[start:end] = np.maximum(sub_K - k_cov[:, None], 0.0).mean(axis=0)

            max_gain = gains.max()
            best_positions = np.flatnonzero(
                np.isclose(gains, max_gain, rtol=1e-12, atol=1e-12)
            )
            pos = int(self.rng.choice(best_positions))
            best_global = int(cand[pos])

            chosen.append(best_global)
            k_cov = np.maximum(k_cov, self.K[:, best_global])
            avail.pop(pos)

        return chosen


def _query_via_skactiveml(
    X_labeled: np.ndarray,
    X_pool: np.ndarray,
    n_instances: int,
    gamma="scale",
    random_state: int = None,
) -> np.ndarray:
    """Wrapper direto para skactiveml.pool.MaxHerding (caso scikit-activeml esteja instalado)."""
    from skactiveml.pool import MaxHerding

    n_l = len(X_labeled)
    n_u = len(X_pool)
    X_all = np.vstack([np.asarray(X_labeled, dtype=float), np.asarray(X_pool, dtype=float)])
    y_all = np.concatenate([np.zeros(n_l, dtype=float), np.full(n_u, np.nan)])

    eff_gamma = _resolve_gamma(X_all, gamma)
    qs = MaxHerding(
        metric="rbf",
        metric_dict={"gamma": eff_gamma},
        missing_label=np.nan,
        random_state=random_state,
    )
    query_idx = qs.query(X=X_all, y=y_all, batch_size=n_instances)
    return np.asarray(query_idx, dtype=int) - n_l


def max_herding_sampling(
    learner: ActiveLearner,
    X: np.ndarray,
    n_instances: int = 1,
    gamma="scale",
    use_skactiveml: bool = False,
) -> np.ndarray:
    """
    Estratégia MaxHerding (Bae, Noh & Sutherland, ECCV 2024) compatível com modAL.
    Maximiza de forma gulosa a cobertura generalizada via max-kernel Gaussiano (RBF).
    """
    n_u = len(X)
    if n_u <= n_instances:
        return np.arange(n_u, dtype=int)

    seed = get_seed()
    if use_skactiveml:
        return _query_via_skactiveml(
            X_labeled=learner.X_training,
            X_pool=X,
            n_instances=n_instances,
            gamma=gamma,
            random_state=seed,
        )

    n_l = len(learner.X_training)

    # Inicializa a matriz de kernel RBF completa (treino inicial + pool) uma vez no fold
    if not hasattr(learner, "_mh_sampler") or learner._mh_sampler.n != (n_l + n_u):
        X_full = np.vstack([learner.X_training, X])
        learner._mh_sampler = _MaxHerdingSampler(
            X_full, gamma=gamma, random_state=seed
        )
        learner._mh_labeled_idx = list(range(n_l))
        learner._mh_pool_idx = np.arange(n_l, n_l + n_u, dtype=int)
        learner._mh_pending_global = []
        learner._mh_pending_local = np.array([], dtype=int)

    # Sincroniza índices após o passo learner.teach(...) da iteração anterior
    if len(learner._mh_labeled_idx) < n_l and len(learner._mh_pending_global) > 0:
        learner._mh_labeled_idx.extend(learner._mh_pending_global)
        learner._mh_pool_idx = np.delete(
            learner._mh_pool_idx, learner._mh_pending_local
        )
        learner._mh_pending_global = []
        learner._mh_pending_local = np.array([], dtype=int)

    if (
        len(learner._mh_pending_local) == n_instances
        and len(learner._mh_labeled_idx) == n_l
    ):
        return learner._mh_pending_local

    chosen_globals = learner._mh_sampler.select_batch(
        labeled_indices=np.asarray(learner._mh_labeled_idx[:n_l], dtype=int),
        available_indices=learner._mh_pool_idx,
        batch_size=n_instances,
    )

    global_to_local = {
        int(g_idx): l_idx for l_idx, g_idx in enumerate(learner._mh_pool_idx)
    }
    local_indices = np.array(
        [global_to_local[g_idx] for g_idx in chosen_globals], dtype=int
    )

    learner._mh_pending_global = chosen_globals
    learner._mh_pending_local = local_indices

    return local_indices
