"""Central experimental configuration, strategy registry, and taxonomy definitions.

Defines the hyperparameters, query budgets, base classifier (`RBF-SVM`), and the
29 query strategies evaluated across the cold-start (`|L_0| = max(5, c)`) and
larger-initial-pool (`|L_0| in {100, 500, 1000}`) active learning scenarios.
"""

from functools import partial

from modAL.uncertainty import margin_sampling
from sklearn.svm import SVC

from strategies.expected_error import expected_error_reduction
from strategies.hardness import (
    borderline_points_sampling,
    class_balance_sampling,
    class_likelihood_sampling,
    class_likeliood_diff_sampling,
    disjunct_class_percentage_sampling,
    disjunct_size_sampling,
    f1_sampling,
    f2_sampling,
    f3_sampling,
    f4_sampling,
    harmfulness_sampling,
    intra_extra_ratio_sampling,
    k_disagreeing_neighbors_sampling,
    local_set_cardinality_sampling,
    ls_radius_sampling,
    minority_value_sampling,
    tree_depth_pruned_sampling,
    tree_depth_unpruned_sampling,
    usefulness_sampling,
)
from strategies.hier_kdn import hier_kdn_sampling
from strategies.hierarchical import hierarchical_sampling
from strategies.information_density import (
    density_weighted_sampling,
    training_utility_sampling,
)
from strategies.kdn_adj import kdn_adj
from strategies.max_herding import max_herding_sampling
from strategies.mcm import mcm_sampling
from strategies.random import random_sampling

# Query budgets per active learning regime
N_QUERIES = 100
N_QUERIES_REDUCED = 50
MAX_QUERIES = 50

# Automatic query budget mapping by initial labeled set size (L0)
QUERIES_BY_INIT = {
    5: N_QUERIES,            # 100 labels (cold-start regime)
    100: N_QUERIES_REDUCED,  # 50 labels (larger initial pool)
    500: N_QUERIES_REDUCED,  # 50 labels (larger initial pool)
    1000: N_QUERIES_REDUCED, # 50 labels (larger initial pool)
}

INITIAL_SIZES = [5, 100, 500, 1000]
INITIAL_SIZE = 5

# Number of instances selected per active learning iteration
BATCH_SIZES = [1, 5, 10, 25]
BATCH_SIZE = 1

# Stratified cross-validation settings
N_SPLITS = 5
N_FOLDS = 5
N_RUNS = 1
RANDOM_STATE = 42

# Legacy relative directory paths (retained for backward compatibility with main.py)
RESULTS_DIR = "../results/svc_batches"
ARFF_DIR = "../datasets/arff/"
CSV_DIR = "../datasets/csv"
LOG_DIR = "logs/"

N_WORKERS = 48

# Base classifier: RBF-kernel SVM with C = 1.0 and gamma = 'scale'
CLASSIFIER_DICT = {
    "SVC": partial(SVC, probability=True),
}

# Full set of 29 strategies evaluated in cold-start (L0 = max(5, c))
ALL_SAMPLING_METHODS = [
    random_sampling,
    margin_sampling,
    expected_error_reduction,
    density_weighted_sampling,
    training_utility_sampling,
    k_disagreeing_neighbors_sampling,
    kdn_adj,
    hier_kdn_sampling,
    disjunct_size_sampling,
    disjunct_class_percentage_sampling,
    tree_depth_pruned_sampling,
    tree_depth_unpruned_sampling,
    class_likelihood_sampling,
    class_likeliood_diff_sampling,
    f1_sampling,
    f2_sampling,
    f3_sampling,
    f4_sampling,
    intra_extra_ratio_sampling,
    borderline_points_sampling,
    local_set_cardinality_sampling,
    ls_radius_sampling,
    usefulness_sampling,
    harmfulness_sampling,
    minority_value_sampling,
    class_balance_sampling,
    hierarchical_sampling,
    mcm_sampling,
    max_herding_sampling,
]

# Top subset evaluated in larger initial pool scenarios (L0 = 100, 500, 1000)
TOP_SAMPLING_METHODS = [
    hierarchical_sampling,
    random_sampling,
    k_disagreeing_neighbors_sampling,
    disjunct_size_sampling,
    mcm_sampling,
    harmfulness_sampling,
    local_set_cardinality_sampling,
    class_likeliood_diff_sampling,
    borderline_points_sampling,
    intra_extra_ratio_sampling,
    kdn_adj,
    hier_kdn_sampling,
    max_herding_sampling,
]

SAMPLING_METHODS = ALL_SAMPLING_METHODS
TOP_METHOD_NAMES = [fn.__name__ for fn in TOP_SAMPLING_METHODS]

# Canonical display labels (order preserved for deterministic Glasbey color palettes)
METHOD_ABBR = {
    "random_sampling": "Rnd",
    "margin_sampling": "MS",
    "training_utility_sampling": "TU",
    "density_weighted_sampling": "ID",
    "expected_error_reduction": r"EER$_{ent}$",
    "hierarchical_sampling": "Hier",
    "mcm_sampling": "MCM",
    "max_herding_sampling": "MH",
    "borderline_points_sampling": "N1I",
    "k_disagreeing_neighbors_sampling": "kDN",
    "local_set_cardinality_sampling": "LSCI",
    "ls_radius_sampling": "LSR",
    "intra_extra_ratio_sampling": "N2I",
    "harmfulness_sampling": "H",
    "usefulness_sampling": "U",
    "class_likelihood_sampling": "CL",
    "class_likeliood_diff_sampling": "CLD",
    "f1_sampling": "F1I",
    "f2_sampling": "F2I",
    "f3_sampling": "F3I",
    "f4_sampling": "F4I",
    "disjunct_class_percentage_sampling": "DCP",
    "disjunct_size_sampling": "DS",
    "tree_depth_pruned_sampling": r"TD$_p$",
    "tree_depth_unpruned_sampling": r"TD$_u$",
    "class_balance_sampling": "CB",
    "minority_value_sampling": "MV",
    "kdn_adj": r"$\mathrm{kDN}_{adj}$",
    "hier_kdn_sampling": "HierKDN",
}

# Strategy taxonomy groups (Table 2 & Section 4.1)
CLASSIC_METHODS = {
    "margin_sampling",
    "training_utility_sampling",
    "density_weighted_sampling",
    "expected_error_reduction",
    "hierarchical_sampling",
    "hier_kdn_sampling",
    "mcm_sampling",
    "max_herding_sampling",
    "random_sampling",
}

NEIGHBORHOOD_METHODS = {
    "borderline_points_sampling",
    "k_disagreeing_neighbors_sampling",
    "kdn_adj",
    "local_set_cardinality_sampling",
    "ls_radius_sampling",
    "intra_extra_ratio_sampling",
    "harmfulness_sampling",
    "usefulness_sampling",
}

LIKELIHOOD_METHODS = {
    "class_likelihood_sampling",
    "class_likeliood_diff_sampling",
}

FEATURE_METHODS = {
    "f1_sampling",
    "f2_sampling",
    "f3_sampling",
    "f4_sampling",
}

TREE_METHODS = {
    "disjunct_class_percentage_sampling",
    "disjunct_size_sampling",
    "tree_depth_pruned_sampling",
    "tree_depth_unpruned_sampling",
}

CLASS_BALANCE_METHODS = {
    "class_balance_sampling",
    "minority_value_sampling",
}
