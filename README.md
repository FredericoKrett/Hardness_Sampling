# Hardness Sampling

This repository contains the code and data used for the experiments described in the paper **"Hardness Sampling: Exploring Instance Hardness in Pool-based Active Learning"**. 
The repository structure is organized to facilitate reproducing the experiments and analyzing the results.

## Repository Structure

Below is an overview of the main folders and files in the repository:
- [datasets](datasets/): Datasets used in the experiments.
- [experiments](experiments/): Scripts and configurations for running experiments.
- [logs](logs/): Log files generated during experiment runs.
- [notebooks](notebooks/): Jupyter notebooks for exploratory analysis of the results.
- [results](results/): Results generated after running the experiments.
- [scripts](scripts/): Helper scripts for data processing.

## Journal extension

The files below belong to the extended journal version, which proposes HierKDN (hierarchical sampling combined with k-Disagreeing Neighbors) and compares 28 strategies on the 90 datasets listed in [datasets/datasets.txt](datasets/datasets.txt).

- [results_svc](results_svc/): Cohen's kappa of each strategy per query and fold, one CSV per dataset and strategy.
  - `svc_batch{1,10,25}`: cold start, L0 = max(5, c) labeled instances, where c is the number of classes, and a budget of 100 labels.
  - `init{100,500,1000}/svc_batch{1,10,25}`: larger initial labeled sets, a budget of 50 labels, and all 28 strategies.
  - `n2i_seeds`: N2I in the cold start with two other seeds for the queries drawn at random when the measure cannot be computed.
  - `svc_batch5` is not used in the paper.
- [scripts/reexecucao](scripts/reexecucao/): scripts of the runs that were repeated.
- [scripts/tabelas_artigo.py](scripts/tabelas_artigo.py): tables of mean AULC ranks, with the Friedman test and the Wilcoxon signed-rank test with Holm's correction. It requires pandas and SciPy:

```bash
python scripts/tabelas_artigo.py
```

The sections below describe the conference version.

## Requirements

- **Python Version**: 3.8.19.
- **Libraries**: Listed in the `requirements.txt` files within the `experiments` and `notebooks` directories.

## Setting Up the Environment

Set up the environment for running the experiments by cloning this repository and navigating to its main folder:

```bash
git clone 'https://github.com/gscnogueira/Hardness-Sampling'
cd Hardness-Sampling
```

## Datasets


For the experiments, a diverse collection of 80 classification datasets was used. These datasets are located in the `datasets/csv` directory and represent a subset of the datasets used in the work of [Pereira-Santos et al. (2019)](https://doi.org/10.1016/j.neucom.2017.05.105), which are stored in the `datasets/arff` directory.

## Running the Experiments

1. Go to the `experiments` directory:
```bash
cd experiments
```
2. Create and activate the virtual environment:
```bash
python -m venv venv
source venv/bin/activate
```
3. Install dependencies:
```bash
pip install -r requirements.txt
```
4. Ajusted the desired experimental settings in [`experiments/config.py`](experiments/config.py), if needed
5. Run the main script:
```bash
python main.py
```

## Results

The results for a given configuration tested are stored in a file within the `results` directory, identified by the file name in the format `dataset#algorithm#method.csv`.
Each CSV file contains 100 rows and 5 columns.
Thus, a cell located in row i and column j represents the Cohen's kappa coefficient obtained by the configuration in the i-th iteration of the active learning process, using the j-th fold of cross-validation.

## Logs


The log files are located in the `logs/` directory and are used to analyze the behavior of the strategies during the experiments.
Initially, it was proposed to have one log file per configuration, following a naming convention similar to that of the results files.
However, this approach had to be changed due to concurrency issues, so the current implementation stores all logs in the `logs/experiments.log` file.
Nevertheless, the logs of previously run experiments have been preserved to avoid redundant work.

## Jupyter Notebooks

The jupyter notebooks in the `notebooks/` directory provide a graphical analysis of both the results and the logs generated during the experiments.
For convenience, a different virtual environment was used for generating the notebooks than the one used for the experiments.
Thus, the necessary packages for running the notebooks can be installed via the `notebooks/requirements.txt` file:

```bash
pip install -r notebooks/requirements.txt
```

## Helper Scripts

The files in the `scripts/` directory are auxiliary scripts designed to facilitate tasks such as selecting the datasets used, converting them from ARFF to CSV, and generating LaTeX tables from the results.
