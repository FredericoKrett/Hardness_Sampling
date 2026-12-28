"""Tabelas de postos médios do artigo, a partir dos CSVs de results_svc (SVC).

Uso: python tabelas_artigo.py [--semente {0,1,2}]

Cold start (L0 = max(5, c), 28 estratégias): para cada B, são descartados os 10 datasets de menor AULC máxima.
L0 = 100, 500 e 1000 (12 estratégias): HierKDN, as dez outras de menor posto consolidado no cold start e kDN_adj;
são descartados os folds em que alguma estratégia não completou o orçamento.
A AULC é calculada pela regra do trapézio sobre o kappa médio dos folds. Cada dataset contribui com uma observação:
Friedman e, depois, Wilcoxon com correção de Holm (alfa = 0.05), com HierKDN como controle.
Marcas: + significativamente pior que HierKDN; * significativamente melhor.
--semente 1 ou 2 troca os resultados de N2I no cold start pelos de results_svc/n2i_seeds.
Requer os resultados de N2I (PR #4) e de ID, TU e EER (PR #3).
"""
import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import friedmanchisquare, wilcoxon

RES = Path(__file__).resolve().parent.parent / 'results_svc'
LOTES = (1, 10, 25)
CONTROLE = 'HierKDN'
SIGLAS = {
    'random_sampling': 'Rnd', 'margin_sampling': 'MS', 'expected_error_reduction': 'EER',
    'density_weighted_sampling': 'ID', 'training_utility_sampling': 'TU', 'mcm_sampling': 'MCM',
    'hierarchical_sampling': 'Hier', 'hier_kdn_sampling': 'HierKDN',
    'k_disagreeing_neighbors_sampling': 'kDN', 'kdn_adj': 'kDN_adj',
    'borderline_points_sampling': 'N1I', 'intra_extra_ratio_sampling': 'N2I', 'ls_radius_sampling': 'LSR',
    'local_set_cardinality_sampling': 'LSCI', 'usefulness_sampling': 'U', 'harmfulness_sampling': 'H',
    'class_likelihood_sampling': 'CL', 'class_likeliood_diff_sampling': 'CLD',
    'f1_sampling': 'F1I', 'f2_sampling': 'F2I', 'f3_sampling': 'F3I', 'f4_sampling': 'F4I',
    'disjunct_size_sampling': 'DS', 'disjunct_class_percentage_sampling': 'DCP',
    'tree_depth_pruned_sampling': 'TD_p', 'tree_depth_unpruned_sampling': 'TD_u',
    'class_balance_sampling': 'CB', 'minority_value_sampling': 'MV',
}


def carrega(pasta):
    partes = []
    for arq in sorted(pasta.glob('*.csv')):
        dataset, metodo = re.match(r'(.+)_1x5_SVC_(.+)\.csv', arq.name).groups()
        metodo = re.sub(r'^batch\d+_', '', metodo)
        if metodo in SIGLAS:
            df = pd.read_csv(arq, usecols=['fold', 'query', 'kappa'])
            partes.append(df.assign(dataset=dataset, metodo=SIGLAS[metodo]))
    return pd.concat(partes, ignore_index=True)


def aulc(df):
    """AULC por dataset (linhas) e estratégia (colunas)."""
    curvas = df.groupby(['dataset', 'metodo', 'query']).kappa.mean().sort_index()
    area = curvas.groupby(level=[0, 1]).apply(lambda k: float((k.values[1:] + k.values[:-1]).sum() / 2))
    return area.unstack().round(10)  # o arredondamento evita desempates por erro numérico


def compara(area):
    """Postos médios, marcas de significância (Wilcoxon-Holm) e valor de p do teste de Friedman."""
    postos = area.rank(axis=1, ascending=False).mean()
    p = pd.Series({m: wilcoxon(area[CONTROLE], area[m]).pvalue for m in area if m != CONTROLE}).sort_values()
    ajustado = np.maximum.accumulate([min(1, (len(p) - i) * v) for i, v in enumerate(p)])
    marcas = pd.Series('', index=area.columns)
    for m, v in zip(p.index, ajustado):
        if v < .05:
            marcas[m] = '+' if (area[CONTROLE] > area[m]).sum() > (area[CONTROLE] < area[m]).sum() else '*'
    return postos, marcas, friedmanchisquare(*[area[m] for m in area]).pvalue


def mostra(titulo, blocos, ordem, media=False):
    """blocos: coluna -> (postos, marcas, p, número de datasets)."""
    tab = pd.DataFrame({c: [f'{b[0][m]:.2f}{b[1][m]}' for m in ordem] for c, b in blocos.items()}, index=ordem)
    if media:
        tab['Média'] = [f'{np.mean([b[0][m] for b in blocos.values()]):.2f}' for m in ordem]
    print(f'\n{titulo}\n{tab.to_string()}')
    print('datasets:', {c: b[3] for c, b in blocos.items()}, '| maior p de Friedman:', max(b[2] for b in blocos.values()))


def main():
    arg = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    arg.add_argument('--semente', type=int, choices=(0, 1, 2), default=0)
    semente = arg.parse_args().semente

    frio = {}
    for b in LOTES:
        df = carrega(RES / f'svc_batch{b}')
        if semente:
            outra = pd.concat([pd.read_csv(f) for f in sorted((RES / 'n2i_seeds').glob('*.csv'))])
            outra = outra[(outra.seed == semente) & (outra.B == b)].assign(metodo='N2I')
            df = pd.concat([df[df.metodo != 'N2I'], outra[df.columns]], ignore_index=True)
        area = aulc(df)
        area = area.drop(area.max(axis=1).sort_values().index[:10])
        frio[f'B={b}'] = (*compara(area), len(area))
    consolidado = pd.concat([b[0] for b in frio.values()], axis=1).mean(axis=1).sort_values()
    mostra(f'Cold start (semente de N2I: {semente})', frio, list(consolidado.index), media=True)
    if semente:
        return

    fora = [m for m in consolidado.index if m not in (CONTROLE, 'kDN_adj')]
    doze = [CONTROLE, *fora[:10], 'kDN_adj']
    maior = {}
    for l0 in (100, 500, 1000):
        for b in LOTES:
            df = carrega(RES / f'init{l0}' / f'svc_batch{b}')
            df = df[df.metodo.isin(doze)]
            n = df.groupby(['dataset', 'fold', 'metodo']).size().unstack()
            completos = n.index[(n == 50 // b + 1).all(axis=1)]
            area = aulc(df.set_index(['dataset', 'fold']).loc[completos].reset_index())
            maior[f'{l0}/B={b}'] = (*compara(area), len(area))
    ordem = pd.concat([b[0] for b in maior.values()], axis=1).mean(axis=1).sort_values().index
    mostra('L0/B, 12 estratégias', maior, list(ordem))


if __name__ == '__main__':
    main()
