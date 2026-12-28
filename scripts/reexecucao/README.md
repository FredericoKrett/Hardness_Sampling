# Reexecução de ID, TU e EER (L0 = max(5, c); B = 1, 10 e 25)

Mesmos folds, conjuntos iniciais e classificador de `experiments/active_learning_experiment.py`.

- `id_tu.py fix`: ID e TU com `1 - margem` como incerteza, nos 90 datasets. `id_tu.py old` reproduz o critério antigo e serve para validar o script. As somas de densidade são atualizadas a cada consulta, em vez de recalculadas.
- `eer_triagem.py`: folds em que o EER original não terminou (34 folds, 6 datasets). Usa `eer.cpp` por meio de `eer_lib.py`.

## EER com triagem

O EER treina um SVM para cada candidata e cada classe. Em cada consulta:

1. **Triagem:** todas as candidatas são pontuadas com a entropia somada em 512 instâncias sorteadas do pool e com o gamma do modelo atual.
2. **Cálculo completo:** as 2% melhores (no mínimo max(60, 6B) candidatas) são avaliadas com o pool inteiro, e as B de menor erro esperado são consultadas.

Compilação:

```bash
g++ -O3 -march=native -ffast-math -fopenmp -shared -fPIC eer.cpp -o eer.so
```

Nos CSVs, `time` é o horário de conclusão do arquivo nas linhas reexecutadas.
