# Avaliação do sistema de reconhecimento de dados

## Resultado geral

| Métrica | Valor |
|---|---|
| Imagens avaliadas | 60 |
| Dados esperados / detectados | 247 / 247 |
| Dados lidos corretamente | 246 |
| Recall (dados achados e lidos certo / existentes) | 99.6% |
| Precisão (lidos certo / detectados) | 99.6% |
| Imagens 100% corretas | 98.3% |
| Soma final correta | 98.3% |
| Erro médio absoluto da soma | 0.02 |
| Tempo médio por imagem | 0.88 s |

## Desempenho por condição

| Condição | Valor | Imagens | Recall | Precisão | Imagens 100% corretas |
|---|---|---|---|---|---|
| fundo | cinza | 18 | 100.0% | 100.0% | 100.0% |
| fundo | madeira | 17 | 98.5% | 98.5% | 94.1% |
| fundo | verde | 25 | 100.0% | 100.0% | 100.0% |
| n_dados | 2 | 9 | 100.0% | 100.0% | 100.0% |
| n_dados | 3 | 10 | 100.0% | 100.0% | 100.0% |
| n_dados | 4 | 17 | 100.0% | 100.0% | 100.0% |
| n_dados | 5 | 13 | 98.5% | 98.5% | 92.3% |
| n_dados | 6 | 11 | 100.0% | 100.0% | 100.0% |

## Matriz de confusão

Linhas = valor esperado; colunas = valor obtido. `ausente` = dado que existia e não foi detectado; `extra` = dado detectado que não existe.

```
esperado\obtido         1        2        3        4        5        6  ausente
1                      42        0        0        0        0        0        0
2                       0       41        0        0        0        0        0
3                       0        1       44        0        0        0        0
4                       0        0        0       51        0        0        0
5                       0        0        0        0       37        0        0
6                       0        0        0        0        0       31        0
extra                   0        0        0        0        0        0        -
```

## Imagens com erro (1)

| Imagem | Esperado | Obtido |
|---|---|---|
| cena_026 | [6, 3, 1, 2, 4] | [6, 2, 1, 2, 4] |
