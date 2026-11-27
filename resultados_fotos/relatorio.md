# Avaliação do sistema de reconhecimento de dados

## Resultado geral

| Métrica | Valor |
|---|---|
| Imagens avaliadas | 8 |
| Dados esperados / detectados | 18 / 18 |
| Dados lidos corretamente | 18 |
| Recall (dados achados e lidos certo / existentes) | 100.0% |
| Precisão (lidos certo / detectados) | 100.0% |
| Imagens 100% corretas | 100.0% |
| Soma final correta | 100.0% |
| Erro médio absoluto da soma | 0.00 |
| Tempo médio por imagem | 0.82 s |

## Desempenho por condição

| Condição | Valor | Imagens | Recall | Precisão | Imagens 100% corretas |
|---|---|---|---|---|---|
| fundo | aco escovado | 1 | 100.0% | 100.0% | 100.0% |
| fundo | feltro verde | 2 | 100.0% | 100.0% | 100.0% |
| fundo | fundo azul | 1 | 100.0% | 100.0% | 100.0% |
| fundo | madeira | 1 | 100.0% | 100.0% | 100.0% |
| fundo | madeira branca | 1 | 100.0% | 100.0% | 100.0% |
| fundo | marmore | 1 | 100.0% | 100.0% | 100.0% |
| fundo | papel branco | 1 | 100.0% | 100.0% | 100.0% |
| tipo_dados | pontos | 4 | 100.0% | 100.0% | 100.0% |
| tipo_dados | pontos+algarismo | 4 | 100.0% | 100.0% | 100.0% |

## Matriz de confusão

Linhas = valor esperado; colunas = valor obtido. `ausente` = dado que existia e não foi detectado; `extra` = dado detectado que não existe.

```
esperado\obtido         1        2        3        4        5        6        7        8  ausente
1                       1        0        0        0        0        0        0        0        0
2                       0        3        0        0        0        0        0        0        0
3                       0        0        3        0        0        0        0        0        0
4                       0        0        0        3        0        0        0        0        0
5                       0        0        0        0        2        0        0        0        0
6                       0        0        0        0        0        4        0        0        0
7                       0        0        0        0        0        0        1        0        0
8                       0        0        0        0        0        0        0        1        0
extra                   0        0        0        0        0        0        0        0        -
```

## Imagens com erro (0)

Nenhuma.
