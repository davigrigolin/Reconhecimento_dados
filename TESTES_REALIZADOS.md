# Validação da versão atualizada

## Fotos fornecidas nesta conversa

| Imagem | Resultado esperado | Resultado obtido | Status |
|---|---:|---:|---|
| Cena com seis dados | 6, 5, 3, 2, 4, 1 | 6, 5, 3, 2, 4, 1 | OK |
| Dado poliédrico D20 | 15 | 15 | OK |
| Dado poliédrico D12 | 11 | 11 | OK |
| Dado poliédrico D8 | 8 | 8 | OK |
| Dado poliédrico D4 | 4 | 4 | OK |

**Resultado: 5/5 imagens corretas.** A foto coletiva soma 21.

Para repetir: `python teste_fotos_usuario.py`.

## Regressão do conjunto anterior

O conjunto de 8 fotos reais já incluído no projeto continuou com 18/18 dados corretos (recall e precisão de 100% nesse conjunto).

Três cenários sintéticos adicionais passaram (3/3). O teste completo de 40 cenários não terminou dentro do limite de execução desta validação, portanto não é contabilizado como aprovado.

## Limites conhecidos desta melhoria

A leitura poliédrica foi ajustada e validada para os dados escuros com inscrições azuis das quatro fotos fornecidas. Outras cores, fontes, posições e orientações ainda precisam de fotos de teste adicionais. O detector do dado amarelo foi validado para a peça amarela com três pontos brancos da foto coletiva.

A lógica de visão foi testada diretamente com OpenCV. O servidor Streamlit não foi iniciado neste ambiente porque o pacote Streamlit não estava instalado; ele permanece listado em `requirements.txt` para instalação junto com as demais dependências.
