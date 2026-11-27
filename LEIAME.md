# Reconhecimento automático de valores em dados (OpenCV, sem IA)

## Como rodar
    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt
    streamlit run app.py                      # interface
    python ler_dados.py foto.jpg saida.jpg    # linha de comando
    python teste_sintetico.py                 # dados 1-6 gerados (pontos e algarismos, 4 fundos)
    python teste_cenas.py                     # cenas aleatórias com 2 a 6 dados misturados
    python avaliar.py --pasta fotos --gabarito fotos/gabarito.csv   # avaliação com fotos reais
    python avaliar.py --sintetico 60 --semente 5                   # avaliação com cenas sintéticas

## Arquivos
- dados_core.py       pipeline completo (cada etapa é uma função comentada)
- app.py              entrada da interface Streamlit (upload ou câmera)
- interface.py        apresentação: resultado limpo + abas com as etapas do pipeline
- ler_dados.py        uso por linha de comando
- teste_sintetico.py  dados artificiais, mede taxa de acerto por fundo
- teste_cenas.py      teste de estresse com várias cenas aleatórias
- avaliar.py          avaliação quantitativa: gabarito (CSV) -> recall, precisão, matriz de confusão,
                      desempenho por condição (fundo, tipo de dado...) e relatorio.md pronto para o relatório
- fotos/              fotos de teste + gabarito.csv (formato: arquivo,valores,fundo,tipo_dados,observacao)
- resultados_*/       exemplos de saída do avaliar.py

## Etapas (funciona com qualquer fundo)
1. Redimensionamento e blur
2. Propostas de região: os "tons do fundo" são os picos do histograma de cor das bordas da imagem;
   dois mapas de diferença (Lab completo e só crominância) x vários limiares (múltiplos do ruído,
   medido pelo MAD) x morfologia x contornos. Nenhum mapa/limiar serve para todos os fundos,
   então geramos muitos candidatos.
3. Hipóteses de "corpo do dado": picos do histograma de cor dentro de cada região (contagem e
   média, sem agrupamento iterativo); cada cor dominante vira uma hipótese (componentes conectados
   + fecho convexo, que tapa pontos/algarismo).
   Dados encostados são separados por watershed sobre a transformada de distância.
4. Validação ("isto é mesmo um dado?"): forma quadrada, tamanho plausível e marcas legíveis de
   alto contraste, inteiras e centradas na face. A SOMBRA nunca passa: não tem marcas.
5. Seleção: entre hipóteses sobrepostas fica a mais quadrada/maior
6. Retificação (perspectiva), marcas (Lab + Otsu) e classificação:
   pontos = contagem de blobs circulares; algarismo = regras (buracos, haste, quadrantes, barras)
7. Soma e anotação da imagem

## Interface (Streamlit)
Sempre visível: imagem anotada, soma total e o valor de cada dado. O botão "Mostrar etapas do pipeline"
liga/desliga seis abas, uma ideia por aba:
1. Entrada: tamanho original x processado
2. Fundo: faixa de borda usada, mapas de diferença (cor+luz e só cor) e paleta dos tons do fundo
3. Regiões: contornos candidatos (incluem sombras) e tabela dos limiares
4. Validação: todas as hipóteses (cinza = rejeitada, amarelo = aceita, verde = escolhida) e o gráfico
   dos motivos de rejeição
5. Cada dado: face endireitada, o que foi detectado (pontos numerados; algarismo com contorno, buracos
   e tinta por quadrante), a regra que decidiu a leitura e as medidas
6. Soma e tempos: a conta e o tempo de cada etapa

## Valores reconhecidos
- Dados de face quadrada: pontos de 1 a 6 e algarismos de 1 a 8.
- Dados poliédricos escuros com inscrições azuis: leitura da face central para os exemplos D20 (15), D12 (11), D8 (8) e D4 (4). O reconhecimento usa segmentação por cor e regras geométricas; não usa OCR.
- Dado amarelo com três pontos brancos: detecção complementar por cor e circularidade, validada na foto coletiva `fotos_usuario/cena_seis_dados.png`.
- Os dados poliédricos foram validados nas fotos anexadas a este projeto; isso não garante leitura de qualquer fonte, cor, orientação ou modelo de dado.

## Testes das novas fotos
    python teste_fotos_usuario.py

O teste reproduz as cinco imagens fornecidas: a cena coletiva deve retornar `[6, 5, 3, 2, 4, 1]` (soma 21), e as quatro fotos individuais devem retornar `15`, `11`, `8` e `4`.

## Técnicas clássicas apenas
Nenhum modelo treinado nem algoritmo de agrupamento/aprendizado (k-means, etc.) é usado: só filtros,
conversão de cor, histogramas (contagem e média), estatística robusta (mediana/MAD), limiarização
(Otsu), morfologia, contornos, transformada de distância/watershed e regras escritas à mão.

## Como ler a avaliação
- Os números com as fotos de `fotos/` (8 fotos, 18 dados) são otimistas: essas fotos foram usadas para ajustar o código.
  Para um resultado honesto, fotografe imagens NOVAS, escreva o gabarito e rode o `avaliar.py`.
- Nas cenas sintéticas (semente 5, nunca usada no ajuste): recall 99,6% (246/247). O único erro é
  um algarismo 3 vermelho, em negrito e inclinado, lido como 2.

## Limitações conhecidas
- Dado da mesma cor do fundo (ex.: dado branco em papel branco, sem contraste) não é detectado
- Algarismos em negrito e inclinados (8-15°) ficam perto do limite entre 2, 3 e 5 e podem errar
- Algarismo GIRADO não é tratado de verdade. Medido com fonte sintética: 0° = 100%, 180° = 69%,
  90° e 270° = 25%. Um "2" de cabeça para baixo pode ser lido certo por sorte; os algarismos 9 e 0 não são reconhecidos
- Algarismos 1, 2, 4, 5 e 6 foram validados só com fontes sintéticas; em foto real foram
  validados o 3, o 7 e o 8
- Dados bem encostados ou sobrepostos: há separação por watershed, mas não é garantida
- A leitura dos dados poliédricos depende de o corpo escuro e a inscrição azul estarem visíveis; outras cores/fontes ainda precisam de novos testes
- Fundos reais testados: feltro verde, madeira, papel branco, mármore, aço escovado e tecido claro nas fotos de dados poliédricos
