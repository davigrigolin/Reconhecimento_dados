# Reconhecimento Automático de Valores em Dados

Sistema de visão computacional que identifica valores apresentados por dados em imagens, mostra cada resultado e calcula a soma automaticamente.

O projeto utiliza **Python, OpenCV e NumPy**, com uma interface web feita em **Streamlit**. O reconhecimento é realizado por técnicas tradicionais de processamento digital de imagens e regras geométricas: **não utiliza inteligência artificial, aprendizado de máquina, modelos treinados ou OCR**.

## Funcionalidades

- Envio de uma imagem ou captura diretamente pela câmera do navegador.
- Detecção de vários dados em uma mesma imagem.
- Reconhecimento de dados convencionais por meio da contagem de pontos.
- Reconhecimento de valores representados por algarismos arábicos.
- Exibição dos valores individuais, marcação dos dados na imagem e cálculo da soma.
- Visualização opcional das etapas intermediárias do processamento.
- Suporte complementar, validado nas imagens de teste do projeto, para:
  - um dado amarelo com três pontos brancos;
  - dados poliédricos escuros com inscrições azuis: D20 (15), D12 (11), D8 (8) e D4 (4).

> **Escopo:** a proposta original prevê dados convencionais com valores de 1 a 6, representados por pontos ou algarismos. A implementação mantém esse objetivo e acrescenta suporte experimental aos casos especiais descritos acima. Nos dados quadrados, o código também reconhece algarismos até 8 nos exemplos testados.

## Como funciona

O processamento é dividido em etapas:

1. **Entrada e pré-processamento:** recebe a imagem, redimensiona quando necessário e aplica suavização para reduzir ruídos.
2. **Análise do fundo:** estima as cores presentes nas bordas da imagem e calcula mapas de diferença de cor e luminosidade.
3. **Segmentação:** aplica limiarização, operações morfológicas e detecção de contornos para encontrar regiões candidatas.
4. **Detecção e validação:** avalia formato, tamanho e presença de marcas para separar dados de sombras e outros elementos do fundo.
5. **Leitura da face:** corrige a perspectiva da face e analisa as marcas. Pontos são identificados por componentes e características geométricas; algarismos são classificados por regras visuais.
6. **Reconhecedores complementares:** aplica regras específicas para o dado amarelo com três pontos brancos e para os dados poliédricos escuros com inscrições azuis.
7. **Resultado:** soma os valores reconhecidos e gera uma imagem anotada.

## Tecnologias

| Tecnologia | Finalidade |
|---|---|
| Python | Linguagem principal do projeto. |
| OpenCV (`cv2`) | Processamento de imagens, segmentação, contornos, morfologia e análise de componentes. |
| NumPy | Operações sobre matrizes e dados numéricos das imagens. |
| Streamlit | Interface para envio/captura de imagens e apresentação dos resultados. |
| Pandas | Organização de tabelas exibidas na interface de análise. |

## Requisitos

- Python 3.10 ou superior.
- Navegador atualizado para utilizar a interface Streamlit.
- Câmera, caso queira capturar a imagem diretamente pelo navegador. Também é possível enviar uma foto já existente.

## Instalação e execução

Clone o repositório e entre na pasta do projeto:

```bash
git clone URL_DO_REPOSITORIO
cd NOME_DA_PASTA
```

Crie e ative um ambiente virtual:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

No Windows PowerShell, a ativação é feita com:

```powershell
.venv\Scripts\Activate.ps1
```

Instale as dependências:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Inicie a interface:

```bash
streamlit run app.py
```

O Streamlit exibirá o endereço local para abrir a aplicação no navegador. Na interface, escolha entre **Enviar arquivo** e **Câmera**.

## Utilização pela linha de comando

Também é possível processar uma imagem sem abrir a interface:

```bash
python ler_dados.py caminho/da/imagem.jpg resultado.jpg
```

O programa imprime os valores reconhecidos e a soma no terminal, além de salvar uma cópia anotada da imagem. Caso o caminho de saída seja omitido, o arquivo será salvo como `resultado.jpg`.

## Testes

### Fotos incluídas no projeto

Avalia as imagens reais acompanhadas de um arquivo de gabarito:

```bash
python avaliar.py --pasta fotos --gabarito fotos/gabarito.csv
```

### Cenas sintéticas

Gera cenas artificiais para avaliar o reconhecimento em diferentes combinações:

```bash
python avaliar.py --sintetico 60 --semente 5
```

### Testes complementares

```bash
python teste_sintetico.py
python teste_cenas.py
python teste_fotos_usuario.py
```

Os relatórios e resultados gerados são salvos nas pastas `resultados_fotos/`, `resultados_sinteticos/` e `resultados_fotos_usuario/`.

## Resultados de validação

Os resultados abaixo correspondem aos conjuntos de teste presentes neste repositório. Eles não representam uma garantia de desempenho para qualquer dado, câmera ou condição de iluminação.

| Conjunto | Resultado observado |
|---|---|
| 8 fotos reais do conjunto original | 18 de 18 dados reconhecidos corretamente (100%). |
| 60 cenas sintéticas, com 247 dados | 246 de 247 leituras corretas (99,6%). |
| 5 imagens adicionais fornecidas para validação | 5 de 5 imagens corretas; a cena com seis dados retornou os valores `[6, 5, 3, 2, 4, 1]`, soma 21. |

**Atenção:** as fotos reais do conjunto original foram utilizadas durante os ajustes do algoritmo. Por isso, o resultado de 100% nesse conjunto deve ser interpretado como validação dessas imagens específicas, e não como uma medida independente de generalização.

## Limitações conhecidas

- Dados com cor muito próxima à do fundo ou sem contraste suficiente podem não ser detectados.
- Dados encostados ou sobrepostos podem ser separados incorretamente.
- A leitura de algarismos pode falhar com fontes muito inclinadas, em negrito ou giradas.
- O reconhecimento poliédrico foi validado para dados escuros com inscrições azuis e para os exemplos D20, D12, D8 e D4 fornecidos. Outras cores, fontes e orientações precisam de novos testes.
- O reconhecimento do dado amarelo foi validado para a peça amarela com três pontos brancos usada na foto de teste; não é um detector genérico para todas as cores de dados.

## Estrutura do projeto

```text
.
├── app.py                       # Aplicação Streamlit
├── interface.py                 # Componentes e apresentação dos resultados
├── dados_core.py                # Pipeline de visão computacional e reconhecimento
├── ler_dados.py                 # Execução pela linha de comando
├── avaliar.py                   # Avaliação com gabarito ou cenas sintéticas
├── teste_sintetico.py            # Testes de dados sintéticos
├── teste_cenas.py                # Testes com cenas contendo vários dados
├── teste_fotos_usuario.py        # Regressão das cinco imagens adicionais
├── requirements.txt              # Dependências
├── fotos/                        # Imagens do conjunto original e gabarito
├── fotos_usuario/                # Imagens adicionais de validação
├── resultados_fotos/             # Relatórios do conjunto original
└── resultados_sinteticos/         # Relatórios das cenas sintéticas
```

## Integrantes

- Bryan Joab Messias de Souza
- Davi Guilherme Grigolin
- Fernando Rafael Lopes Filho
- Italo Lenharo Thomazete
- Victor Augusto de Mattos

**Curso:** Ciência da Computação

## Referências

- [Documentação oficial do Python](https://docs.python.org/3/)
- [Documentação oficial do OpenCV](https://docs.opencv.org/)
- [Documentação oficial do NumPy](https://numpy.org/doc/)
- [Documentação oficial do Streamlit](https://docs.streamlit.io/)
