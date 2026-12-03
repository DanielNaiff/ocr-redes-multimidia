# OCR e Inteligência Artificial no Processamento de Documentos Multimídia

Trabalho final de **Redes Multimídia (EN05228) – UFPA**, Tema 14.

**Pergunta de investigação:** como o tipo de documento e degradações típicas de captura (ruído, desfoque,
rotação, compressão JPEG, baixa resolução, baixo contraste) afetam a **acurácia, a precisão, o recall, o tempo e
a robustez** de um OCR clássico (Tesseract/LSTM) e de dois OCRs baseados em aprendizado profundo
(RapidOCR/PP-OCR e EasyOCR/CRAFT+CRNN)? E um pré-processamento clássico de imagem compensa essas degradações?

## Estrutura

```
ocr_bench/
  generator.py   gera documentos sintéticos com gabarito (7 tipos)
  engines.py     adaptadores dos motores: Tesseract, RapidOCR, EasyOCR
  preprocess.py  pré-processamento: iluminação, mediana, deskew, Otsu
  degrade.py     degradações controladas (6 tipos × 5 níveis)
  metrics.py     CER, acurácia, precisão/recall (caractere e palavra), F1, WER
  report.py      tabelas, gráficos PNG e relatório HTML
run_benchmark.py executa os experimentos
scripts/baixar_reais.py  baixa documentos reais públicos (FUNSD, CORD, IAM) com gabarito
app.py           demonstração interativa (Streamlit) para a apresentação
data/sinteticos/ dataset gerado (png + txt de gabarito)
data/reais/      documentos reais (baixados pelo script e/ou suas fotos + transcrição .txt)
resultados/      CSVs, gráficos (graficos/), tabelas (tabelas/), relatorio.html, RESUMO.md
resultados/reais/ os mesmos resultados para os documentos reais
tessdata/        modelo de português do Tesseract (por.traineddata)
```

### Tipos de documento

| Tipo | Simula |
|---|---|
| Impresso limpo | PDF/scan perfeito, 5 fontes diferentes |
| Digitalizado | scanner: papel amarelado, inclinação ±3°, ruído, poeira |
| Cupom fiscal | impressora térmica: fonte monoespaçada, tinta desbotada, faixas de desgaste |
| Tabela | grade com cabeçalho, nomes, cidades e números |
| Manuscrito | fontes cursivas, linha de base irregular, papel pautado, tinta azul |
| Foto de celular | perspectiva, sombra em gradiente, desfoque, JPEG |
| Slide/vídeo | texto claro sobre fundo colorido + legenda (quadro de vídeo) |

## Instalação (Windows)

1. Tesseract: `winget install UB-Mannheim.TesseractOCR` (o `por.traineddata` já está em `tessdata/`).
2. Python 3.10–3.12:
   ```
   python -m venv .venv
   .venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
   .venv\Scripts\pip install -r requirements.txt
   ```
   Na primeira execução o EasyOCR baixa seus modelos para `modelos/easyocr/` (~100 MB).

## Execução

Todos os comandos são executados na pasta raiz do projeto (PowerShell ou Prompt de Comando).
Se ativar o ambiente virtual antes (`.venv\Scripts\activate`), dá para omitir o prefixo `.venv\Scripts\`.

### 1. Rodar o benchmark

```powershell
# Experimento completo: 8 documentos por tipo + robustez (~30 min em CPU)
.venv\Scripts\python run_benchmark.py

# Teste rápido: 2 documentos por tipo e 2 na robustez (~9 min)
.venv\Scripts\python run_benchmark.py --rapido

# Só refazer gráficos, tabelas e relatório a partir dos CSVs já gerados (segundos)
.venv\Scripts\python run_benchmark.py --so-relatorio
```

### 2. Variações do experimento

```powershell
# Escolher os motores (ex.: só clássico x deep learning)
.venv\Scripts\python run_benchmark.py --motores Tesseract EasyOCR

# Mudar a quantidade de documentos por tipo e de documentos na robustez
.venv\Scripts\python run_benchmark.py --n-por-tipo 12 --docs-robustez 6

# Pular a variante com pré-processamento e/ou o experimento de robustez
.venv\Scripts\python run_benchmark.py --sem-preproc --sem-robustez

# Outro dataset sintético (outra semente aleatória) e outra pasta de saída
.venv\Scripts\python run_benchmark.py --semente 7 --saida resultados_semente7

# Ver todas as opções
.venv\Scripts\python run_benchmark.py --help
```

| Opção | Padrão | O que faz |
|---|---|---|
| `--n-por-tipo N` | 8 | documentos sintéticos gerados por tipo |
| `--docs-robustez N` | 4 | documentos impressos usados no experimento de robustez |
| `--motores ...` | todos instalados | `Tesseract`, `RapidOCR` e/ou `EasyOCR` |
| `--sem-preproc` | — | não roda a variante com pré-processamento |
| `--sem-robustez` | — | não roda o experimento de robustez |
| `--rapido` | — | atalho para `--n-por-tipo 2 --docs-robustez 2` |
| `--so-relatorio` | — | só regenera relatório/gráficos a partir dos CSVs |
| `--semente N` | 42 | semente do gerador (mesma semente = mesmos documentos) |
| `--saida PASTA` | `resultados` | pasta onde salvar os resultados |
| `--so-reais` | — | roda só os documentos de `data/reais` (saída em `resultados/reais`) |
| `--com-reais` | — | inclui os documentos de `data/reais` junto com os sintéticos |

### 3. Demonstração ao vivo (apresentação)

```powershell
.venv\Scripts\streamlit run app.py
```

Abre no navegador (http://localhost:8501). Na barra lateral: escolha um documento do dataset ou envie
uma imagem, aplique uma degradação e o pré-processamento, e clique em **Executar OCR** para comparar os motores
lado a lado, com tempo e métricas. O dataset precisa ter sido gerado antes (qualquer execução do benchmark).

### 4. Usar o OCR em uma imagem qualquer

```powershell
.venv\Scripts\python -c "import cv2; from ocr_bench import engines; print(engines.criar('Tesseract').reconhecer(cv2.imread('minha_foto.jpg')))"
```

Troque `Tesseract` por `RapidOCR` ou `EasyOCR`. Se os acentos aparecerem quebrados no terminal (ex.: `Jo�o`),
é só a codificação do console: rode antes `$env:PYTHONIOENCODING="utf-8"` (PowerShell).

### 5. Ver os resultados

- `resultados\relatorio.html`: relatório completo (abrir no navegador)
- `resultados\RESUMO.md`: tabelas em Markdown
- `resultados\graficos\`: figuras PNG para o artigo
- `resultados\exp1_tipos.csv` e `resultados\exp2_robustez.csv`: dados brutos de cada execução
- `resultados\saidas_ocr\`: texto reconhecido por motor e documento
- `resultados\reais\`: a mesma estrutura para os documentos reais

### 6. Benchmark com documentos reais

```powershell
# Baixa e prepara os documentos reais (~320 MB de download, só na primeira vez)
.venv\Scripts\python scripts\baixar_reais.py

# Escolher quantos de cada conjunto (padrão: 15 formulários, 15 cupons, 30 linhas manuscritas)
.venv\Scripts\python scripts\baixar_reais.py --n-form 20 --n-cupom 20 --n-manuscrito 50

# Roda o benchmark só nos documentos reais (~10 min) -> resultados\reais\
.venv\Scripts\python run_benchmark.py --so-reais

# Só refazer o relatório dos reais
.venv\Scripts\python run_benchmark.py --so-relatorio --saida resultados\reais
```

Para usar **fotos de vocês** (ex.: documentos em português): coloque as imagens em `data/reais/<tipo>/`
(ex.: `data/reais/cupom/foto1.jpg`) com a transcrição exata em `foto1.txt` e rode `--so-reais`. Cada
subpasta vira um tipo `real_<tipo>` no relatório.

As imagens dos conjuntos públicos não são versionadas neste repositório (licenças de uso acadêmico); o script
as baixa das fontes oficiais.

## Resultados

Execução em CPU (Windows 11, Python 3.11): 56 documentos (7 tipos × 8), 3 motores, com e sem
pré-processamento, mais o experimento de robustez (4 documentos × 6 degradações × 5 níveis).
Relatório completo em [`resultados/relatorio.html`](resultados/relatorio.html) e tabelas em
[`resultados/RESUMO.md`](resultados/RESUMO.md).

### Resultado geral (sem pré-processamento)

| Motor | Acurácia (caractere) | Precisão (palavra) | Recall (palavra) | F1 (palavra) | WER | Tempo/doc |
|---|---|---|---|---|---|---|
| EasyOCR | **96,0%** | **93,8%** | **91,8%** | **92,7%** | **10,2%** | 3,90 s |
| Tesseract | 93,5% | 93,5% | 91,4% | 92,3% | 10,5% | **0,66 s** |
| RapidOCR | 92,8% | 74,8% | 69,1% | 71,5% | 31,7% | 1,78 s |

![Métricas médias por motor](resultados/graficos/fig1_resumo_motores.png)

### Acurácia de caracteres por tipo de documento

| Tipo | Tesseract | RapidOCR | EasyOCR |
|---|---|---|---|
| Impresso limpo | **99,9%** | 95,5% | 98,4% |
| Digitalizado | 84,5% | **90,5%** | 85,0% |
| Cupom fiscal | 82,0% | **97,9%** | 97,8% |
| Tabela | **99,6%** | 96,7% | 98,4% |
| Manuscrito | 94,5% | 83,4% | **96,2%** |
| Foto de celular | **97,9%** | 94,4% | 97,5% |
| Slide/vídeo | 95,8% | 91,0% | **98,8%** |

![Acurácia por tipo](resultados/graficos/fig2_acuracia_por_tipo.png)

### F1 de palavras por tipo de documento

| Tipo | Tesseract | RapidOCR | EasyOCR |
|---|---|---|---|
| Impresso limpo | **99,2%** | 76,0% | 93,9% |
| Digitalizado | 78,4% | 76,2% | **85,5%** |
| Cupom fiscal | 86,8% | 87,9% | **96,3%** |
| Tabela | **98,0%** | 80,4% | 97,8% |
| Manuscrito | **89,2%** | 68,2% | 85,6% |
| Foto de celular | **99,7%** | 65,6% | 93,5% |
| Slide/vídeo | 94,6% | 46,0% | **96,7%** |

![F1 por tipo](resultados/graficos/fig3_f1_por_tipo.png)

### Tempo de processamento

| Tipo | Tesseract | RapidOCR | EasyOCR |
|---|---|---|---|
| Impresso limpo | **0,60 s** | 2,28 s | 3,51 s |
| Digitalizado | **0,80 s** | 2,30 s | 4,04 s |
| Cupom fiscal | **0,58 s** | 1,69 s | 3,42 s |
| Tabela | **0,46 s** | 0,92 s | 3,33 s |
| Manuscrito | **0,50 s** | 1,39 s | 3,41 s |
| Foto de celular | **0,82 s** | 1,95 s | 5,32 s |
| Slide/vídeo | **0,87 s** | 1,91 s | 4,26 s |

Tempo de carga do modelo (uma vez): Tesseract 0,02 s, RapidOCR 0,3 s, EasyOCR 2,4 s.

![Tempo por tipo](resultados/graficos/fig4_tempo_por_tipo.png)

### Efeito do pré-processamento (Δ acurácia, pontos percentuais)

| Tipo | Tesseract | RapidOCR | EasyOCR |
|---|---|---|---|
| Impresso limpo | −0,3 | −1,1 | −3,5 |
| Digitalizado | **+12,9** | **+4,7** | **+11,1** |
| Cupom fiscal | **+6,4** | −5,6 | −14,6 |
| Tabela | −1,0 | −2,8 | −4,0 |
| Manuscrito | −1,2 | −3,8 | −3,1 |
| Foto de celular | −10,5 | −0,3 | −7,4 |
| Slide/vídeo | **+2,1** | **+3,8** | −1,1 |

O pré-processamento custa só cerca de 0,05 s por documento. Ele ajuda nos documentos digitalizados (inclinação e ruído),
mas prejudica fotos e cupons, em que a binarização apaga traços finos.

![Efeito do pré-processamento](resultados/graficos/fig5_efeito_preproc.png)

### Robustez

AUC normalizada = média da acurácia nos 5 níveis ÷ acurácia sem degradação (1,00 = imune).
Entre parênteses, a retenção no nível mais severo.

| Degradação | Tesseract | RapidOCR | EasyOCR |
|---|---|---|---|
| Ruído gaussiano (σ até 75) | 0,60 (0%) | **1,00** (99%) | **1,00** (100%) |
| Desfoque (σ até 3,5 px) | 0,90 (59%) | **0,92** (89%) | 0,71 (5%) |
| Rotação (até 15°) | 0,63 (26%) | **1,00** (100%) | 0,58 (30%) |
| Compressão JPEG (qualidade até 4) | **1,00** (99%) | 0,93 (96%) | **1,00** (99%) |
| Baixa resolução (até 25%) | **0,99** (96%) | 0,96 (97%) | 0,88 (50%) |
| Baixo contraste (até 10%) | **1,00** (100%) | **1,00** (100%) | 0,99 (98%) |
| **Média** | 0,85 | **0,97** | 0,86 |

![Curvas de robustez](resultados/graficos/fig6_robustez.png)

### Principais conclusões

- **EasyOCR** teve a maior acurácia média (96,0%) e foi o melhor em slide, manuscrito e cupom.
  É o mais lento (cerca de 6× o Tesseract) e o mais sensível a desfoque e baixa resolução.
- **Tesseract** é o melhor em documentos limpos e estruturados (impresso, tabela, foto) e o mais rápido.
  Falha completamente com ruído forte (σ ≥ 50) e com rotação ≥ 10°.
- **RapidOCR** é o mais robusto (quase imune a rotação e ruído). O F1 de palavras é baixo porque o modelo padrão
  do PP-OCR não reconhece a maioria dos acentos do português: ignorando acentos, o CER cai de 7,2% para 4,2%.
- **Pré-processamento** não é universalmente benéfico. Deve ser escolhido conforme o tipo de documento.

## Resultados com documentos reais

60 documentos reais de conjuntos públicos com transcrição oficial, nos mesmos 3 motores e com a mesma
configuração. Relatório completo em [`resultados/reais/relatorio.html`](resultados/reais/relatorio.html) e
tabelas em [`resultados/reais/RESUMO.md`](resultados/reais/RESUMO.md).

| Tipo | Conjunto | Qtd. | O que é |
|---|---|---|---|
| Formulário escaneado | FUNSD (Jaume et al., 2019) | 15 | formulários reais escaneados, ruidosos, texto pequeno |
| Foto de cupom | CORD v2 (Park et al., 2019) | 15 | fotos de celular de cupons fiscais reais |
| Manuscrito real | IAM (Marti & Bunke, 2002) | 30 | linhas escritas à mão por pessoas diferentes |

### Resultado geral (sem pré-processamento)

| Motor | Acurácia (caractere) | Precisão (caractere) | Recall (caractere) | Precisão (palavra) | Recall (palavra) | F1 (palavra) | Tempo médio | Tempo mediano |
|---|---|---|---|---|---|---|---|---|
| RapidOCR | **72,1%** | **85,4%** | **74,6%** | **45,4%** | **37,5%** | **40,7%** | 1,07 s | 0,70 s |
| EasyOCR | 61,9% | 70,1% | 66,2% | 30,2% | 28,0% | 28,8% | 3,08 s | 1,63 s |
| Tesseract | 42,9% | 54,7% | 47,6% | 31,3% | 27,9% | 28,9% | **0,45 s** | **0,32 s** |

![Métricas médias por motor - documentos reais](resultados/reais/graficos/fig1_resumo_motores.png)

### Por tipo de documento

| Tipo | Métrica | Tesseract | RapidOCR | EasyOCR |
|---|---|---|---|---|
| Formulário escaneado | Acurácia (caractere) | 67,7% | **86,4%** | 80,0% |
| | Recall (caractere) | 73,9% | **88,6%** | 82,3% |
| | F1 (palavra) | **62,6%** | 55,8% | 56,7% |
| | Tempo | **0,68 s** | 2,37 s | 6,03 s |
| Foto de cupom | Acurácia (caractere) | 26,7% | **85,0%** | 65,9% |
| | Recall (caractere) | 34,5% | **91,8%** | 76,0% |
| | F1 (palavra) | 28,4% | **68,9%** | 39,6% |
| | Tempo | **0,58 s** | 0,69 s | 4,40 s |
| Manuscrito real | Acurácia (caractere) | 38,6% | **58,4%** | 50,8% |
| | Recall (caractere) | 41,0% | **59,0%** | 53,2% |
| | F1 (palavra) | 12,2% | **19,0%** | 9,4% |
| | Tempo | **0,27 s** | 0,61 s | 0,95 s |

![Acurácia por tipo - documentos reais](resultados/reais/graficos/fig2_acuracia_por_tipo.png)

![F1 por tipo - documentos reais](resultados/reais/graficos/fig3_f1_por_tipo.png)

### Efeito do pré-processamento (Δ acurácia, pontos percentuais)

| Tipo | Tesseract | RapidOCR | EasyOCR |
|---|---|---|---|
| Formulário escaneado | −38,6 | −55,8 | −60,4 |
| Foto de cupom | −0,9 | −19,8 | −17,5 |
| Manuscrito real | **+5,0** | −10,1 | −3,8 |

![Efeito do pré-processamento - documentos reais](resultados/reais/graficos/fig5_efeito_preproc.png)

### Comparação sintético × real e conclusões

| Motor | Acurácia sintéticos | Acurácia reais | Queda |
|---|---|---|---|
| Tesseract | 93,5% | 42,9% | −50,6 p.p. |
| EasyOCR | 96,0% | 61,9% | −34,1 p.p. |
| RapidOCR | 92,8% | 72,1% | −20,7 p.p. |

- **O desempenho cai muito com documentos reais**, e o ranking se inverte: o RapidOCR, último nos sintéticos,
  é o melhor nos reais. A maior robustez que ele mostrou no experimento de degradação se confirmou na prática.
  Nos reais ele também não sofre com acentos, porque os textos estão em inglês.
- **O Tesseract não encontrou texto em 8 das 15 fotos de cupom.** A análise automática de layout (`--psm 3`) não
  detecta blocos de texto em fotos com fundo, marca d'água e perspectiva, e a saída fica vazia. Com `--psm 6`
  (bloco único) ele lê parte do texto. Isso mostra a dependência do OCR clássico da etapa de segmentação, enquanto os
  modelos de deep learning usam um detector de texto treinado.
- **Escrita à mão real continua difícil para todos** (F1 de palavras ≤ 19%). Nenhum dos motores foi treinado
  para manuscrito, e as fontes cursivas do experimento sintético subestimaram muito a dificuldade.
- **O pré-processamento prejudicou quase tudo nos reais.** Nos formulários (754 px de largura, letras de 6–8 px), o
  filtro de mediana e a binarização apagam e fundem os traços. O pipeline foi calibrado para texto maior e
  precisaria se adaptar à resolução do documento.
- **Ressalva sobre a precisão:** os gabaritos públicos não cobrem todo o texto visível (o CORD borra dados pessoais e
  não anota a marca d'água; o FUNSD omite alguns trechos). Texto lido corretamente mas fora do gabarito conta como
  erro, então a precisão fica subestimada e o **recall é a métrica mais confiável** nesses documentos.
- **Idioma:** os documentos estão em inglês (e indonésio no CORD), enquanto o Tesseract usa o modelo de português e o
  EasyOCR o leitor `pt`. A configuração foi mantida igual à do experimento sintético para a comparação ser justa.

## Metodologia das métricas

O texto reconhecido e o gabarito são normalizados (espaços/quebras de linha → um espaço).

- **Caractere** (alinhamento de Levenshtein; S = substituições, D = deleções, I = inserções, N = tamanho do gabarito):
  CER = (S+D+I)/N; **acurácia** = 1 − CER; **precisão** = (N−S−D)/|saída|; **recall** = (N−S−D)/N.
- **Palavra** (multiconjunto de tokens): **precisão** = acertos/palavras produzidas, **recall** = acertos/palavras do
  gabarito, **F1**; WER = distância de edição entre sequências de palavras / nº de palavras.
- **CER sem acento**: o mesmo CER ignorando acentos e caixa, para separar erro de diacrítico de erro de leitura.
- **Tempo**: `time.perf_counter` só na inferência, após aquecimento; a carga do modelo é medida à parte.
- **Robustez**: curva acurácia × nível de degradação; *AUC normalizada* = média da curva ÷ acurácia sem
  degradação; *retenção* = acurácia no nível mais severo ÷ acurácia sem degradação.

## Decisões técnicas e observações

- O Tesseract é chamado direto pelo executável (stdin/stdout) com `--oem 1 --psm 3 -l por`.
- No RapidOCR o classificador de orientação 0/180° (`use_cls`) foi **desativado**: ele invertia linhas corretas
  em português e elas eram perdidas.
- O RapidOCR usa o modelo padrão do PP-OCR (chinês/inglês), que **não reconhece a maioria dos acentos**. Por isso
  existe a métrica "CER sem acento".
- Tudo roda em CPU; o EasyOCR pode usar GPU (`EasyOCR(gpu=True)` com PyTorch CUDA).
