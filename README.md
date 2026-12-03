# OCR e Inteligência Artificial no Processamento de Documentos Multimídia

Trabalho final de **Redes Multimídia (EN05228) – UFPA**, Tema 14.

**Pergunta de investigação:** como o tipo de documento (formulário escaneado, foto de cupom e manuscrito) e as
degradações típicas de captura afetam a **acurácia, a precisão, o recall, o tempo e a robustez** de um OCR clássico
(Tesseract/LSTM) e de OCRs baseados em aprendizado profundo (RapidOCR/PP-OCR, EasyOCR/CRAFT+CRNN e TrOCR/Transformer)?
Que ajustes de modelo e de pré-processamento melhoram o resultado em **documentos reais**?

O trabalho usa os **mesmos três tipos de documento** em dois conjuntos (os reais têm 5 fontes, 90 documentos):

| Tipo | Sintético (português, gabarito exato) | Real (conjunto público com transcrição oficial) |
|---|---|---|
| Formulário escaneado | formulário com campos preenchidos, caixas de seleção, letra miúda, ruído de scanner e baixa resolução | **FUNSD**: 15 formulários reais escaneados (inglês)<br>**XFUND-pt**: 15 formulários reais em **português** |
| Cupom fiscal | cupom térmico fotografado: perspectiva, mesa ao fundo, sombra, desfoque, JPEG | **CORD v2**: 15 **fotos** de celular de cupons reais<br>**SROIE**: 15 cupons reais **escaneados** |
| Manuscrito | fontes cursivas, linha de base irregular, papel pautado | **IAM**: 30 linhas escritas à mão por pessoas diferentes (inglês) |

## Estrutura

```
ocr_bench/
  generator.py   gera os documentos sintéticos com gabarito (3 tipos)
  engines.py     adaptadores dos motores: Tesseract, RapidOCR, EasyOCR, TrOCR
  preprocess.py  pré-processamento adaptativo e seletivo (ampliação, iluminação, deskew)
  degrade.py     degradações controladas (6 tipos × 5 níveis)
  metrics.py     CER, acurácia, precisão/recall (caractere e palavra), F1, WER
  report.py      tabelas, gráficos PNG e relatório HTML
run_benchmark.py experimentos
scripts/baixar_reais.py  baixa os documentos reais públicos (FUNSD, CORD, IAM) com gabarito
app.py           demonstração interativa (Streamlit) para a apresentação
data/sinteticos/ dataset sintético (png + txt de gabarito)
data/robustez/   formulários limpos usados no experimento de robustez
data/reais/      documentos reais (baixados pelo script e/ou fotos de vocês + transcrição .txt)
resultados/      sintéticos: CSVs, graficos/, tabelas/, relatorio.html, RESUMO.md
resultados/reais/ os mesmos resultados para os documentos reais
resultados/v1/   CSVs da versão 1 (antes das melhorias), para comparação
tessdata/        modelos do Tesseract (por, eng)
```

## Instalação (Windows)

1. Tesseract: `winget install UB-Mannheim.TesseractOCR` (os modelos `por` e `eng` já estão em `tessdata/`).
2. Python 3.10–3.12:
   ```
   python -m venv .venv
   .venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
   .venv\Scripts\pip install -r requirements.txt
   ```
   Na primeira execução os modelos são baixados para `modelos/`: EasyOCR (~100 MB), reconhecedor latino do
   PP-OCRv5 (~8 MB) e TrOCR (~1,3 GB).

## Execução

Todos os comandos são executados na pasta raiz do projeto (PowerShell ou Prompt de Comando).
Se ativar o ambiente virtual antes (`.venv\Scripts\activate`), dá para omitir o prefixo `.venv\Scripts\`.

### 1. Benchmark com documentos sintéticos

```powershell
# Experimento completo: 8 documentos por tipo + robustez (~25 min em CPU)
.venv\Scripts\python run_benchmark.py

# Teste rápido: 2 documentos por tipo e 2 na robustez
.venv\Scripts\python run_benchmark.py --rapido

# Só refazer gráficos, tabelas e relatório a partir dos CSVs já gerados (segundos)
.venv\Scripts\python run_benchmark.py --so-relatorio
```

### 2. Benchmark com documentos reais

```powershell
# Baixa e prepara os documentos reais (~530 MB de download, só na primeira vez)
.venv\Scripts\python scripts\baixar_reais.py

# Escolher quantos de cada conjunto
# (padrão: 15 FUNSD, 15 CORD, 30 IAM, 15 XFUND-pt, 15 SROIE)
.venv\Scripts\python scripts\baixar_reais.py --n-form 20 --n-cupom 20 --n-manuscrito 50 --n-form-pt 20 --n-cupom-scan 20

# Roda o benchmark só nos documentos reais (~35 min) -> resultados\reais\
.venv\Scripts\python run_benchmark.py --so-reais

# Só refazer o relatório dos reais
.venv\Scripts\python run_benchmark.py --so-relatorio --saida resultados\reais
```

Para usar **fotos de vocês** (ex.: documentos em português): coloque as imagens em `data/reais/<tipo>/`
(ex.: `data/reais/cupom/foto1.jpg`) com a transcrição exata em `foto1.txt` e rode `--so-reais`. Cada subpasta vira
um tipo `real_<tipo>`; o TrOCR só é aplicado a pastas cujo nome contém `manuscrito`.

As imagens dos conjuntos públicos não são versionadas neste repositório (licenças de uso acadêmico); o script
as baixa das fontes oficiais.

### 3. Variações do experimento

```powershell
# Escolher os motores
.venv\Scripts\python run_benchmark.py --motores Tesseract RapidOCR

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
| `--docs-robustez N` | 4 | formulários limpos usados no experimento de robustez |
| `--motores ...` | todos instalados | `Tesseract`, `RapidOCR`, `EasyOCR` e/ou `TrOCR` |
| `--sem-preproc` | — | não roda a variante com pré-processamento |
| `--sem-robustez` | — | não roda o experimento de robustez |
| `--rapido` | — | atalho para `--n-por-tipo 2 --docs-robustez 2` |
| `--so-relatorio` | — | só regenera relatório/gráficos a partir dos CSVs |
| `--so-reais` | — | roda só os documentos de `data/reais` (saída em `resultados/reais`) |
| `--com-reais` | — | inclui os documentos de `data/reais` junto com os sintéticos |
| `--semente N` | 42 | semente do gerador (mesma semente = mesmos documentos) |
| `--saida PASTA` | `resultados` | pasta onde salvar os resultados |

### 4. Demonstração ao vivo (apresentação)

```powershell
.venv\Scripts\streamlit run app.py
```

Abre no navegador (http://localhost:8501). Na barra lateral: escolha um documento do dataset ou envie
uma imagem, aplique uma degradação e o pré-processamento, e clique em **Executar OCR** para comparar os motores
lado a lado, com tempo e métricas. O dataset precisa ter sido gerado antes (qualquer execução do benchmark).

### 5. Usar o OCR em uma imagem qualquer

```powershell
.venv\Scripts\python -c "import cv2; from ocr_bench import engines; print(engines.criar('RapidOCR').reconhecer(cv2.imread('minha_foto.jpg')))"
```

Troque `RapidOCR` por `Tesseract`, `EasyOCR` ou `TrOCR` (este para manuscritos). Se os acentos aparecerem
quebrados no terminal (ex.: `Jo�o`), é só a codificação do console: rode antes `$env:PYTHONIOENCODING="utf-8"`.

### 6. Ver os resultados

- `resultados\relatorio.html` e `resultados\reais\relatorio.html`: relatórios completos (abrir no navegador)
- `RESUMO.md`: tabelas em Markdown
- `graficos\`: figuras PNG para o artigo
- `exp1_tipos.csv` e `exp2_robustez.csv`: dados brutos de cada execução
- `saidas_ocr\`: texto reconhecido por motor e documento

## O que mudou da versão 1 para a versão 2

A versão 1 (histórico do git e `resultados/v1/`) tinha 7 tipos sintéticos e foi muito mal nos documentos reais.
Cada melhoria abaixo foi motivada por um problema observado nos resultados:

| Problema observado na v1 | Melhoria na v2 |
|---|---|
| Os 7 tipos sintéticos não correspondiam aos documentos reais | Os sintéticos passaram a ter só os 3 tipos dos reais (formulário, foto de cupom, manuscrito) |
| RapidOCR não reconhecia acentos (modelo chinês/inglês) e colava palavras | Reconhecedor **PP-OCRv5 latino** (reconhece `ã`, `ç`, `é`, …) |
| Tesseract devolvia **texto vazio** em 8 de 15 fotos de cupom (a análise de layout `psm 3` não achava texto) | Se a saída vier quase vazia, repete com `psm 6` (bloco único); idiomas `por+eng` |
| Nenhum motor sabia ler letra de mão real (F1 de palavras ≤ 19%) | Novo motor **TrOCR** (Transformer da Microsoft especializado em manuscrito), com o detector de linhas do PP-OCR |
| Pré-processamento fixo (mediana + Otsu) apagava texto pequeno: até **−60 p.p.** nos formulários | Pré-processamento **adaptativo** (amplia até ~30 px de letra, sem binarizar) e **seletivo** (fotos seguem sem alteração) |

## Resultados com documentos reais (principal)

90 documentos reais de 5 conjuntos públicos, CPU, sem pré-processamento. Relatório completo em
[`resultados/reais/relatorio.html`](resultados/reais/relatorio.html) e tabelas em
[`resultados/reais/RESUMO.md`](resultados/reais/RESUMO.md).

### Melhor motor por tipo (pipeline recomendado)

| Tipo real | Melhor motor | Acurácia | Recall (caractere) | F1 (palavra) |
|---|---|---|---|---|
| Formulário escaneado, inglês (FUNSD) | RapidOCR | 92,3% | 95,8% | 85,6% |
| Formulário em **português** (XFUND-pt) | RapidOCR | 94,6% | 96,5% | 91,2% |
| Cupom **fotografado** (CORD) | RapidOCR | 82,7% | 90,6% | 74,5% |
| Cupom **escaneado** (SROIE) | RapidOCR | 95,7% | 97,1% | 90,0% |
| Manuscrito (IAM) | TrOCR | 95,7% | 96,4% | 90,9% |
| **Média** | | **92,2%** | **95,3%** | **86,4%** |

### Antes × depois (v1 → v2, nos tipos que existiam na v1)

| Tipo (real) | Melhor na v1 | Melhor na v2 | Acurácia v1 → v2 | F1 de palavras v1 → v2 |
|---|---|---|---|---|
| Formulário escaneado (FUNSD) | RapidOCR | RapidOCR | 86,4% → **92,3%** | 62,6% → **85,6%** |
| Foto de cupom (CORD) | RapidOCR | RapidOCR | 85,0% → 82,7% | 68,9% → **74,5%** |
| Manuscrito (IAM) | RapidOCR | TrOCR | 58,4% → **95,7%** | 19,0% → **90,9%** |
| **Média** | | | 76,6% → **90,2%** | 50,2% → **83,7%** |

### Resultado geral v2 por motor (média dos tipos em que cada motor roda)

| Motor | Acurácia (caractere) | Precisão (caractere) | Recall (caractere) | Precisão (palavra) | Recall (palavra) | F1 (palavra) | Tempo médio |
|---|---|---|---|---|---|---|---|
| TrOCR (só manuscrito) | **95,7%** | **96,6%** | **96,4%** | **91,2%** | **90,6%** | **90,9%** | 3,05 s |
| RapidOCR | 85,0% | 91,6% | 87,6% | 72,8% | 71,7% | 72,1% | 1,86 s |
| EasyOCR | 70,6% | 77,6% | 74,2% | 45,4% | 43,6% | 44,3% | 9,91 s |
| Tesseract | 59,3% | 73,9% | 63,7% | 52,2% | 48,0% | 49,2% | **1,16 s** |

![Métricas médias por motor - documentos reais](resultados/reais/graficos/fig1_resumo_motores.png)

### Por tipo de documento (reais)

| Tipo | Métrica | Tesseract | RapidOCR | EasyOCR | TrOCR |
|---|---|---|---|---|---|
| Formulário escaneado (FUNSD) | Acurácia | 68,7% | **92,3%** | 80,0% | — |
| | F1 (palavra) | 66,6% | **85,6%** | 56,7% | — |
| | Tempo | **0,95 s** | 1,99 s | 11,23 s | — |
| Formulário em português (XFUND) | Acurácia | 82,0% | **94,6%** | 91,4% | — |
| | F1 (palavra) | 84,1% | **91,2%** | 83,5% | — |
| | Tempo | **2,81 s** | 4,78 s | 31,08 s | — |
| Cupom fotografado (CORD) | Acurácia | 35,6% | **82,7%** | 65,9% | — |
| | F1 (palavra) | 34,8% | **74,5%** | 39,6% | — |
| | Tempo | 1,01 s | **0,80 s** | 5,62 s | — |
| Cupom escaneado (SROIE) | Acurácia | 82,6% | **95,7%** | 85,0% | — |
| | F1 (palavra) | 77,4% | **90,0%** | 67,3% | — |
| | Tempo | **1,19 s** | 2,12 s | 9,00 s | — |
| Manuscrito (IAM) | Acurácia | 43,4% | 72,5% | 50,8% | **95,7%** |
| | F1 (palavra) | 16,1% | 45,5% | 9,4% | **90,9%** |
| | Tempo | **0,49 s** | 0,73 s | 1,28 s | 3,05 s |

Os tempos desta rodada são maiores que os da rodada anterior para os mesmos documentos (a máquina estava mais
carregada); compare tempos só dentro da mesma tabela.

![Acurácia por tipo - documentos reais](resultados/reais/graficos/fig2_acuracia_por_tipo.png)

![F1 por tipo - documentos reais](resultados/reais/graficos/fig3_f1_por_tipo.png)

![Tempo por tipo - documentos reais](resultados/reais/graficos/fig4_tempo_por_tipo.png)

### Pré-processamento (Δ acurácia em pontos percentuais, reais)

| Tipo | Tesseract | RapidOCR | EasyOCR | TrOCR |
|---|---|---|---|---|
| Formulário escaneado (FUNSD) | −4,6 | −0,3 | **+5,0** | — |
| Formulário em português (XFUND) | −0,8 | +0,1 | +0,5 | — |
| Cupom fotografado (CORD) | 0 (foto detectada, não processa) | 0 | 0 | — |
| Cupom escaneado (SROIE) | **+5,8** | 0,0 | +1,7 | — |
| Manuscrito (IAM) | **+6,4** | −3,8 | −0,5 | −0,1 |

Na v1 o pré-processamento derrubava os formulários em até 60 p.p.; na v2 o efeito fica entre −5 e +6 p.p. Ele ajuda
os motores mais sensíveis a texto pequeno (EasyOCR em formulários, Tesseract em cupons escaneados e manuscritos), mas
não é universal.

![Efeito do pré-processamento - documentos reais](resultados/reais/graficos/fig5_efeito_preproc.png)

## Resultados com documentos sintéticos

24 documentos (3 tipos × 8), em português. Relatório em [`resultados/relatorio.html`](resultados/relatorio.html).

| Tipo | Métrica | Tesseract | RapidOCR | EasyOCR | TrOCR |
|---|---|---|---|---|---|
| Formulário escaneado | Acurácia | 87,4% | **95,2%** | 89,0% | — |
| | F1 (palavra) | 82,6% | **87,7%** | 71,9% | — |
| | Tempo | **0,86 s** | 1,09 s | 3,07 s | — |
| Foto de cupom | Acurácia | 43,9% | **93,2%** | 74,7% | — |
| | F1 (palavra) | 46,8% | **95,8%** | 60,0% | — |
| | Tempo | **0,54 s** | 0,74 s | 2,93 s | — |
| Manuscrito (fontes cursivas) | Acurácia | 94,5% | 87,5% | **96,2%** | 81,6% |
| | F1 (palavra) | 90,1% | **90,9%** | 85,6% | 63,6% |
| | Tempo | **0,54 s** | 0,76 s | 2,26 s | 11,10 s |

![Acurácia por tipo - sintéticos](resultados/graficos/fig2_acuracia_por_tipo.png)

### Robustez (formulários sintéticos limpos, 6 degradações × 5 níveis)

AUC normalizada = média da acurácia nos 5 níveis ÷ acurácia sem degradação (1,00 = imune). Entre parênteses, a
retenção no nível mais severo.

| Degradação | Tesseract | RapidOCR | EasyOCR |
|---|---|---|---|
| Ruído gaussiano (σ até 75) | 0,65 (0%) | **1,00** (99%) | 0,99 (98%) |
| Desfoque (σ até 3,5 px) | 0,64 (19%) | **0,74** (14%) | 0,59 (11%) |
| Rotação (até 15°) | **0,82** (50%) | 0,79 (63%) | 0,53 (26%) |
| Compressão JPEG (qualidade até 4) | 0,95 (94%) | **0,99** (97%) | 0,97 (89%) |
| Baixa resolução (até 25%) | 0,91 (61%) | **0,94** (74%) | 0,77 (32%) |
| Baixo contraste (até 10%) | **1,00** (99%) | 0,91 (53%) | 0,99 (96%) |
| **Média** | 0,83 | **0,89** | 0,81 |

![Curvas de robustez](resultados/graficos/fig6_robustez.png)

## Conclusões

- **Não existe um motor melhor para tudo.** O melhor sistema é um pipeline que escolhe o motor pelo tipo de
  documento: **RapidOCR** (PP-OCRv5 latino) para formulários e cupons e **TrOCR** para manuscritos. Nos 5 tipos
  reais, essa combinação chega a **92,2% de acurácia média e 86,4% de F1**. Nos 3 tipos que já existiam na v1, foi de
  76,6% para 90,2% de acurácia e de 50,2% para 83,7% de F1.
- **Funciona em português real:** nos formulários reais em português (XFUND-pt) o RapidOCR chega a 94,6% de acurácia e
  91,2% de F1, o melhor resultado entre os formulários.
- **Foto é mais difícil que scan:** o mesmo tipo de documento (cupom) cai de 95,7% escaneado (SROIE) para 82,7%
  fotografado (CORD) no melhor motor; no Tesseract, de 82,6% para 35,6%.
- **Modelo e idioma importam mais que pré-processamento.** Trocar o reconhecedor do RapidOCR por um modelo latino e
  usar um modelo especialista em manuscrito deram os maiores ganhos (até +37 p.p.). O pré-processamento, depois de
  corrigido, mexe no máximo ±6 p.p.
- **O OCR clássico depende da segmentação.** O Tesseract é o mais rápido, mas a análise de layout falha em fotos; o
  fallback para `psm 6` melhorou as fotos de cupom de 26,7% para 35,6%, ainda bem abaixo dos detectores neurais.
- **Sintético não substitui real.** Nos mesmos três tipos (FUNSD, CORD, IAM), o RapidOCR cai de 92,0% (sintético)
  para 80,0% (real) e o Tesseract de 75,3% para 47,8%. O TrOCR faz o caminho inverso (81,6% → 95,7%): ele foi ajustado
  em manuscritos reais em inglês (IAM) e não conhece acentos nem fontes cursivas digitais.
- **Robustez:** o RapidOCR é o mais robusto (AUC 0,89); o Tesseract zera com ruído forte e o EasyOCR é o mais sensível
  a rotação e baixa resolução. Desfoque forte derruba todos.

## Limitações (registrar no artigo)

- **TrOCR e IAM:** o modelo `trocr-base-handwritten` foi ajustado no IAM. **Não há vazamento**: as 30 linhas avaliadas
  vêm do teste da partição de Aachen (2.915 linhas), que é o mesmo conjunto de teste reportado no artigo do TrOCR (Li et
  al., "We use the Aachen's partition... 2,915 lines from 336 forms in the test set"), separado do treino. Mas o
  resultado é **dentro do domínio** em que o modelo foi ajustado (mesma digitalização, inglês) e **não generaliza**: em
  um teste extra com 30 linhas manuscritas em francês (RIMES) o TrOCR caiu para 81% de acurácia e 45% de F1 (17% de
  erro de caractere mesmo ignorando acentos), e por isso esse conjunto não entrou no benchmark. Para manuscritos em
  português o TrOCR não é indicado sem ajuste fino; um teste com manuscritos da equipe daria a medida real.
- **Gabaritos incompletos nos reais:** o CORD borra dados pessoais e não anota a marca d'água; o FUNSD omite alguns
  trechos. Texto lido corretamente fora do gabarito conta como erro: a precisão fica subestimada e o **recall é a
  métrica mais confiável** nos reais.
- **Idioma:** só os formulários do XFUND são reais em português; os demais reais estão em inglês (o CORD tem também
  indonésio e o SROIE é da Malásia). Os sintéticos são em português.
- **SROIE em maiúsculas:** o gabarito oficial do SROIE é todo em MAIÚSCULAS, embora os cupons tenham minúsculas; nesse
  conjunto a comparação não diferencia maiúsculas/minúsculas.
- **Conjuntos testados e descartados:** RIMES (manuscrito em francês, desempenho ruim de todos os motores, ver acima) e
  Newspapers-finlam (jornais de 1898–1900), cujo "gabarito" tinha erros típicos de OCR e não serve de referência.
- **Seleção da configuração:** as melhorias da v2 foram escolhidas olhando os resultados da v1 em FUNSD, CORD e IAM.
  XFUND-pt e SROIE entraram depois, sem nenhum ajuste, e funcionam como validação independente (94,6% e 95,7%).
- O ganho do RapidOCR veio com uma pequena perda nas fotos de cupom (85,0% → 82,7%): o modelo latino é um pouco pior
  em números e em texto indonésio.
- Tudo roda em CPU; com GPU, EasyOCR e TrOCR ficam muito mais rápidos.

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

## Decisões técnicas

- **Tesseract:** chamado direto pelo executável (stdin/stdout) com `--oem 1 --psm 3 -l por+eng`; se a saída tiver menos
  de 10 caracteres alfanuméricos, repete com `--psm 6`. O tempo inclui criar o processo (~dezenas de ms).
- **RapidOCR:** detector DBNet do pacote + reconhecedor `latin_PP-OCRv5_rec_mobile` (baixado automaticamente). O
  classificador de orientação 0/180° (`use_cls`) fica **desativado**: ele invertia linhas corretas e elas se perdiam.
- **EasyOCR:** leitores `pt` e `en`, CPU.
- **TrOCR:** `microsoft/trocr-base-handwritten`. Em imagens de uma linha (IAM) reconhece a imagem inteira; em páginas,
  o detector do PP-OCR localiza as linhas e cada uma é recortada e reconhecida. A saída é "destokenizada" (o modelo foi
  treinado com espaço antes da pontuação). Só é aplicado a manuscritos.
- **XFUND-pt:** as imagens (2480 px, 300 DPI) são reduzidas para 1654 px (200 DPI) para manter o tempo em CPU viável.
- **Pré-processamento:** se menos de 60% dos pixels forem claros (> 200), a imagem é tratada como **foto** e segue sem
  alteração (scans medidos: ≥ 79%; fotos: ≤ 50%). Em scans: estima a altura das letras por componentes conexos, amplia
  até ~30 px (máx. 3×), corrige iluminação, corrige inclinação, sem binarizar.
