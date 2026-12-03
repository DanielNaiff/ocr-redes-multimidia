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
app.py           demonstração interativa (Streamlit) para a apresentação
data/sinteticos/ dataset gerado (png + txt de gabarito)
data/reais/      (opcional) suas fotos/scans reais + transcrição .txt
resultados/      CSVs, gráficos (graficos/), tabelas (tabelas/), relatorio.html, RESUMO.md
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

```
.venv\Scripts\python run_benchmark.py              # completo: 8 docs/tipo + robustez (~30 min em CPU)
.venv\Scripts\python run_benchmark.py --rapido     # teste: 2 docs/tipo (~9 min)
.venv\Scripts\python run_benchmark.py --so-relatorio   # refaz gráficos/HTML a partir dos CSVs
.venv\Scripts\streamlit run app.py                 # demonstração ao vivo
```

Abra `resultados/relatorio.html` para ver tudo. As figuras para o artigo ficam em `resultados/graficos/`.

### Documentos reais (recomendado para o artigo)

Coloque imagens em `data/reais/<tipo>/` (ex.: `data/reais/cupom/foto1.jpg`) com a transcrição exata em
`foto1.txt`. Elas entram automaticamente no experimento 1 como tipo `real_<tipo>`.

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
