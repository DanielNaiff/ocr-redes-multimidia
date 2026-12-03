# OCR e Inteligência Artificial no Processamento de Documentos Multimídia

Trabalho final da disciplina **Redes Multimídia (EN05228)** - UFPA (Tema 14).

**Pergunta de investigação:** como o tipo de documento (formulário escaneado, cupom fiscal e manuscrito) e as degradações típicas de captura afetam a acurácia, precisão, recall, tempo de processamento e robustez de um OCR clássico e de motores baseados em deep learning? O pré-processamento adaptativo ajuda a melhorar esses resultados?

## Motores comparados e documentos utilizados

Foram comparados quatro motores de OCR em CPU:
- **Tesseract**: OCR clássico baseado em análise de layout e LSTM (`por+eng`, com fallback para `psm 6` em fotos).
- **RapidOCR**: detector DBNet com reconhecedor PP-OCRv5 latino via ONNX.
- **EasyOCR**: detector CRAFT com reconhecedor CRNN em PyTorch (`pt` e `en`).
- **TrOCR**: modelo Transformer (`microsoft/trocr-base-handwritten`) voltado para texto manuscrito, usando o detector DBNet para recortar linhas quando necessário.

Os testes foram feitos em **documentos sintéticos** em português (24 documentos: 8 por tipo + 4 formulários limpos para robustez) e em **90 documentos reais** de cinco conjuntos públicos:
- **Formulário escaneado**: FUNSD (15 em inglês) e XFUND-pt (15 em português).
- **Cupom fiscal**: CORD v2 (15 fotos de celular) e SROIE (15 escaneados).
- **Manuscrito**: IAM (30 linhas escritas à mão em inglês).

## Estrutura do projeto

```text
ocr_bench/
  generator.py   gera os documentos sintéticos com gabarito
  engines.py     adaptadores para Tesseract, RapidOCR, EasyOCR e TrOCR
  preprocess.py  pré-processamento adaptativo para scans (escala, iluminação, deskew)
  degrade.py     degradações controladas (6 tipos em 5 níveis)
  metrics.py     CER, acurácia, precisão, recall, F1 e WER
  report.py      gera tabelas CSV/Markdown, gráficos PNG e relatório HTML
run_benchmark.py         script principal dos experimentos
scripts/baixar_reais.py  baixa e prepara os conjuntos reais públicos
app.py                   aplicação Streamlit para demonstração ao vivo
tests/test_ocr_bench.py  testes unitários com pytest
data/                    imagens e gabaritos (sintéticos, robustez e reais)
resultados/              relatórios, gráficos e tabelas gerados
tessdata/                modelos do Tesseract (por, eng)
```

## Instalação e execução

### Windows
```powershell
winget install UB-Mannheim.TesseractOCR
python -m venv .venv
.venv\Scripts\pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\pip install -r requirements.txt
```

### Linux
```bash
sudo apt install tesseract-ocr
python3 -m venv .venv
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/bin/pip install -r requirements.txt
```

### Comandos principais
```bash
# Rodar os testes unitários
pytest -v

# Benchmark completo nos documentos sintéticos (~25 min em CPU) ou versão rápida
python run_benchmark.py
python run_benchmark.py --rapido

# Baixar documentos reais (~530 MB) e rodar o benchmark neles
python scripts/baixar_reais.py
python run_benchmark.py --so-reais

# Apenas gerar novamente tabelas, gráficos e HTML a partir dos CSVs salvos
python run_benchmark.py --so-relatorio
python run_benchmark.py --so-relatorio --saida resultados/reais

# Demonstração interativa no navegador (http://localhost:8501)
streamlit run app.py
```

Para adicionar documentos reais próprios, coloque as imagens em `data/reais/<tipo>/` com o arquivo `.txt` correspondente e rode `python run_benchmark.py --so-reais`.

## Resultados nos documentos reais

Relatório completo em [resultados/reais/relatorio.html](resultados/reais/relatorio.html) e tabelas em [resultados/reais/RESUMO.md](resultados/reais/RESUMO.md).

### Média geral por motor (macro-média entre os tipos avaliados)

Cada tipo tem o mesmo peso na média para que conjuntos com mais amostras (como o IAM) não dominem o resultado. O TrOCR foi avaliado apenas em manuscritos e não entra na Figura 1.

| Motor | Acurácia (char) | Precisão (char) | Recall (char) | Precisão (pal.) | Recall (pal.) | F1 (pal.) | Tempo médio |
|---|---:|---:|---:|---:|---:|---:|---:|
| TrOCR (só manuscrito) | **95,7%** | **96,6%** | **96,4%** | **91,2%** | **90,6%** | **90,9%** | 3,05 s |
| RapidOCR | 87,6% | 92,7% | 90,6% | 77,8% | 77,3% | 77,4% | 2,08 s |
| EasyOCR | 74,6% | 81,5% | 78,4% | 52,7% | 50,4% | 51,3% | 11,64 s |
| Tesseract | 62,5% | 78,1% | 67,2% | 59,4% | 54,3% | 55,8% | **1,29 s** |

![Métricas médias por motor - documentos reais](resultados/reais/graficos/fig1_resumo_motores.png)

### Desempenho por tipo de documento (reais)

| Tipo | Métrica | Tesseract | RapidOCR | EasyOCR | TrOCR |
|---|---|---:|---:|---:|---:|
| Formulário escaneado (FUNSD) | Acurácia / F1 | 68,7% / 66,6% | **92,3% / 85,6%** | 80,0% / 56,7% | - |
| Formulário PT (XFUND-pt) | Acurácia / F1 | 82,0% / 84,1% | **94,6% / 91,2%** | 91,4% / 83,5% | - |
| Cupom fotografado (CORD) | Acurácia / F1 | 35,6% / 34,8% | **82,7% / 74,5%** | 65,9% / 39,6% | - |
| Cupom escaneado (SROIE) | Acurácia / F1 | 82,6% / 77,4% | **95,7% / 90,0%** | 85,0% / 67,3% | - |
| Manuscrito (IAM) | Acurácia / F1 | 43,4% / 16,1% | 72,5% / 45,5% | 50,8% / 9,4% | **95,7% / 90,9%** |

![Acurácia por tipo - documentos reais](resultados/reais/graficos/fig2_acuracia_por_tipo.png)

### Efeito do pré-processamento adaptativo (diferença em p.p. na acurácia)

O filtro identifica se a imagem tem menos de 60% de fundo claro (foto) e, nesse caso, não altera a imagem. Nos scans, amplia letras pequenas até ~30 px, corrige iluminação e inclinação, sem binarizar.

| Tipo | Tesseract | RapidOCR | EasyOCR | TrOCR |
|---|---:|---:|---:|---:|
| Formulário (FUNSD) | -4,6 | -0,3 | **+5,0** | - |
| Formulário PT (XFUND-pt) | -0,8 | +0,1 | +0,5 | - |
| Cupom foto (CORD) | 0,0 | 0,0 | 0,0 | - |
| Cupom scan (SROIE) | **+5,8** | 0,0 | +1,7 | - |
| Manuscrito (IAM) | **+6,4** | -3,8 | -0,5 | -0,1 |

![Efeito do pré-processamento - documentos reais](resultados/reais/graficos/fig5_efeito_preproc.png)

## Documentos sintéticos e robustez

Relatório em [resultados/relatorio.html](resultados/relatorio.html) e tabelas em [resultados/RESUMO.md](resultados/RESUMO.md).

- **Sintéticos (24 documentos em português):** RapidOCR atingiu **95,2%** em formulários e **93,2%** em fotos de cupom; Tesseract caiu para **43,9%** em fotos de cupom; nos manuscritos sintéticos (fontes cursivas digitais), EasyOCR chegou a **96,2%** e TrOCR fez **81,6%**.
- **Robustez (6 degradações em 5 níveis sobre formulários limpos):** usando a AUC normalizada (1,00 indica nenhuma perda), a média geral foi **0,89** para o RapidOCR, **0,83** para o Tesseract e **0,81** para o EasyOCR. O Tesseract zerou com ruído gaussiano forte, o EasyOCR sofreu mais com rotação e baixa resolução, e o desfoque intenso prejudicou todos os motores.

![Curvas de robustez](resultados/graficos/fig6_robustez.png)

## Métricas utilizadas

- **Caractere:** CER = `(S + D + I) / N` via distância de Levenshtein, acurácia = `1 - CER`, precisão = `(N - S - D) / |saída|` e recall = `(N - S - D) / N`, além do CER ignorando acentos e caixa.
- **Palavra:** precisão, recall e F1 por multiconjunto de tokens, e WER pela distância de edição entre palavras.
- **Tempo e robustez:** tempo medido apenas na inferência (`time.perf_counter`) após aquecimento; robustez avaliada por AUC normalizada e retenção no nível mais severo.

## Conclusões

- Não há um único motor melhor em todos os cenários: o **RapidOCR** foi o melhor para formulários e cupons (chegando a 94,6% em português no XFUND-pt), enquanto o **TrOCR** dominou os manuscritos reais (95,7%).
- O **Tesseract** foi o motor mais rápido, mas depende fortemente da segmentação de layout e cai muito em fotos de celular com sombra e perspectiva.
- Documentos sintéticos ajudam a testar degradações de forma controlada, mas não substituem a avaliação em dados reais.
- O pré-processamento adaptativo trouxe ganhos pontuais (até +6,4 p.p. no Tesseract e +5,0 p.p. no EasyOCR), mas não substitui a escolha de um modelo adequado ao idioma e ao tipo de documento.

## Limitações

- Alguns gabaritos públicos não anotam todo o texto visível na imagem (como marcas d'água no CORD), o que subestima a precisão; por isso o recall ajuda bastante na leitura dos resultados reais.
- Dos conjuntos reais, apenas o XFUND-pt está em português; os demais estão em inglês ou trazem termos locais (CORD e SROIE). No SROIE o gabarito está todo em maiúsculas, exigindo comparação sem diferenciar caixa.
- O TrOCR foi avaliado apenas em manuscritos em inglês (IAM); manuscritos reais em português não foram testados.
- Todos os experimentos foram executados em CPU; em GPU, EasyOCR e TrOCR tendem a ser bem mais rápidos.
