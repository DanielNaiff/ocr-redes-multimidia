# Resumo dos resultados


## resumo

| motor     |   acuracia_char |   precisao_char |   recall_char |   precisao_palavra |   recall_palavra |   f1_palavra |    wer |    cer |   cer_sem_acento |   tempo_ocr_s |   tempo_mediano_s |   chars_por_s |
|:----------|----------------:|----------------:|--------------:|-------------------:|-----------------:|-------------:|-------:|-------:|-----------------:|--------------:|------------------:|--------------:|
| EasyOCR   |          0.8662 |          0.9007 |        0.8862 |             0.7376 |           0.7143 |       0.7251 | 0.3404 | 0.1338 |           0.0964 |        2.7531 |            2.911  |      126.298  |
| RapidOCR  |          0.9197 |          0.9714 |        0.9332 |             0.9453 |           0.891  |       0.9145 | 0.1394 | 0.0803 |           0.0777 |        0.8599 |            0.8415 |      404.34   |
| Tesseract |          0.7528 |          0.9357 |        0.7861 |             0.8082 |           0.7136 |       0.7317 | 0.3339 | 0.2472 |           0.2417 |        0.6496 |            0.5822 |      535.302  |
| TrOCR     |          0.8159 |          0.9292 |        0.8246 |             0.6838 |           0.601  |       0.6361 | 0.4019 | 0.1841 |           0.166  |       11.098  |           11.84   |       21.7832 |

## tipo_acuracia_char

| tipo       |   EasyOCR |   RapidOCR |   Tesseract |    TrOCR |
|:-----------|----------:|-----------:|------------:|---------:|
| formulario |    0.8897 |     0.9517 |      0.8737 | nan      |
| cupom_foto |    0.747  |     0.9324 |      0.4393 | nan      |
| manuscrito |    0.9618 |     0.8751 |      0.9454 |   0.8159 |

## tipo_f1_palavra

| tipo       |   EasyOCR |   RapidOCR |   Tesseract |    TrOCR |
|:-----------|----------:|-----------:|------------:|---------:|
| formulario |    0.719  |     0.8769 |      0.8262 | nan      |
| cupom_foto |    0.6004 |     0.9578 |      0.4677 | nan      |
| manuscrito |    0.8558 |     0.9088 |      0.9012 |   0.6361 |

## tipo_precisao_palavra

| tipo       |   EasyOCR |   RapidOCR |   Tesseract |    TrOCR |
|:-----------|----------:|-----------:|------------:|---------:|
| formulario |    0.7472 |     0.8885 |      0.7903 | nan      |
| cupom_foto |    0.588  |     0.9591 |      0.7227 | nan      |
| manuscrito |    0.8774 |     0.9884 |      0.9116 |   0.6838 |

## tipo_recall_palavra

| tipo       |   EasyOCR |   RapidOCR |   Tesseract |   TrOCR |
|:-----------|----------:|-----------:|------------:|--------:|
| formulario |    0.6933 |     0.8656 |      0.8671 | nan     |
| cupom_foto |    0.6137 |     0.9566 |      0.3815 | nan     |
| manuscrito |    0.8359 |     0.8509 |      0.8923 |   0.601 |

## tipo_cer_sem_acento

| tipo       |   EasyOCR |   RapidOCR |   Tesseract |   TrOCR |
|:-----------|----------:|-----------:|------------:|--------:|
| formulario |    0.0938 |     0.0418 |      0.119  | nan     |
| cupom_foto |    0.1611 |     0.0676 |      0.5579 | nan     |
| manuscrito |    0.0342 |     0.1239 |      0.0484 |   0.166 |

## tipo_tempo_ocr_s

| tipo       |   EasyOCR |   RapidOCR |   Tesseract |   TrOCR |
|:-----------|----------:|-----------:|------------:|--------:|
| formulario |    3.0733 |     1.0853 |      0.8618 | nan     |
| cupom_foto |    2.9283 |     0.7379 |      0.5438 | nan     |
| manuscrito |    2.2576 |     0.7566 |      0.543  |  11.098 |

## delta_preproc

| tipo       |   EasyOCR |   RapidOCR |   Tesseract |    TrOCR |
|:-----------|----------:|-----------:|------------:|---------:|
| formulario |    0.0605 |     0.021  |     -0.0321 | nan      |
| cupom_foto |    0      |     0      |      0      | nan      |
| manuscrito |    0.0058 |    -0.0934 |     -0.0138 |  -0.0888 |

## tempo_preproc

| tipo       |   tempo_preproc_s |
|:-----------|------------------:|
| cupom_foto |            0.0015 |
| formulario |            0.1294 |
| manuscrito |            0.071  |

## robustez_indice

|                                  |   retencao_nivel_max |   auc_normalizada |
|:---------------------------------|---------------------:|------------------:|
| ('baixa_resolucao', 'EasyOCR')   |               0.3223 |            0.7682 |
| ('baixa_resolucao', 'RapidOCR')  |               0.7418 |            0.9357 |
| ('baixa_resolucao', 'Tesseract') |               0.6142 |            0.9095 |
| ('baixo_contraste', 'EasyOCR')   |               0.9615 |            0.9871 |
| ('baixo_contraste', 'RapidOCR')  |               0.5347 |            0.9103 |
| ('baixo_contraste', 'Tesseract') |               0.9927 |            0.9992 |
| ('compressao_jpeg', 'EasyOCR')   |               0.8896 |            0.9668 |
| ('compressao_jpeg', 'RapidOCR')  |               0.9678 |            0.988  |
| ('compressao_jpeg', 'Tesseract') |               0.9388 |            0.9534 |
| ('desfoque', 'EasyOCR')          |               0.1142 |            0.5909 |
| ('desfoque', 'RapidOCR')         |               0.1382 |            0.744  |
| ('desfoque', 'Tesseract')        |               0.189  |            0.6403 |
| ('rotacao', 'EasyOCR')           |               0.2578 |            0.5254 |
| ('rotacao', 'RapidOCR')          |               0.632  |            0.7868 |
| ('rotacao', 'Tesseract')         |               0.4993 |            0.8201 |
| ('ruido_gaussiano', 'EasyOCR')   |               0.9795 |            0.995  |
| ('ruido_gaussiano', 'RapidOCR')  |               0.9942 |            0.9994 |
| ('ruido_gaussiano', 'Tesseract') |               0      |            0.6505 |

## robustez_geral

| motor     |   auc_normalizada |
|:----------|------------------:|
| RapidOCR  |            0.894  |
| Tesseract |            0.8288 |
| EasyOCR   |            0.8056 |