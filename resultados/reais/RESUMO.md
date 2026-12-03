# Resumo dos resultados


## resumo

| motor     |   acuracia_char |   precisao_char |   recall_char |   precisao_palavra |   recall_palavra |   f1_palavra |    wer |    cer |   cer_sem_acento |   tempo_ocr_s |   tempo_mediano_s |   chars_por_s |
|:----------|----------------:|----------------:|--------------:|-------------------:|-----------------:|-------------:|-------:|-------:|-----------------:|--------------:|------------------:|--------------:|
| EasyOCR   |          0.7064 |          0.7764 |        0.7417 |             0.4544 |           0.4364 |       0.4434 | 0.6494 | 0.2936 |           0.276  |        9.9142 |            6.4033 |       65.9838 |
| RapidOCR  |          0.8504 |          0.9157 |        0.876  |             0.7278 |           0.717  |       0.7205 | 0.3314 | 0.1496 |           0.1464 |        1.8592 |            1.184  |      351.861  |
| Tesseract |          0.5929 |          0.7394 |        0.637  |             0.5218 |           0.4798 |       0.4918 | 0.6245 | 0.4125 |           0.3973 |        1.1555 |            0.8637 |      566.155  |
| TrOCR     |          0.957  |          0.9662 |        0.9644 |             0.9121 |           0.9061 |       0.909  | 0.0939 | 0.043  |           0.0369 |        3.047  |            2.9093 |       14.1449 |

## tipo_acuracia_char

| tipo               |   EasyOCR |   RapidOCR |   Tesseract |   TrOCR |
|:-------------------|----------:|-----------:|------------:|--------:|
| real_formulario    |    0.8003 |     0.9227 |      0.6871 | nan     |
| real_cupom_foto    |    0.6586 |     0.8268 |      0.3561 | nan     |
| real_manuscrito    |    0.508  |     0.7249 |      0.434  |   0.957 |
| real_formulario_pt |    0.9138 |     0.946  |      0.8197 | nan     |
| real_cupom_scan    |    0.8495 |     0.9569 |      0.8265 | nan     |

## tipo_f1_palavra

| tipo               |   EasyOCR |   RapidOCR |   Tesseract |   TrOCR |
|:-------------------|----------:|-----------:|------------:|--------:|
| real_formulario    |    0.567  |     0.8561 |      0.6659 | nan     |
| real_cupom_foto    |    0.3963 |     0.7452 |      0.3482 | nan     |
| real_manuscrito    |    0.094  |     0.4547 |      0.1606 |   0.909 |
| real_formulario_pt |    0.8355 |     0.912  |      0.8411 | nan     |
| real_cupom_scan    |    0.6734 |     0.9003 |      0.7743 | nan     |

## tipo_precisao_palavra

| tipo               |   EasyOCR |   RapidOCR |   Tesseract |    TrOCR |
|:-------------------|----------:|-----------:|------------:|---------:|
| real_formulario    |    0.6176 |     0.8587 |      0.7413 | nan      |
| real_cupom_foto    |    0.404  |     0.7358 |      0.4002 | nan      |
| real_manuscrito    |    0.0922 |     0.4791 |      0.1596 |   0.9121 |
| real_formulario_pt |    0.8519 |     0.9176 |      0.8885 | nan      |
| real_cupom_scan    |    0.6682 |     0.8963 |      0.7813 | nan      |

## tipo_recall_palavra

| tipo               |   EasyOCR |   RapidOCR |   Tesseract |    TrOCR |
|:-------------------|----------:|-----------:|------------:|---------:|
| real_formulario    |    0.5273 |     0.8538 |      0.6207 | nan      |
| real_cupom_foto    |    0.3986 |     0.7597 |      0.3407 | nan      |
| real_manuscrito    |    0.0961 |     0.4381 |      0.1624 |   0.9061 |
| real_formulario_pt |    0.82   |     0.9073 |      0.8222 | nan      |
| real_cupom_scan    |    0.6801 |     0.9048 |      0.7706 | nan      |

## tipo_cer_sem_acento

| tipo               |   EasyOCR |   RapidOCR |   Tesseract |    TrOCR |
|:-------------------|----------:|-----------:|------------:|---------:|
| real_formulario    |    0.1849 |     0.0764 |      0.3044 | nan      |
| real_cupom_foto    |    0.2905 |     0.1722 |      0.6635 | nan      |
| real_manuscrito    |    0.4752 |     0.267  |      0.5337 |   0.0369 |
| real_formulario_pt |    0.0803 |     0.0526 |      0.1749 | nan      |
| real_cupom_scan    |    0.15   |     0.0431 |      0.1734 | nan      |

## tipo_tempo_ocr_s

| tipo               |   EasyOCR |   RapidOCR |   Tesseract |   TrOCR |
|:-------------------|----------:|-----------:|------------:|--------:|
| real_formulario    |   11.2247 |     1.9882 |      0.951  | nan     |
| real_cupom_foto    |    5.623  |     0.7984 |      1.0105 | nan     |
| real_manuscrito    |    1.2771 |     0.731  |      0.4877 |   3.047 |
| real_formulario_pt |   31.0795 |     4.7829 |      2.8048 | nan     |
| real_cupom_scan    |    9.0038 |     2.1237 |      1.1911 | nan     |

## delta_preproc

| tipo               |   EasyOCR |   RapidOCR |   Tesseract |    TrOCR |
|:-------------------|----------:|-----------:|------------:|---------:|
| real_formulario    |    0.05   |    -0.0031 |     -0.0457 | nan      |
| real_cupom_foto    |    0      |     0      |      0      | nan      |
| real_manuscrito    |   -0.0051 |    -0.0377 |      0.0642 |  -0.0009 |
| real_formulario_pt |    0.0047 |     0.001  |     -0.0078 | nan      |
| real_cupom_scan    |    0.0166 |    -0.0002 |      0.058  | nan      |

## tempo_preproc

| tipo               |   tempo_preproc_s |
|:-------------------|------------------:|
| real_cupom_foto    |            0.0058 |
| real_cupom_scan    |            0.1444 |
| real_formulario    |            0.2081 |
| real_formulario_pt |            0.2194 |
| real_manuscrito    |            0.0332 |