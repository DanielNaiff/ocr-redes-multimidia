# Resumo dos resultados


## resumo

| motor     |   acuracia_char |   precisao_char |   recall_char |   precisao_palavra |   recall_palavra |   f1_palavra |    wer |    cer |   cer_sem_acento |   tempo_ocr_s |   tempo_mediano_s |   chars_por_s |
|:----------|----------------:|----------------:|--------------:|-------------------:|-----------------:|-------------:|-------:|-------:|-----------------:|--------------:|------------------:|--------------:|
| EasyOCR   |          0.6187 |          0.7009 |        0.6616 |             0.3015 |           0.2795 |       0.2878 | 0.8227 | 0.3813 |           0.3564 |        2.6044 |            1.1834 |      111.966  |
| RapidOCR  |          0.7998 |          0.8887 |        0.8298 |             0.6382 |           0.6224 |       0.6277 | 0.4306 | 0.2002 |           0.1956 |        0.7802 |            0.5734 |      373.727  |
| Tesseract |          0.4778 |          0.6513 |        0.5255 |             0.3652 |           0.3216 |       0.3338 | 0.7889 | 0.5303 |           0.5088 |        0.7187 |            0.5927 |      405.713  |
| TrOCR     |          0.957  |          0.9662 |        0.9644 |             0.9121 |           0.9061 |       0.909  | 0.0939 | 0.043  |           0.0369 |        2.0536 |            1.9706 |       20.9874 |

## tipo_acuracia_char

| tipo            |   EasyOCR |   RapidOCR |   Tesseract |   TrOCR |
|:----------------|----------:|-----------:|------------:|--------:|
| real_formulario |    0.8003 |     0.9227 |      0.6871 | nan     |
| real_cupom_foto |    0.6586 |     0.8268 |      0.3561 | nan     |
| real_manuscrito |    0.508  |     0.7249 |      0.434  |   0.957 |

## tipo_f1_palavra

| tipo            |   EasyOCR |   RapidOCR |   Tesseract |   TrOCR |
|:----------------|----------:|-----------:|------------:|--------:|
| real_formulario |    0.567  |     0.8561 |      0.6659 | nan     |
| real_cupom_foto |    0.3963 |     0.7452 |      0.3482 | nan     |
| real_manuscrito |    0.094  |     0.4547 |      0.1606 |   0.909 |

## tipo_precisao_palavra

| tipo            |   EasyOCR |   RapidOCR |   Tesseract |    TrOCR |
|:----------------|----------:|-----------:|------------:|---------:|
| real_formulario |    0.6176 |     0.8587 |      0.7413 | nan      |
| real_cupom_foto |    0.404  |     0.7358 |      0.4002 | nan      |
| real_manuscrito |    0.0922 |     0.4791 |      0.1596 |   0.9121 |

## tipo_recall_palavra

| tipo            |   EasyOCR |   RapidOCR |   Tesseract |    TrOCR |
|:----------------|----------:|-----------:|------------:|---------:|
| real_formulario |    0.5273 |     0.8538 |      0.6207 | nan      |
| real_cupom_foto |    0.3986 |     0.7597 |      0.3407 | nan      |
| real_manuscrito |    0.0961 |     0.4381 |      0.1624 |   0.9061 |

## tipo_cer_sem_acento

| tipo            |   EasyOCR |   RapidOCR |   Tesseract |    TrOCR |
|:----------------|----------:|-----------:|------------:|---------:|
| real_formulario |    0.1849 |     0.0764 |      0.3044 | nan      |
| real_cupom_foto |    0.2905 |     0.1722 |      0.6635 | nan      |
| real_manuscrito |    0.4752 |     0.267  |      0.5337 |   0.0369 |

## tipo_tempo_ocr_s

| tipo            |   EasyOCR |   RapidOCR |   Tesseract |    TrOCR |
|:----------------|----------:|-----------:|------------:|---------:|
| real_formulario |    5.5676 |     1.4662 |      0.9586 | nan      |
| real_cupom_foto |    3.3756 |     0.5506 |      0.9578 | nan      |
| real_manuscrito |    0.7372 |     0.5521 |      0.4792 |   2.0536 |

## delta_preproc

| tipo            |   EasyOCR |   RapidOCR |   Tesseract |    TrOCR |
|:----------------|----------:|-----------:|------------:|---------:|
| real_formulario |    0.05   |    -0.0031 |     -0.0457 | nan      |
| real_cupom_foto |    0      |     0      |      0      | nan      |
| real_manuscrito |   -0.0051 |    -0.0377 |      0.0642 |  -0.0009 |

## tempo_preproc

| tipo            |   tempo_preproc_s |
|:----------------|------------------:|
| real_cupom_foto |            0.0041 |
| real_formulario |            0.1401 |
| real_manuscrito |            0.0196 |