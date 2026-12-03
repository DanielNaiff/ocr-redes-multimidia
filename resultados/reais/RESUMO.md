# Resumo dos resultados


## resumo

| motor     |   acuracia_char |   precisao_char |   recall_char |   precisao_palavra |   recall_palavra |   f1_palavra |    wer |    cer |   cer_sem_acento |   tempo_ocr_s |   tempo_mediano_s |   chars_por_s |
|:----------|----------------:|----------------:|--------------:|-------------------:|-----------------:|-------------:|-------:|-------:|-----------------:|--------------:|------------------:|--------------:|
| EasyOCR   |          0.6187 |          0.7009 |        0.6616 |             0.3015 |           0.2795 |       0.2878 | 0.8227 | 0.3813 |           0.3564 |        3.0806 |            1.632  |       94.6575 |
| RapidOCR  |          0.7205 |          0.8544 |        0.7462 |             0.4542 |           0.3755 |       0.4066 | 0.6533 | 0.2795 |           0.2722 |        1.069  |            0.6958 |      272.769  |
| Tesseract |          0.4293 |          0.5468 |        0.4758 |             0.3127 |           0.2789 |       0.2885 | 0.8288 | 0.5784 |           0.5594 |        0.4493 |            0.3155 |      649.058  |

## tipo_acuracia_char

| tipo            |   EasyOCR |   RapidOCR |   Tesseract |
|:----------------|----------:|-----------:|------------:|
| real_formulario |    0.8003 |     0.8636 |      0.6773 |
| real_cupom_foto |    0.6586 |     0.8499 |      0.2673 |
| real_manuscrito |    0.508  |     0.5843 |      0.3862 |

## tipo_f1_palavra

| tipo            |   EasyOCR |   RapidOCR |   Tesseract |
|:----------------|----------:|-----------:|------------:|
| real_formulario |    0.567  |     0.5578 |      0.6263 |
| real_cupom_foto |    0.3963 |     0.6886 |      0.2845 |
| real_manuscrito |    0.094  |     0.1899 |      0.1217 |

## tipo_precisao_palavra

| tipo            |   EasyOCR |   RapidOCR |   Tesseract |
|:----------------|----------:|-----------:|------------:|
| real_formulario |    0.6176 |     0.6691 |      0.6989 |
| real_cupom_foto |    0.404  |     0.7229 |      0.3096 |
| real_manuscrito |    0.0922 |     0.2125 |      0.1212 |

## tipo_recall_palavra

| tipo            |   EasyOCR |   RapidOCR |   Tesseract |
|:----------------|----------:|-----------:|------------:|
| real_formulario |    0.5273 |     0.4881 |      0.5824 |
| real_cupom_foto |    0.3986 |     0.6623 |      0.2869 |
| real_manuscrito |    0.0961 |     0.1758 |      0.1231 |

## tipo_cer_sem_acento

| tipo            |   EasyOCR |   RapidOCR |   Tesseract |
|:----------------|----------:|-----------:|------------:|
| real_formulario |    0.1849 |     0.1351 |      0.3131 |
| real_cupom_foto |    0.2905 |     0.1462 |      0.7612 |
| real_manuscrito |    0.4752 |     0.4037 |      0.5816 |

## tipo_tempo_ocr_s

| tipo            |   EasyOCR |   RapidOCR |   Tesseract |
|:----------------|----------:|-----------:|------------:|
| real_formulario |    6.032  |     2.3676 |      0.6812 |
| real_cupom_foto |    4.3958 |     0.6901 |      0.5808 |
| real_manuscrito |    0.9473 |     0.6092 |      0.2675 |

## delta_preproc

| tipo            |   EasyOCR |   RapidOCR |   Tesseract |
|:----------------|----------:|-----------:|------------:|
| real_formulario |   -0.6036 |    -0.558  |     -0.3856 |
| real_cupom_foto |   -0.1747 |    -0.1983 |     -0.0093 |
| real_manuscrito |   -0.0383 |    -0.1014 |      0.0497 |

## tempo_preproc

| tipo            |   tempo_preproc_s |
|:----------------|------------------:|
| real_cupom_foto |            0.086  |
| real_formulario |            0.1098 |
| real_manuscrito |            0.0144 |