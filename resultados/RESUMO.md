# Resumo dos resultados


## resumo

| motor     |   acuracia_char |   precisao_char |   recall_char |   precisao_palavra |   recall_palavra |   f1_palavra |    wer |    cer |   cer_sem_acento |   tempo_ocr_s |   tempo_mediano_s |   chars_por_s |
|:----------|----------------:|----------------:|--------------:|-------------------:|-----------------:|-------------:|-------:|-------:|-----------------:|--------------:|------------------:|--------------:|
| EasyOCR   |          0.9601 |          0.9763 |        0.9678 |             0.9376 |           0.9179 |       0.9274 | 0.1021 | 0.0399 |           0.0383 |        3.8985 |            3.7452 |       81.8591 |
| RapidOCR  |          0.9277 |          0.9567 |        0.9308 |             0.7479 |           0.6913 |       0.7149 | 0.3174 | 0.0723 |           0.0416 |        1.776  |            1.7943 |      179.688  |
| Tesseract |          0.9347 |          0.9786 |        0.9441 |             0.9349 |           0.9138 |       0.9226 | 0.105  | 0.0653 |           0.0623 |        0.6604 |            0.6136 |      483.255  |

## tipo_acuracia_char

| tipo           |   EasyOCR |   RapidOCR |   Tesseract |
|:---------------|----------:|-----------:|------------:|
| impresso_limpo |    0.9837 |     0.9554 |      0.9989 |
| digitalizado   |    0.85   |     0.9053 |      0.8453 |
| cupom_fiscal   |    0.9778 |     0.979  |      0.8204 |
| tabela         |    0.9839 |     0.9665 |      0.9957 |
| manuscrito     |    0.9618 |     0.8344 |      0.9445 |
| foto_celular   |    0.9752 |     0.9436 |      0.9794 |
| slide          |    0.9883 |     0.9099 |      0.9584 |

## tipo_f1_palavra

| tipo           |   EasyOCR |   RapidOCR |   Tesseract |
|:---------------|----------:|-----------:|------------:|
| impresso_limpo |    0.939  |     0.7599 |      0.9921 |
| digitalizado   |    0.8552 |     0.7624 |      0.7836 |
| cupom_fiscal   |    0.9626 |     0.8794 |      0.8677 |
| tabela         |    0.9776 |     0.8042 |      0.9799 |
| manuscrito     |    0.8558 |     0.6822 |      0.8923 |
| foto_celular   |    0.9354 |     0.6563 |      0.9969 |
| slide          |    0.9665 |     0.4597 |      0.9459 |

## tipo_precisao_palavra

| tipo           |   EasyOCR |   RapidOCR |   Tesseract |
|:---------------|----------:|-----------:|------------:|
| impresso_limpo |    0.9476 |     0.7625 |      0.9921 |
| digitalizado   |    0.8698 |     0.7746 |      0.7985 |
| cupom_fiscal   |    0.9582 |     0.8724 |      0.9505 |
| tabela         |    1      |     0.8142 |      0.9799 |
| manuscrito     |    0.8774 |     0.7442 |      0.9005 |
| foto_celular   |    0.9386 |     0.6985 |      0.9959 |
| slide          |    0.9718 |     0.5689 |      0.9267 |

## tipo_recall_palavra

| tipo           |   EasyOCR |   RapidOCR |   Tesseract |
|:---------------|----------:|-----------:|------------:|
| impresso_limpo |    0.9307 |     0.7574 |      0.9921 |
| digitalizado   |    0.8413 |     0.7508 |      0.7739 |
| cupom_fiscal   |    0.9674 |     0.8865 |      0.8006 |
| tabela         |    0.9565 |     0.7946 |      0.9799 |
| manuscrito     |    0.8359 |     0.6394 |      0.8854 |
| foto_celular   |    0.9323 |     0.6214 |      0.9979 |
| slide          |    0.9614 |     0.3891 |      0.967  |

## tipo_cer_sem_acento

| tipo           |   EasyOCR |   RapidOCR |   Tesseract |
|:---------------|----------:|-----------:|------------:|
| impresso_limpo |    0.0163 |     0.001  |      0      |
| digitalizado   |    0.1448 |     0.0624 |      0.1461 |
| cupom_fiscal   |    0.0218 |     0.0165 |      0.1767 |
| tabela         |    0.0161 |     0.0066 |      0.0043 |
| manuscrito     |    0.0342 |     0.1384 |      0.0468 |
| foto_celular   |    0.0233 |     0.0178 |      0.0206 |
| slide          |    0.0117 |     0.0487 |      0.0416 |

## tipo_tempo_ocr_s

| tipo           |   EasyOCR |   RapidOCR |   Tesseract |
|:---------------|----------:|-----------:|------------:|
| impresso_limpo |    3.5064 |     2.2836 |      0.6022 |
| digitalizado   |    4.0358 |     2.2967 |      0.8015 |
| cupom_fiscal   |    3.4234 |     1.687  |      0.5771 |
| tabela         |    3.3314 |     0.9224 |      0.4623 |
| manuscrito     |    3.4083 |     1.3882 |      0.4962 |
| foto_celular   |    5.3246 |     1.949  |      0.8169 |
| slide          |    4.2595 |     1.9052 |      0.8664 |

## delta_preproc

| tipo           |   EasyOCR |   RapidOCR |   Tesseract |
|:---------------|----------:|-----------:|------------:|
| impresso_limpo |   -0.0353 |    -0.0114 |     -0.0031 |
| digitalizado   |    0.1112 |     0.0474 |      0.1288 |
| cupom_fiscal   |   -0.1457 |    -0.0557 |      0.0644 |
| tabela         |   -0.0399 |    -0.0284 |     -0.0095 |
| manuscrito     |   -0.0309 |    -0.038  |     -0.0118 |
| foto_celular   |   -0.0744 |    -0.0029 |     -0.1053 |
| slide          |   -0.0111 |     0.0377 |      0.0212 |

## tempo_preproc

| tipo           |   tempo_preproc_s |
|:---------------|------------------:|
| cupom_fiscal   |            0.0561 |
| digitalizado   |            0.04   |
| foto_celular   |            0.0563 |
| impresso_limpo |            0.0306 |
| manuscrito     |            0.0337 |
| slide          |            0.0448 |
| tabela         |            0.0879 |

## robustez_indice

|                                  |   retencao_nivel_max |   auc_normalizada |
|:---------------------------------|---------------------:|------------------:|
| ('baixa_resolucao', 'EasyOCR')   |               0.5007 |            0.8797 |
| ('baixa_resolucao', 'RapidOCR')  |               0.9685 |            0.958  |
| ('baixa_resolucao', 'Tesseract') |               0.9575 |            0.9909 |
| ('baixo_contraste', 'EasyOCR')   |               0.9786 |            0.9905 |
| ('baixo_contraste', 'RapidOCR')  |               0.9996 |            1.0006 |
| ('baixo_contraste', 'Tesseract') |               1      |            1      |
| ('compressao_jpeg', 'EasyOCR')   |               0.9937 |            1.0006 |
| ('compressao_jpeg', 'RapidOCR')  |               0.9595 |            0.932  |
| ('compressao_jpeg', 'Tesseract') |               0.9946 |            0.9988 |
| ('desfoque', 'EasyOCR')          |               0.055  |            0.7076 |
| ('desfoque', 'RapidOCR')         |               0.8871 |            0.923  |
| ('desfoque', 'Tesseract')        |               0.5878 |            0.8976 |
| ('rotacao', 'EasyOCR')           |               0.2975 |            0.5756 |
| ('rotacao', 'RapidOCR')          |               1.0003 |            0.9998 |
| ('rotacao', 'Tesseract')         |               0.2649 |            0.6268 |
| ('ruido_gaussiano', 'EasyOCR')   |               0.9972 |            1.0011 |
| ('ruido_gaussiano', 'RapidOCR')  |               0.9859 |            0.9972 |
| ('ruido_gaussiano', 'Tesseract') |               0      |            0.6    |

## robustez_geral

| motor     |   auc_normalizada |
|:----------|------------------:|
| RapidOCR  |            0.9684 |
| EasyOCR   |            0.8592 |
| Tesseract |            0.8523 |