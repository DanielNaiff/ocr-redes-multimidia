"""Degradações controladas para o experimento de robustez.

Cada degradação recebe a imagem BGR e um índice de nível 0..4 (0 = sem degradação).
Os valores reais de cada nível ficam em NIVEIS para aparecerem nos gráficos/relatório.
"""
from __future__ import annotations

import cv2
import numpy as np

from .preprocess import rotacionar

NIVEIS = {
    "ruido_gaussiano": {"rotulo": "Ruído gaussiano (σ)", "valores": [0, 15, 30, 50, 75]},
    "desfoque": {"rotulo": "Desfoque gaussiano (σ px)", "valores": [0, 1.0, 1.8, 2.6, 3.5]},
    "rotacao": {"rotulo": "Rotação (graus)", "valores": [0, 2, 5, 10, 15]},
    "compressao_jpeg": {"rotulo": "Compressão JPEG (qualidade)", "valores": [100, 30, 15, 8, 4]},
    "baixa_resolucao": {"rotulo": "Resolução (fator de escala)", "valores": [1.0, 0.6, 0.45, 0.35, 0.25]},
    "baixo_contraste": {"rotulo": "Contraste (fator)", "valores": [1.0, 0.5, 0.3, 0.18, 0.1]},
}


def ruido_gaussiano(img, sigma, rng=None):
    if sigma <= 0:
        return img
    rng = rng or np.random.default_rng(0)
    r = rng.normal(0, sigma, img.shape)
    return np.clip(img.astype(float) + r, 0, 255).astype(np.uint8)


def desfoque(img, sigma):
    return img if sigma <= 0 else cv2.GaussianBlur(img, (0, 0), sigma)


def rotacao(img, graus):
    return img if graus == 0 else rotacionar(img, graus, borda=(255, 255, 255))


def compressao_jpeg(img, qualidade):
    if qualidade >= 100:
        return img
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(qualidade)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def baixa_resolucao(img, fator):
    """Simula digitalização em DPI menor: reduz e volta ao tamanho original."""
    if fator >= 1:
        return img
    h, w = img.shape[:2]
    peq = cv2.resize(img, (max(1, int(w * fator)), max(1, int(h * fator))), interpolation=cv2.INTER_AREA)
    return cv2.resize(peq, (w, h), interpolation=cv2.INTER_LINEAR)


def baixo_contraste(img, fator):
    """Comprime a faixa dinâmica em torno de um cinza claro (texto 'apagado')."""
    if fator >= 1:
        return img
    return np.clip(200 + (img.astype(float) - 200) * fator, 0, 255).astype(np.uint8)


FUNCOES = {
    "ruido_gaussiano": ruido_gaussiano,
    "desfoque": desfoque,
    "rotacao": rotacao,
    "compressao_jpeg": compressao_jpeg,
    "baixa_resolucao": baixa_resolucao,
    "baixo_contraste": baixo_contraste,
}


def aplicar(img, tipo: str, nivel: int):
    valor = NIVEIS[tipo]["valores"][nivel]
    return FUNCOES[tipo](img, valor), valor
