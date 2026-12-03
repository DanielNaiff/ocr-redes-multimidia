"""Pipeline de pré-processamento clássico (visão computacional) aplicado antes do OCR.

Etapas: tons de cinza -> correção de iluminação (divisão pelo fundo estimado)
-> remoção de ruído (filtro de mediana) -> correção de inclinação (deskew)
-> binarização de Otsu.
"""
from __future__ import annotations

import cv2
import numpy as np


def corrigir_iluminacao(cinza: np.ndarray) -> np.ndarray:
    """Estima o fundo com fechamento morfológico grande e normaliza (remove sombras/gradientes)."""
    k = max(15, (min(cinza.shape) // 30) | 1)
    fundo = cv2.morphologyEx(cinza, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    norm = cv2.divide(cinza, fundo, scale=255)
    return norm


def estimar_inclinacao(binaria_inv: np.ndarray) -> float:
    """Ângulo (graus) que maximiza a variância do perfil de projeção horizontal."""
    h, w = binaria_inv.shape
    peq = cv2.resize(binaria_inv, (w // 2, h // 2)) if max(h, w) > 1200 else binaria_inv
    centro = (peq.shape[1] / 2, peq.shape[0] / 2)
    melhor, melhor_score = 0.0, -1.0
    for ang in np.arange(-15, 15.01, 0.5):
        M = cv2.getRotationMatrix2D(centro, ang, 1.0)
        rot = cv2.warpAffine(peq, M, (peq.shape[1], peq.shape[0]), flags=cv2.INTER_NEAREST)
        score = float(np.var(rot.sum(axis=1)))
        if score > melhor_score:
            melhor, melhor_score = ang, score
    return melhor


def rotacionar(img: np.ndarray, ang: float, borda=255) -> np.ndarray:
    h, w = img.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    cos, sen = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * sen + w * cos), int(h * cos + w * sen)
    M[0, 2] += nw / 2 - w / 2
    M[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(img, M, (nw, nh), flags=cv2.INTER_CUBIC, borderValue=borda)


def preprocessar(img_bgr: np.ndarray) -> np.ndarray:
    cinza = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    # documentos de fundo escuro (ex.: slides) são invertidos para texto escuro em fundo claro
    if np.median(cinza) < 110:
        cinza = 255 - cinza
    cinza = corrigir_iluminacao(cinza)
    cinza = cv2.medianBlur(cinza, 3)
    _, binaria = cv2.threshold(cinza, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    ang = estimar_inclinacao(255 - binaria)
    if abs(ang) >= 0.5:
        binaria = rotacionar(binaria, ang)
    return cv2.cvtColor(binaria, cv2.COLOR_GRAY2BGR)
