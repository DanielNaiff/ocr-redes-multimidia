"""Pré-processamento ADAPTATIVO aplicado antes do OCR.

A versão 1 deste trabalho usava um pipeline fixo (mediana 3x3 + binarização de Otsu). Nos documentos
reais ela piorou o resultado em até 60 p.p.: em texto pequeno (letras de 6-8 px, como nos formulários
do FUNSD) o filtro e a binarização apagam e fundem os traços. A versão 2 se adapta ao documento:

1. Estima a altura típica dos caracteres (componentes conexos da imagem binarizada).
2. Se o texto for pequeno, AMPLIA a imagem (interpolação bicúbica) até ~30 px de altura de caractere,
   faixa em que os reconhecedores foram treinados (Tesseract recomenda ~300 DPI).
3. Corrige a iluminação (divide a imagem pelo fundo estimado por fechamento morfológico,
   com janela proporcional ao tamanho da letra) -> remove sombras e gradientes de fotos.
4. Corrige a inclinação (deskew) pelo perfil de projeção horizontal.
5. NÃO binariza: entrega tons de cinza, preservando a informação de borda que as redes neurais usam.
"""
from __future__ import annotations

import cv2
import numpy as np

ALTURA_ALVO = 30  # px de altura de caractere desejada
ESCALA_MAX = 3.0
LADO_MAX = 4000


def altura_caracteres(cinza: np.ndarray) -> float | None:
    """Mediana da altura dos componentes conexos com tamanho de caractere."""
    _, b = cv2.threshold(cinza, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    n, _, stats, _ = cv2.connectedComponentsWithStats(b, connectivity=8)
    H, W = cinza.shape
    hs = [s[cv2.CC_STAT_HEIGHT] for s in stats[1:]
          if 4 <= s[cv2.CC_STAT_HEIGHT] <= 0.25 * H and s[cv2.CC_STAT_WIDTH] <= 0.3 * W
          and s[cv2.CC_STAT_AREA] >= 10]
    return float(np.median(hs)) if len(hs) >= 8 else None


def corrigir_iluminacao(cinza: np.ndarray, altura_letra: float) -> np.ndarray:
    k = int(max(15, 2.5 * altura_letra)) | 1
    fundo = cv2.morphologyEx(cinza, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    return cv2.divide(cinza, fundo, scale=255)


def estimar_inclinacao(binaria_inv: np.ndarray) -> float:
    """Ângulo (graus) que maximiza a variância do perfil de projeção horizontal."""
    h, w = binaria_inv.shape
    f = min(1.0, 1000 / max(h, w))
    peq = cv2.resize(binaria_inv, (int(w * f), int(h * f))) if f < 1 else binaria_inv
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


def parece_foto(cinza: np.ndarray) -> bool:
    """Scans têm fundo claro quase uniforme (>79% dos pixels acima de 200 nos dados medidos);
    fotos têm mesa, sombra e bordas escuras (<50%). Limiar no meio: 60%."""
    return float((cinza > 200).mean()) < LIMIAR_FUNDO_CLARO


LIMIAR_FUNDO_CLARO = 0.6


def preprocessar(img_bgr: np.ndarray, info: dict | None = None) -> np.ndarray:
    """Pré-processamento seletivo: só é aplicado a documentos digitalizados (scans).
    Em fotos, todas as variantes testadas (ampliação, correção de iluminação, deskew) pioraram
    os três motores, então a imagem segue inalterada."""
    cinza = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    if parece_foto(cinza):
        if info is not None:
            info.update({"modo": "foto (sem pré-processamento)", "escala": 1.0, "deskew_graus": 0.0})
        return img_bgr
    if np.median(cinza) < 110:  # texto claro em fundo escuro (slides): inverte
        cinza = 255 - cinza
    h = altura_caracteres(cinza) or ALTURA_ALVO
    escala = float(np.clip(ALTURA_ALVO / h, 1.0, ESCALA_MAX))
    escala = min(escala, LADO_MAX / max(cinza.shape))
    if escala > 1.15:
        cinza = cv2.resize(cinza, None, fx=escala, fy=escala, interpolation=cv2.INTER_CUBIC)
    else:
        escala = 1.0
    cinza = corrigir_iluminacao(cinza, h * escala)
    _, b = cv2.threshold(cinza, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ang = estimar_inclinacao(b)
    if abs(ang) >= 0.5:
        cinza = rotacionar(cinza, ang)
    if info is not None:
        info.update({"modo": "scan", "altura_letra_px": h, "escala": escala, "deskew_graus": ang})
    return cv2.cvtColor(cinza, cv2.COLOR_GRAY2BGR)
