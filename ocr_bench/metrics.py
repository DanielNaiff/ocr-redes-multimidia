"""Métricas de avaliação de OCR.

Todas as métricas comparam o texto reconhecido (hipótese) com o gabarito
(ground truth) depois de normalizar espaços em branco (quebras de linha e
múltiplos espaços viram um único espaço), pois a ordem de leitura/linhas não é
o foco da comparação.

Nível de caractere (alinhamento de Levenshtein):
    S = substituições, D = deleções, I = inserções, N = len(gabarito)
    corretos  = N - S - D
    CER       = (S + D + I) / N
    acurácia  = max(0, 1 - CER)
    precisão  = corretos / len(hipótese)   -> quanto do que o OCR produziu está certo
    recall    = corretos / N               -> quanto do gabarito o OCR recuperou

Nível de palavra (multiconjunto de tokens, sem pontuação nas bordas):
    precisão = |gab ∩ hip| / |hip|,  recall = |gab ∩ hip| / |gab|,  F1 harmônica
    WER      = distância de edição entre as sequências de palavras / nº palavras do gabarito
"""
from __future__ import annotations

import re
import string
import unicodedata
from collections import Counter

from rapidfuzz.distance import Levenshtein

_PONTUACAO = string.punctuation + "“”‘’«»–—•…"


def normalizar(texto: str) -> str:
    return re.sub(r"\s+", " ", texto or "").strip()


def remover_acentos(texto: str) -> str:
    nfkd = unicodedata.normalize("NFKD", texto)
    return "".join(c for c in nfkd if not unicodedata.combining(c))


def tokens(texto: str) -> list[str]:
    saida = []
    for t in normalizar(texto).split(" "):
        t = t.strip(_PONTUACAO)
        if t:
            saida.append(t)
    return saida


def metricas_caractere(gab: str, hip: str) -> dict:
    gab, hip = normalizar(gab), normalizar(hip)
    n = max(len(gab), 1)
    ops = Levenshtein.editops(gab, hip)
    s = sum(1 for o in ops if o.tag == "replace")
    d = sum(1 for o in ops if o.tag == "delete")
    i = sum(1 for o in ops if o.tag == "insert")
    corretos = len(gab) - s - d
    cer = (s + d + i) / n
    return {
        "cer": cer,
        "acuracia_char": max(0.0, 1.0 - cer),
        "precisao_char": corretos / len(hip) if hip else 0.0,
        "recall_char": corretos / n,
    }


def metricas_palavra(gab: str, hip: str) -> dict:
    tg, th = tokens(gab), tokens(hip)
    inter = sum((Counter(tg) & Counter(th)).values())
    p = inter / len(th) if th else 0.0
    r = inter / len(tg) if tg else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    wer = Levenshtein.distance(tg, th) / max(len(tg), 1)
    return {"precisao_palavra": p, "recall_palavra": r, "f1_palavra": f1, "wer": wer}


def avaliar(gab: str, hip: str) -> dict:
    m = {**metricas_caractere(gab, hip), **metricas_palavra(gab, hip)}
    # CER insensível a acentos e caixa: separa erro de "leitura" de erro de diacrítico
    m["cer_sem_acento"] = metricas_caractere(
        remover_acentos(gab).lower(), remover_acentos(hip).lower()
    )["cer"]
    return m
