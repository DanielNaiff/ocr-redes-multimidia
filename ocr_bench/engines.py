"""Adaptadores uniformes para os motores de OCR comparados.

- Tesseract 5 (LSTM)          -> OCR "clássico": binarização interna + análise de layout + LSTM por linha
- RapidOCR (PaddleOCR / ONNX) -> deep learning: detector DBNet + reconhecedor SVTR/CRNN
- EasyOCR (PyTorch)           -> deep learning: detector CRAFT + reconhecedor CRNN

Todos recebem uma imagem BGR (numpy) e devolvem texto em ordem de leitura.
Os modelos são carregados de forma preguiçosa (lazy) e o tempo de carga é
medido separadamente do tempo de inferência.
"""
from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path

import numpy as np

from . import RAIZ


def _tesseract_exe() -> str | None:
    for c in (shutil.which("tesseract"), r"C:\Program Files\Tesseract-OCR\tesseract.exe", "/usr/bin/tesseract"):
        if c and Path(c).exists():
            return c
    return None


def _ordenar_em_linhas(itens: list[tuple[np.ndarray, str]]) -> str:
    """Agrupa caixas detectadas em linhas (por centro vertical) e ordena da esquerda p/ direita."""
    if not itens:
        return ""
    caixas = []
    for box, txt in itens:
        b = np.asarray(box, dtype=float).reshape(-1, 2)
        y0, y1 = b[:, 1].min(), b[:, 1].max()
        caixas.append(((y0 + y1) / 2, y1 - y0, b[:, 0].min(), txt))
    caixas.sort(key=lambda c: c[0])
    alt_med = float(np.median([c[1] for c in caixas])) or 1.0
    linhas: list[list] = []
    for c in caixas:
        if linhas and abs(c[0] - linhas[-1][0][0]) < 0.5 * alt_med:
            linhas[-1].append(c)
        else:
            linhas.append([c])
    return "\n".join(" ".join(c[3] for c in sorted(l, key=lambda c: c[2])) for l in linhas)


class Motor:
    nome = "base"

    def __init__(self):
        self._carregado = False
        self.tempo_carga = 0.0

    def carregar(self):
        if not self._carregado:
            t0 = time.perf_counter()
            self._carregar()
            self.tempo_carga = time.perf_counter() - t0
            self._carregado = True

    def reconhecer(self, img_bgr: np.ndarray) -> str:
        self.carregar()
        return self._reconhecer(img_bgr)

    def _carregar(self):  # pragma: no cover - interface
        raise NotImplementedError

    def _reconhecer(self, img):  # pragma: no cover - interface
        raise NotImplementedError


class Tesseract(Motor):
    nome = "Tesseract"

    def __init__(self, idioma: str = "por", psm: int = 3):
        super().__init__()
        self.idioma, self.psm = idioma, psm

    def _carregar(self):
        # Chamada direta ao executável (imagem via stdin, texto via stdout).
        # Obs.: o tempo medido inclui criar o processo (~dezenas de ms).
        self._exe = _tesseract_exe()
        self._args = ["-l", self.idioma, "--oem", "1", "--psm", str(self.psm)]
        local = RAIZ / "tessdata"
        if (local / f"{self.idioma}.traineddata").exists():
            self._args += ["--tessdata-dir", str(local)]

    def _reconhecer(self, img):
        import cv2

        ok, png = cv2.imencode(".png", img)
        r = subprocess.run([self._exe, "stdin", "stdout", *self._args], input=png.tobytes(),
                           capture_output=True, check=True)
        return r.stdout.decode("utf-8", errors="replace")


class RapidOCR(Motor):
    nome = "RapidOCR"

    def _carregar(self):
        from rapidocr_onnxruntime import RapidOCR as _R

        self._eng = _R()

    def _reconhecer(self, img):
        # use_cls=False: o classificador de orientação 0/180° do PP-OCR invertia linhas
        # corretas de texto em português (perda de linhas inteiras); documentos não chegam invertidos.
        res, _ = self._eng(img, use_cls=False)
        return _ordenar_em_linhas([(r[0], r[1]) for r in (res or [])])


class EasyOCR(Motor):
    nome = "EasyOCR"

    def __init__(self, idiomas=("pt",), gpu: bool = False):
        super().__init__()
        self.idiomas, self.gpu = list(idiomas), gpu

    def _carregar(self):
        import easyocr

        modelos = RAIZ / "modelos" / "easyocr"
        modelos.mkdir(parents=True, exist_ok=True)
        self._eng = easyocr.Reader(self.idiomas, gpu=self.gpu, model_storage_directory=str(modelos), verbose=False)

    def _reconhecer(self, img):
        res = self._eng.readtext(img)
        return _ordenar_em_linhas([(r[0], r[1]) for r in res])


TODOS = {"Tesseract": Tesseract, "RapidOCR": RapidOCR, "EasyOCR": EasyOCR}


def disponiveis() -> list[str]:
    """Motores cujas dependências estão instaladas."""
    ok = ["Tesseract"] if _tesseract_exe() else []
    for nome, mod in (("RapidOCR", "rapidocr_onnxruntime"), ("EasyOCR", "easyocr")):
        try:
            __import__(mod)
            ok.append(nome)
        except Exception:
            pass
    return ok


def criar(nome: str) -> Motor:
    return TODOS[nome]()
