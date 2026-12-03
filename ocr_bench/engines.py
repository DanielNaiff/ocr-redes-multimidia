"""Adaptadores para os motores de OCR comparados no benchmark.

Motores suportados:
- Tesseract (LSTM, clássico)
- RapidOCR (DBNet + PP-OCRv5 latino via ONNX)
- EasyOCR (CRAFT + CRNN em PyTorch)
- TrOCR (detector DBNet + Transformer encoder-decoder para manuscritos)
"""

import os
import re
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

import numpy as np

from . import RAIZ

MODELOS = RAIZ / "modelos"


def _sem_ca_invalido():
    """Remove variáveis de certificado SSL quando apontam para arquivo inexistente."""
    for v in ("CURL_CA_BUNDLE", "REQUESTS_CA_BUNDLE", "SSL_CERT_FILE"):
        if v in os.environ and not Path(os.environ[v]).exists():
            os.environ.pop(v)


def _baixar(url: str, destino: Path) -> Path:
    if not destino.exists():
        destino.parent.mkdir(parents=True, exist_ok=True)
        req = urllib.request.Request(url, headers={"User-Agent": "ocr-bench-academico"})
        with urllib.request.urlopen(req) as r, open(destino, "wb") as f:
            shutil.copyfileobj(r, f)
    return destino


def _tesseract_exe() -> str | None:
    for c in (shutil.which("tesseract"), r"C:\Program Files\Tesseract-OCR\tesseract.exe", "/usr/bin/tesseract"):
        if c and Path(c).exists():
            return c
    return None


def _agrupar_linhas(itens: list[tuple[np.ndarray, str]]) -> list[list[tuple]]:
    """Agrupa caixas de texto em linhas pelo centro vertical."""
    caixas = []
    for box, txt in itens:
        b = np.asarray(box, dtype=float).reshape(-1, 2)
        y0, y1 = b[:, 1].min(), b[:, 1].max()
        x0, x1 = b[:, 0].min(), b[:, 0].max()
        yc = (y0 + y1) / 2
        altura = y1 - y0
        caixas.append((yc, altura, x0, x1, y0, y1, txt))

    caixas.sort(key=lambda c: c[0])
    alt_med = float(np.median([c[1] for c in caixas])) or 1.0

    linhas: list[list] = []
    for caixa in caixas:
        if linhas and abs(caixa[0] - linhas[-1][0][0]) < 0.5 * alt_med:
            linhas[-1].append(caixa)
        else:
            linhas.append([caixa])

    ordenadas = []
    for linha in linhas:
        ordenadas.append(sorted(linha, key=lambda c: c[2]))
    return ordenadas


def _ordenar_em_linhas(itens: list[tuple[np.ndarray, str]]) -> str:
    """Ordena o texto reconhecido de cima para baixo e da esquerda para a direita."""
    if not itens:
        return ""
    linhas_texto = []
    for linha in _agrupar_linhas(itens):
        palavras = [caixa[6] for caixa in linha]
        linhas_texto.append(" ".join(palavras))
    return "\n".join(linhas_texto)


class Motor:
    nome = "base"
    tipos: tuple[str, ...] | None = None

    def __init__(self):
        self._carregado = False
        self.tempo_carga = 0.0

    def aplicavel(self, tipo: str) -> bool:
        return self.tipos is None or any(t in tipo for t in self.tipos)

    def carregar(self):
        if not self._carregado:
            _sem_ca_invalido()
            t0 = time.perf_counter()
            self._carregar()
            self.tempo_carga = time.perf_counter() - t0
            self._carregado = True

    def reconhecer(self, img_bgr: np.ndarray) -> str:
        self.carregar()
        return self._reconhecer(img_bgr)

    def _carregar(self):
        raise NotImplementedError

    def _reconhecer(self, img):
        raise NotImplementedError


class Tesseract(Motor):
    nome = "Tesseract"

    def __init__(self, idioma: str = "por+eng", psm: int = 3, psm_reserva: int = 6):
        super().__init__()
        self.idioma = idioma
        self.psm = psm
        self.psm_reserva = psm_reserva

    def _carregar(self):
        self._exe = _tesseract_exe()
        if not self._exe:
            raise RuntimeError("Executavel do Tesseract nao encontrado no PATH.")
        self._args = ["-l", self.idioma, "--oem", "1"]
        local = RAIZ / "tessdata"
        if all((local / f"{i}.traineddata").exists() for i in self.idioma.split("+")):
            self._args += ["--tessdata-dir", str(local)]

    def _rodar(self, png: bytes, psm: int) -> str:
        r = subprocess.run(
            [self._exe, "stdin", "stdout", *self._args, "--psm", str(psm)],
            input=png,
            capture_output=True,
            check=True,
        )
        return r.stdout.decode("utf-8", errors="replace")

    def _reconhecer(self, img):
        import cv2

        png = cv2.imencode(".png", img)[1].tobytes()
        texto = self._rodar(png, self.psm)
        # Em fotos, psm 3 pode falhar na análise de layout e retornar saída vazia
        if self.psm_reserva and sum(c.isalnum() for c in texto) < 10:
            texto = self._rodar(png, self.psm_reserva)
        return texto


class RapidOCR(Motor):
    nome = "RapidOCR"
    _BASE = "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0"

    def __init__(self, latino: bool = True):
        super().__init__()
        self.latino = latino

    def _carregar(self):
        from rapidocr_onnxruntime import RapidOCR as _R

        if self.latino:
            rec = _baixar(
                f"{self._BASE}/onnx/PP-OCRv5/rec/latin_PP-OCRv5_rec_mobile.onnx",
                MODELOS / "paddle" / "latin_rec.onnx",
            )
            keys = _baixar(
                f"{self._BASE}/paddle/PP-OCRv5/rec/latin_PP-OCRv5_rec_mobile/ppocrv5_latin_dict.txt",
                MODELOS / "paddle" / "latin_dict.txt",
            )
            self._eng = _R(rec_model_path=str(rec), rec_keys_path=str(keys))
        else:
            self._eng = _R()

    def _reconhecer(self, img):
        # use_cls=False evita inversões indevidas de linhas em texto latino
        res, _ = self._eng(img, use_cls=False)
        return _ordenar_em_linhas([(r[0], r[1]) for r in (res or [])])

    def detectar(self, img) -> list:
        """Executa apenas a detecção de caixas de texto (DBNet)."""
        self.carregar()
        res, _ = self._eng(img, use_cls=False, use_rec=False)
        return list(res) if res is not None else []


class EasyOCR(Motor):
    nome = "EasyOCR"

    def __init__(self, idiomas=("pt", "en"), gpu: bool = False):
        super().__init__()
        self.idiomas = list(idiomas)
        self.gpu = gpu

    def _carregar(self):
        import easyocr

        pasta = MODELOS / "easyocr"
        pasta.mkdir(parents=True, exist_ok=True)
        self._eng = easyocr.Reader(self.idiomas, gpu=self.gpu, model_storage_directory=str(pasta), verbose=False)

    def _reconhecer(self, img):
        res = self._eng.readtext(img)
        return _ordenar_em_linhas([(r[0], r[1]) for r in res])


def destokenizar(t: str) -> str:
    """Remove espaços extras antes de pontuação gerados pela tokenização do IAM."""
    t = re.sub(r" ([,.;:?!)])", r"\1", t)
    t = re.sub(r"\( ", "(", t)
    t = re.sub(r" '(s|t|ll|re|ve|d|m)\b", r"'\1", t)
    t = re.sub(r'" (.*?) "', r'"\1"', t)
    return re.sub(r"[ \t]+", " ", t).strip()


class TrOCR(Motor):
    """Pipeline para manuscritos: DBNet localiza as linhas e TrOCR reconhece cada linha."""

    nome = "TrOCR"
    tipos = ("manuscrito",)

    def __init__(self, modelo: str = "microsoft/trocr-base-handwritten", detector: RapidOCR | None = None):
        super().__init__()
        self.modelo = modelo
        self._det = detector

    def _carregar(self):
        os.environ.setdefault("HF_HOME", str(MODELOS / "hf"))
        import torch
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        torch.set_num_threads(max(1, os.cpu_count() or 1))
        self._torch = torch
        self._proc = TrOCRProcessor.from_pretrained(self.modelo)
        self._mod = VisionEncoderDecoderModel.from_pretrained(self.modelo).eval()
        if self._det is None:
            self._det = RapidOCR(latino=False)

    def _linhas(self, img) -> list[np.ndarray]:
        h, w = img.shape[:2]
        if h < 200 or w / h > 6:  # imagem já recortada em uma única linha (ex.: IAM)
            return [img]
        caixas = self._det.detectar(img)
        if not caixas:
            return [img]

        itens_vazios = [(c, "") for c in caixas]
        recortes = []
        for linha in _agrupar_linhas(itens_vazios):
            x0 = min(c[2] for c in linha)
            x1 = max(c[3] for c in linha)
            y0 = min(c[4] for c in linha)
            y1 = max(c[5] for c in linha)
            margem = 0.15 * (y1 - y0)
            recorte = img[
                int(max(0, y0 - margem)):int(min(h, y1 + margem)),
                int(max(0, x0 - margem)):int(min(w, x1 + margem)),
            ]
            if recorte.size:
                recortes.append(recorte)
        return recortes

    def _reconhecer(self, img):
        import cv2
        from PIL import Image

        linhas = self._linhas(img)
        ims = [Image.fromarray(cv2.cvtColor(l, cv2.COLOR_BGR2RGB)) for l in linhas]
        with self._torch.no_grad():
            px = self._proc(images=ims, return_tensors="pt").pixel_values
            ids = self._mod.generate(px, max_new_tokens=96)
        return "\n".join(destokenizar(t) for t in self._proc.batch_decode(ids, skip_special_tokens=True))


TODOS = {"Tesseract": Tesseract, "RapidOCR": RapidOCR, "EasyOCR": EasyOCR, "TrOCR": TrOCR}


def disponiveis() -> list[str]:
    """Lista os motores cujas dependências estão disponíveis no ambiente."""
    ok = ["Tesseract"] if _tesseract_exe() else []
    for nome, mod in (("RapidOCR", "rapidocr_onnxruntime"), ("EasyOCR", "easyocr"), ("TrOCR", "transformers")):
        try:
            __import__(mod)
            ok.append(nome)
        except Exception:
            pass
    return ok


def criar(nome: str, **kwargs) -> Motor:
    return TODOS[nome](**kwargs)
