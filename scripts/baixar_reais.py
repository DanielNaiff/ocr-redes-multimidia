"""Baixa e prepara conjuntos públicos de documentos reais com transcrição oficial.

Conjuntos suportados:
- real_formulario: FUNSD
- real_cupom_foto: CORD v2
- real_manuscrito: IAM Handwriting (split de teste de Aachen)
- real_formulario_pt: XFUND-pt
- real_cupom_scan: SROIE

Uso:
    python scripts/baixar_reais.py
    python scripts/baixar_reais.py --n-form 20 --n-cupom 20 --n-manuscrito 50 --n-cupom-scan 30
"""

import argparse
import io
import json
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

RAIZ = Path(__file__).resolve().parent.parent
if str(RAIZ) not in sys.path:
    sys.path.insert(0, str(RAIZ))

from ocr_bench.engines import destokenizar


def _ordenar_em_linhas(itens) -> str:
    """Agrupa caixas anotadas em linhas e une fragmentos de pontuação próximos."""
    if not itens:
        return ""
    cx = []
    for box, txt in itens:
        b = np.asarray(box, float).reshape(-1, 2)
        cx.append(((b[:, 1].min() + b[:, 1].max()) / 2, np.ptp(b[:, 1]), b[:, 0].min(), b[:, 0].max(), txt))
    cx.sort(key=lambda c: c[0])
    alt = float(np.median([c[1] for c in cx])) or 1.0
    linhas = []
    for c in cx:
        if linhas and abs(c[0] - linhas[-1][0][0]) < 0.5 * alt:
            linhas[-1].append(c)
        else:
            linhas.append([c])
    saida = []
    for l in linhas:
        l.sort(key=lambda c: c[2])
        s = l[0][4]
        for ant, c in zip(l, l[1:]):
            colar = c[2] - ant[3] < 0.3 * alt and (c[4][0] in ",.:;)/-%" or ant[4][-1] in "(/-$")
            s += ("" if colar else " ") + c[4]
        saida.append(s)
    return "\n".join(saida)


CACHE = RAIZ / "data" / "cache"
DESTINO = RAIZ / "data" / "reais"
URLS = {
    "funsd.zip": "https://guillaumejaume.github.io/FUNSD/dataset.zip",
    "cord.parquet": "https://huggingface.co/api/datasets/naver-clova-ix/cord-v2/parquet/default/test/0.parquet",
    "iam.parquet": "https://huggingface.co/api/datasets/Teklia/IAM-line/parquet/default/test/0.parquet",
    "xfund_pt.json": "https://github.com/doc-analysis/XFUND/releases/download/v1.0/pt.val.json",
    "xfund_pt.zip": "https://github.com/doc-analysis/XFUND/releases/download/v1.0/pt.val.zip",
    "sroie.parquet": "https://huggingface.co/api/datasets/rth/sroie-2019-v2/parquet/default/test/0.parquet",
}


def baixar(nome: str) -> Path:
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / nome
    if not p.exists():
        print(f"Baixando {nome}...", flush=True)
        req = urllib.request.Request(URLS[nome], headers={"User-Agent": "ocr-bench-academico"})
        with urllib.request.urlopen(req) as r, open(p, "wb") as f:
            shutil.copyfileobj(r, f)
    return p


def _pasta(tipo: str) -> Path:
    p = DESTINO / tipo
    if p.exists():
        shutil.rmtree(p)
    p.mkdir(parents=True)
    return p


def preparar_funsd(n: int):
    pasta = _pasta("real_formulario")
    with zipfile.ZipFile(baixar("funsd.zip")) as z:
        anots = sorted(x for x in z.namelist() if x.startswith("dataset/testing_data/annotations/") and x.endswith(".json"))
        for a in anots[:n]:
            nome = Path(a).stem
            dados = json.loads(z.read(a))
            itens = []
            for ent in dados["form"]:
                for w in ent.get("words", []):
                    x0, y0, x1, y1 = w["box"]
                    if w["text"].strip():
                        itens.append(([[x0, y0], [x1, y1]], w["text"].strip()))
            img = z.read(f"dataset/testing_data/images/{nome}.png")
            Image.open(io.BytesIO(img)).convert("RGB").save(pasta / f"{nome}.png")
            (pasta / f"{nome}.txt").write_text(_ordenar_em_linhas(itens), encoding="utf-8")
    print(f"FUNSD: {min(n, len(anots))} formulários")


def preparar_cord(n: int):
    pasta = _pasta("real_cupom_foto")
    df = pd.read_parquet(baixar("cord.parquet"))
    for i, row in df.head(n).iterrows():
        gt = json.loads(row["ground_truth"])
        itens = []
        for linha in gt["valid_line"]:
            for w in linha["words"]:
                q = w["quad"]
                if w["text"].strip():
                    itens.append(([[q["x1"], q["y1"]], [q["x2"], q["y2"]], [q["x3"], q["y3"]], [q["x4"], q["y4"]]],
                                  w["text"].strip()))
        nome = f"cord_{i:03d}"
        Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB").save(pasta / f"{nome}.png")
        (pasta / f"{nome}.txt").write_text(_ordenar_em_linhas(itens), encoding="utf-8")
    print(f"CORD: {min(n, len(df))} cupons")


def preparar_iam(n: int):
    pasta = _pasta("real_manuscrito")
    df = pd.read_parquet(baixar("iam.parquet"))
    passo = max(1, len(df) // n)
    for _, (i, row) in enumerate(df.iloc[::passo].head(n).iterrows()):
        nome = f"iam_{i:04d}"
        Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB").save(pasta / f"{nome}.png")
        (pasta / f"{nome}.txt").write_text(destokenizar(row["text"]), encoding="utf-8")
    print(f"IAM: {n} linhas manuscritas")


def preparar_xfund(n: int, largura_max: int = 1654):
    """Reduz imagens de 300 DPI (2480 px) para 200 DPI (1654 px) para manter tempo de CPU viável."""
    pasta = _pasta("real_formulario_pt")
    docs = json.loads(baixar("xfund_pt.json").read_text(encoding="utf-8"))["documents"]
    with zipfile.ZipFile(baixar("xfund_pt.zip")) as z:
        for doc in docs[:n]:
            itens = []
            for ent in doc["document"]:
                for w in ent.get("words", []):
                    texto_w = w["text"].strip()
                    if texto_w:
                        box = [[w["box"][0], w["box"][1]], [w["box"][2], w["box"][3]]]
                        itens.append((box, texto_w))
            im = Image.open(io.BytesIO(z.read(doc["img"]["fname"]))).convert("RGB")
            if im.width > largura_max:
                im = im.resize((largura_max, round(im.height * largura_max / im.width)), Image.LANCZOS)
            nome = Path(doc["img"]["fname"]).stem
            im.save(pasta / f"{nome}.png")
            (pasta / f"{nome}.txt").write_text(_ordenar_em_linhas(itens), encoding="utf-8")
    print(f"XFUND-pt: {min(n, len(docs))} formulários em português")


def preparar_sroie(n: int):
    pasta = _pasta("real_cupom_scan")
    df = pd.read_parquet(baixar("sroie.parquet"))
    for i, row in df.head(n).iterrows():
        o = row["objects"]
        itens = []
        for bb, t in zip(o["bbox"], o["text"]):
            xs, ys = np.asarray(bb[0], float), np.asarray(bb[1], float)
            if str(t).strip():
                itens.append((np.stack([xs, ys], 1), str(t).strip()))
        nome = f"sroie_{i:03d}"
        Image.open(io.BytesIO(row["image"]["bytes"])).convert("RGB").save(pasta / f"{nome}.png")
        (pasta / f"{nome}.txt").write_text(_ordenar_em_linhas(itens), encoding="utf-8")
    # O gabarito oficial do SROIE está todo em maiúsculas; o marcador sinaliza comparação case-insensitive
    (pasta / "_gabarito_em_maiusculas").write_text("", encoding="utf-8")
    print(f"SROIE: {min(n, len(df))} cupons escaneados")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-form", type=int, default=15)
    ap.add_argument("--n-cupom", type=int, default=15)
    ap.add_argument("--n-manuscrito", type=int, default=30)
    ap.add_argument("--n-form-pt", type=int, default=15)
    ap.add_argument("--n-cupom-scan", type=int, default=15)
    a = ap.parse_args()
    preparar_funsd(a.n_form)
    preparar_cord(a.n_cupom)
    preparar_iam(a.n_manuscrito)
    preparar_xfund(a.n_form_pt)
    preparar_sroie(a.n_cupom_scan)
    print(f"Pronto: {DESTINO}")


if __name__ == "__main__":
    main()
