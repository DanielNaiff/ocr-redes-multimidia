"""Executa os experimentos do trabalho de OCR e gera relatório + gráficos.

Experimento 1 (tipos de documento):
    motores x tipos de documento x {sem, com pré-processamento}
Experimento 2 (robustez):
    motores x 6 degradações x 5 níveis, sobre formulários sintéticos limpos

Uso:
    python run_benchmark.py                    # completo (padrão: 8 docs/tipo)
    python run_benchmark.py --rapido           # 2 docs/tipo, 2 docs na robustez (teste)
    python run_benchmark.py --motores Tesseract RapidOCR --sem-robustez
    python run_benchmark.py --so-relatorio     # refaz só gráficos/HTML a partir dos CSVs
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from ocr_bench import RAIZ, degrade, engines, generator, metrics, preprocess, report


def _log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def _rodar(motor, img):
    t0 = time.perf_counter()
    texto = motor.reconhecer(img)
    return texto, time.perf_counter() - t0


def experimento_tipos(docs, motores, com_preproc, pasta_saidas):
    linhas = []
    total = sum(m.aplicavel(d["tipo"]) for d in docs for m in motores) * (2 if com_preproc else 1)
    k, t_ini = 0, time.perf_counter()
    for d in docs:
        img = cv2.imread(d["imagem"])
        t0 = time.perf_counter()
        info_pp: dict = {}
        img_pp = preprocess.preprocessar(img, info_pp) if com_preproc else None
        t_pp = time.perf_counter() - t0
        for pp in ([False, True] if com_preproc else [False]):
            entrada = img_pp if pp else img
            for m in motores:
                if not m.aplicavel(d["tipo"]):  # ex.: TrOCR só em manuscritos
                    continue
                texto, dt = _rodar(m, entrada)
                k += 1
                # gabarito todo em maiúsculas (convenção do SROIE): compara sem diferenciar caixa
                r = metrics.avaliar(d["gabarito"], texto.upper() if d.get("maiusculas") else texto)
                linhas.append({"id": d["id"], "tipo": d["tipo"], "motor": m.nome, "preproc": pp,
                               "tempo_ocr_s": dt, "tempo_preproc_s": t_pp if pp else 0.0,
                               "tempo_total_s": dt + (t_pp if pp else 0.0),
                               "n_chars_gabarito": len(metrics.normalizar(d["gabarito"])),
                               "largura": img.shape[1], "altura": img.shape[0],
                               "modo_preproc": info_pp.get("modo", "") if pp else "",
                               "escala_preproc": info_pp.get("escala", 1.0) if pp else 1.0, **r})
                gab = pasta_saidas / "_gabarito"
                gab.mkdir(parents=True, exist_ok=True)
                (gab / f"{d['id']}.txt").write_text(d["gabarito"], encoding="utf-8")
                out = pasta_saidas / m.nome / ("com_preproc" if pp else "sem_preproc")
                out.mkdir(parents=True, exist_ok=True)
                (out / f"{d['id']}.txt").write_text(texto, encoding="utf-8")
                if k % 10 == 0 or k == total:
                    el = time.perf_counter() - t_ini
                    _log(f"[exp1] {k}/{total}  ~{el / k * (total - k) / 60:.1f} min restantes")
    return pd.DataFrame(linhas)


def experimento_robustez(docs, motores):
    linhas = []
    tipos_deg = list(degrade.NIVEIS)
    motores = [m for m in motores if any(m.aplicavel(d["tipo"]) for d in docs)]
    total = len(docs) * len(motores) * (1 + len(tipos_deg) * 4)
    k, t_ini = 0, time.perf_counter()
    for d in docs:
        img = cv2.imread(d["imagem"])
        for m in motores:
            # nível 0 (sem degradação) é comum a todas as degradações: roda uma vez
            texto, dt = _rodar(m, img)
            k += 1
            base = metrics.avaliar(d["gabarito"], texto)
            for tdeg in tipos_deg:
                linhas.append({"id": d["id"], "motor": m.nome, "degradacao": tdeg, "nivel": 0,
                               "valor": degrade.NIVEIS[tdeg]["valores"][0], "tempo_ocr_s": dt, **base})
            for tdeg in tipos_deg:
                for nivel in range(1, 5):
                    img_d, valor = degrade.aplicar(img, tdeg, nivel)
                    texto, dt = _rodar(m, img_d)
                    k += 1
                    linhas.append({"id": d["id"], "motor": m.nome, "degradacao": tdeg, "nivel": nivel,
                                   "valor": valor, "tempo_ocr_s": dt, **metrics.avaliar(d["gabarito"], texto)})
                    if k % 20 == 0 or k == total:
                        el = time.perf_counter() - t_ini
                        _log(f"[exp2] {k}/{total}  ~{el / k * (total - k) / 60:.1f} min restantes")
    return pd.DataFrame(linhas)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-por-tipo", type=int, default=8)
    ap.add_argument("--docs-robustez", type=int, default=4)
    ap.add_argument("--motores", nargs="+", default=None, help="padrão: todos os instalados")
    ap.add_argument("--sem-preproc", action="store_true", help="não roda a variante com pré-processamento")
    ap.add_argument("--sem-robustez", action="store_true")
    ap.add_argument("--rapido", action="store_true")
    ap.add_argument("--so-relatorio", action="store_true")
    ap.add_argument("--so-reais", action="store_true",
                    help="roda só os documentos de data/reais (padrão de saída: resultados/reais)")
    ap.add_argument("--com-reais", action="store_true",
                    help="inclui os documentos de data/reais junto com os sintéticos")
    ap.add_argument("--semente", type=int, default=42)
    ap.add_argument("--saida", default=None, help="padrão: resultados (ou resultados/reais com --so-reais)")
    a = ap.parse_args()
    if a.rapido:
        a.n_por_tipo, a.docs_robustez = 2, 2
    if a.saida is None:
        a.saida = str(RAIZ / "resultados" / "reais") if a.so_reais else str(RAIZ / "resultados")

    saida = Path(a.saida)
    saida.mkdir(parents=True, exist_ok=True)
    if a.so_relatorio:
        report.gerar(saida)
        return

    nomes = a.motores or engines.disponiveis()
    _log(f"Motores: {nomes}")
    docs = []
    if not a.so_reais:
        _log(f"Gerando dataset sintético ({a.n_por_tipo} por tipo)...")
        docs = generator.gerar_dataset(RAIZ / "data" / "sinteticos", a.n_por_tipo, a.semente)
    reais = generator.carregar_reais(RAIZ / "data" / "reais") if (a.so_reais or a.com_reais) else []
    if reais:
        _log(f"+ {len(reais)} documentos reais em data/reais")
    elif a.so_reais:
        sys.exit("Nenhum documento real em data/reais. Rode antes: python scripts/baixar_reais.py")
    docs += reais
    if a.so_reais:
        a.sem_robustez = True  # robustez usa os impressos sintéticos (degradação controlada)

    motores = []
    for n in nomes:
        m = engines.criar(n)
        m.carregar()
        m.reconhecer(np.full((64, 256, 3), 255, np.uint8))  # aquecimento (warm-up), fora da medição
        _log(f"{n}: modelo carregado em {m.tempo_carga:.2f}s")
        motores.append(m)

    info = {"data": time.strftime("%Y-%m-%d %H:%M"), "python": sys.version.split()[0],
            "plataforma": platform.platform(), "cpu": platform.processor(),
            "motores": {m.nome: {"tempo_carga_s": round(m.tempo_carga, 3)} for m in motores},
            "n_por_tipo": a.n_por_tipo, "docs_robustez": a.docs_robustez, "semente": a.semente,
            "origem": "reais" if a.so_reais else ("sinteticos+reais" if reais else "sinteticos")}

    df1 = experimento_tipos(docs, motores, not a.sem_preproc, saida / "saidas_ocr")
    df1.to_csv(saida / "exp1_tipos.csv", index=False, encoding="utf-8")
    _log(f"Experimento 1 salvo: {len(df1)} execuções")

    if not a.sem_robustez:
        _log(f"Gerando {a.docs_robustez} formulários limpos para a robustez...")
        limpos = generator.gerar_base_robustez(RAIZ / "data" / "robustez", a.docs_robustez, a.semente)
        df2 = experimento_robustez(limpos, motores)
        df2.to_csv(saida / "exp2_robustez.csv", index=False, encoding="utf-8")
        _log(f"Experimento 2 salvo: {len(df2)} linhas")

    (saida / "ambiente.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    report.gerar(saida)


if __name__ == "__main__":
    main()
