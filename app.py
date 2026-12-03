"""Demonstração interativa para a apresentação.

    streamlit run app.py

Permite enviar uma imagem (ou escolher um documento do dataset), aplicar uma
degradação e/ou o pré-processamento e comparar os motores lado a lado com tempo
e métricas (quando há gabarito).
"""
from __future__ import annotations

import json
import time

import cv2
import numpy as np
import streamlit as st

from ocr_bench import RAIZ, degrade, engines, metrics, preprocess

st.set_page_config(page_title="OCR — Redes Multimídia", layout="wide")
st.title("OCR e IA no processamento de documentos multimídia")
st.caption("Redes Multimídia (EN05228) · UFPA · Tema 14 — comparação Tesseract × RapidOCR × EasyOCR")


@st.cache_resource(show_spinner="Carregando modelos de OCR...")
def carregar_motor(nome):
    m = engines.criar(nome)
    m.carregar()
    m.reconhecer(np.full((64, 256, 3), 255, np.uint8))
    return m


indice = RAIZ / "data" / "sinteticos" / "indice.json"
docs = json.loads(indice.read_text(encoding="utf-8")) if indice.exists() else []

with st.sidebar:
    st.header("Entrada")
    fonte = st.radio("Documento", ["Do dataset", "Enviar imagem"], horizontal=True)
    gabarito = ""
    img = None
    if fonte == "Do dataset" and docs:
        tipos = sorted({d["tipo"] for d in docs})
        tipo = st.selectbox("Tipo", tipos)
        doc = st.selectbox("Arquivo", [d for d in docs if d["tipo"] == tipo], format_func=lambda d: d["id"])
        img = cv2.imread(str(RAIZ / doc["imagem"]))
        gabarito = doc["gabarito"]
    elif fonte == "Do dataset":
        st.warning("Rode `python run_benchmark.py --rapido` para gerar o dataset.")
    else:
        up = st.file_uploader("Imagem", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"])
        if up:
            img = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR)
        gabarito = st.text_area("Gabarito (opcional, para calcular métricas)")

    st.header("Condições")
    deg = st.selectbox("Degradação", ["nenhuma"] + list(degrade.NIVEIS),
                       format_func=lambda d: "Nenhuma" if d == "nenhuma" else degrade.NIVEIS[d]["rotulo"])
    nivel = st.slider("Nível", 0, 4, 2) if deg != "nenhuma" else 0
    usar_pp = st.checkbox("Aplicar pré-processamento (Otsu + deskew + iluminação)")
    motores_sel = st.multiselect("Motores", engines.disponiveis(), default=engines.disponiveis())

if img is None:
    st.info("Escolha ou envie um documento na barra lateral.")
    st.stop()

entrada = img
if deg != "nenhuma":
    entrada, valor = degrade.aplicar(entrada, deg, nivel)
    st.sidebar.caption(f"{degrade.NIVEIS[deg]['rotulo']} = {valor}")
t_pp = 0.0
if usar_pp:
    t0 = time.perf_counter()
    entrada = preprocess.preprocessar(entrada)
    t_pp = time.perf_counter() - t0

c1, c2 = st.columns(2)
c1.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Original", width="stretch")
c2.image(cv2.cvtColor(entrada, cv2.COLOR_BGR2RGB),
         caption=f"Entrada do OCR{f' (pré-proc. {t_pp * 1000:.0f} ms)' if usar_pp else ''}", width="stretch")

if st.button("Executar OCR", type="primary"):
    cols = st.columns(max(1, len(motores_sel)))
    for col, nome in zip(cols, motores_sel):
        m = carregar_motor(nome)
        t0 = time.perf_counter()
        texto = m.reconhecer(entrada)
        dt = time.perf_counter() - t0
        with col:
            st.subheader(nome)
            st.metric("Tempo", f"{dt:.2f} s")
            if gabarito.strip():
                r = metrics.avaliar(gabarito, texto)
                a, b, c = st.columns(3)
                a.metric("Acurácia", f"{r['acuracia_char'] * 100:.1f}%")
                b.metric("Precisão", f"{r['precisao_palavra'] * 100:.1f}%")
                c.metric("Recall", f"{r['recall_palavra'] * 100:.1f}%")
                st.caption(f"F1 palavra {r['f1_palavra'] * 100:.1f}% · CER {r['cer'] * 100:.1f}% · WER {r['wer'] * 100:.1f}%")
            st.text_area("Texto reconhecido", texto, height=300, key=f"t_{nome}")
    if gabarito.strip():
        with st.expander("Gabarito"):
            st.text(gabarito)
