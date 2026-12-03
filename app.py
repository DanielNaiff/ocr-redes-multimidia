"""Demonstração interativa para a apresentação.

    streamlit run app.py
"""

import json
import time
from pathlib import Path

import cv2
import numpy as np
import streamlit as st

from ocr_bench import RAIZ, degrade, engines, generator, metrics, preprocess

st.set_page_config(page_title="OCR - Redes Multimídia", layout="wide")
st.title("OCR e IA no processamento de documentos multimídia")
st.caption("Redes Multimídia (EN05228) | UFPA | Tema 14 - Tesseract, RapidOCR, EasyOCR e TrOCR")


@st.cache_resource(show_spinner="Carregando modelos de OCR...")
def carregar_motor(nome):
    motor = engines.criar(nome)
    motor.carregar()
    # Aquece o modelo para que a primeira inferência não distorça o tempo medido
    motor.reconhecer(np.full((64, 256, 3), 255, np.uint8))
    return motor


def _carregar_docs():
    docs = []
    indice = RAIZ / "data" / "sinteticos" / "indice.json"
    if indice.exists():
        for d in json.loads(indice.read_text(encoding="utf-8")):
            p = Path(d["imagem"])
            if not p.is_absolute():
                p = RAIZ / p
            docs.append({**d, "imagem": str(p)})
    docs.extend(generator.carregar_reais(RAIZ / "data" / "reais"))
    return docs


docs = _carregar_docs()

with st.sidebar:
    st.header("Entrada")
    fonte = st.radio("Documento", ["Do dataset", "Enviar imagem"], horizontal=True)
    gabarito = ""
    img = None
    tipo_selecionado = ""

    if fonte == "Do dataset" and docs:
        tipos = sorted({d["tipo"] for d in docs})
        tipo_selecionado = st.selectbox("Tipo", tipos)
        docs_tipo = [d for d in docs if d["tipo"] == tipo_selecionado]
        doc = st.selectbox("Arquivo", docs_tipo, format_func=lambda d: d["id"])
        img = cv2.imread(doc["imagem"])
        gabarito = doc["gabarito"]
    elif fonte == "Do dataset":
        st.warning("Rode `python run_benchmark.py --rapido` para gerar o dataset sintético.")
    else:
        up = st.file_uploader("Imagem", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"])
        if up:
            img = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR)
        gabarito = st.text_area("Gabarito (opcional, para calcular métricas)")

    st.header("Condições")
    opcoes_deg = ["nenhuma"] + list(degrade.NIVEIS)
    deg = st.selectbox(
        "Degradação",
        opcoes_deg,
        format_func=lambda d: "Nenhuma" if d == "nenhuma" else degrade.NIVEIS[d]["rotulo"],
    )
    nivel = st.slider("Nível", 0, 4, 2) if deg != "nenhuma" else 0
    usar_pp = st.checkbox("Aplicar pré-processamento adaptativo (escala, iluminação e deskew)")

    disp = engines.disponiveis()
    padrao = [m for m in disp if m != "TrOCR"] or disp
    motores_sel = st.multiselect("Motores", disp, default=padrao)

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
c1.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Original", use_container_width=True)
legenda_entrada = "Entrada do OCR" + (f" (pré-proc. {t_pp * 1000:.0f} ms)" if usar_pp else "")
c2.image(cv2.cvtColor(entrada, cv2.COLOR_BGR2RGB), caption=legenda_entrada, use_container_width=True)

if "TrOCR" in motores_sel and tipo_selecionado and "manuscrito" not in tipo_selecionado:
    st.info("Nota: o TrOCR é especializado em escrita à mão; em documentos impressos o resultado tende a cair.")

if st.button("Executar OCR", type="primary"):
    if not motores_sel:
        st.warning("Selecione pelo menos um motor.")
        st.stop()

    cols = st.columns(len(motores_sel))
    for col, nome in zip(cols, motores_sel):
        motor = carregar_motor(nome)
        t0 = time.perf_counter()
        texto = motor.reconhecer(entrada)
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
                st.caption(
                    f"F1 palavra {r['f1_palavra'] * 100:.1f}% | "
                    f"CER {r['cer'] * 100:.1f}% | WER {r['wer'] * 100:.1f}%"
                )
            st.text_area("Texto reconhecido", texto, height=300, key=f"t_{nome}")

    if gabarito.strip():
        with st.expander("Gabarito"):
            st.text(gabarito)
