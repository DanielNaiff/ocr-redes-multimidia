"""Gera tabelas, graficos PNG e um relatorio HTML a partir dos CSVs."""

import base64
import html
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import degrade

CORES = {
    "Tesseract": "#257de0",
    "RapidOCR": "#f47230",
    "EasyOCR": "#00b894",
    "TrOCR": "#f2a600",
}
EXTRA = ["#ee7fac", "#008a17", "#6a4ce2"]
TXT, TXT2, GRADE, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

NOMES_TIPO = {
    "formulario": "Formulário escaneado",
    "cupom_foto": "Foto de cupom",
    "manuscrito": "Manuscrito",
    "real_formulario": "Formulário escaneado (FUNSD)",
    "real_cupom_foto": "Foto de cupom (CORD)",
    "real_manuscrito": "Manuscrito real (IAM)",
    "real_formulario_pt": "Formulário em português (XFUND-pt)",
    "real_cupom_scan": "Cupom escaneado (SROIE)",
}

ROTULOS_EIXO = {
    "formulario": "Formulário\nescaneado",
    "cupom_foto": "Foto de\ncupom",
    "manuscrito": "Manuscrito",
    "real_formulario": "Formulário\n(FUNSD)",
    "real_cupom_foto": "Cupom foto\n(CORD)",
    "real_manuscrito": "Manuscrito\n(IAM)",
    "real_formulario_pt": "Formulário PT\n(XFUND)",
    "real_cupom_scan": "Cupom scan\n(SROIE)",
}

DESCRICOES_REAIS = {
    "real_formulario": "FUNSD (formulários escaneados em inglês)",
    "real_formulario_pt": "XFUND-pt (formulários escaneados em português)",
    "real_cupom_foto": "CORD v2 (fotos de celular de cupons)",
    "real_cupom_scan": "SROIE (cupons escaneados)",
    "real_manuscrito": "IAM (linhas manuscritas em inglês)",
}

METRICAS = {
    "acuracia_char": "Acurácia (caractere)",
    "precisao_char": "Precisão (caractere)",
    "recall_char": "Recall (caractere)",
    "precisao_palavra": "Precisão (palavra)",
    "recall_palavra": "Recall (palavra)",
    "f1_palavra": "F1 (palavra)",
}

METRICAS_EIXO = {
    "acuracia_char": "Acurácia\n(caractere)",
    "precisao_char": "Precisão\n(caractere)",
    "recall_char": "Recall\n(caractere)",
    "precisao_palavra": "Precisão\n(palavra)",
    "recall_palavra": "Recall\n(palavra)",
    "f1_palavra": "F1\n(palavra)",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.edgecolor": BASE,
    "axes.labelcolor": TXT2,
    "xtick.color": TXT2,
    "ytick.color": TXT2,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": GRADE,
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "axes.titlecolor": TXT,
    "axes.titlesize": 12,
    "axes.titleweight": "bold",
    "axes.titlelocation": "left",
    "legend.frameon": False,
    "figure.facecolor": "white",
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
})


def _cor(motor, motores):
    return CORES.get(motor, EXTRA[list(motores).index(motor) % len(EXTRA)])


def _nome_tipo(tipo):
    return NOMES_TIPO.get(tipo, tipo.replace("_", " ").capitalize())


def _rotulo_eixo(tipo):
    return ROTULOS_EIXO.get(tipo, _nome_tipo(tipo))


def _barras_agrupadas(ax, tabela: pd.DataFrame, motores, pct=True):
    n = len(motores)
    x = np.arange(len(tabela.index))
    larg = 0.8 / max(n, 1)
    for i, m in enumerate(motores):
        if m not in tabela:
            continue
        valores = tabela[m].values * (100 if pct else 1)
        pos = x + (i - (n - 1) / 2) * larg
        ax.bar(pos, valores, larg * 0.9, color=_cor(m, motores), label=m, linewidth=0)
    ax.set_xticks(x, tabela.index)
    ax.axhline(0, color=BASE, linewidth=1)


def _salvar(fig, pasta: Path, nome: str) -> Path:
    caminho = pasta / nome
    fig.savefig(caminho)
    plt.close(fig)
    return caminho


def tabelas_exp1(df: pd.DataFrame) -> dict:
    sem = df[~df.preproc]
    cols = list(METRICAS) + ["wer", "cer", "cer_sem_acento", "tempo_ocr_s"]

    # Macro-media por tipo para evitar que conjuntos com mais arquivos pesem mais na media
    por_tipo = sem.groupby(["motor", "tipo"])[cols].mean()
    resumo = por_tipo.groupby("motor")[cols].mean()
    resumo["tempo_mediano_s"] = sem.groupby("motor")["tempo_ocr_s"].median()
    somas = sem.groupby("motor")[["n_chars_gabarito", "tempo_ocr_s"]].sum()
    resumo["chars_por_s"] = somas["n_chars_gabarito"] / somas["tempo_ocr_s"]

    out = {"resumo": resumo}
    for met in ("acuracia_char", "f1_palavra", "precisao_palavra", "recall_palavra", "cer_sem_acento", "tempo_ocr_s"):
        out[f"tipo_{met}"] = sem.pivot_table(index="tipo", columns="motor", values=met, aggfunc="mean")

    if df.preproc.any():
        com = df[df.preproc].pivot_table(index="tipo", columns="motor", values="acuracia_char", aggfunc="mean")
        out["delta_preproc"] = com - out["tipo_acuracia_char"]
        out["tempo_preproc"] = df[df.preproc].groupby("tipo")["tempo_preproc_s"].mean()

    ordem = [t for t in NOMES_TIPO if t in out["tipo_acuracia_char"].index]
    for t in out["tipo_acuracia_char"].index:
        if t not in ordem:
            ordem.append(t)

    for k in list(out):
        if k.startswith("tipo_") or k == "delta_preproc":
            out[k] = out[k].reindex(ordem)
    return out


def tabelas_exp2(df: pd.DataFrame) -> dict:
    curva = df.groupby(["degradacao", "motor", "nivel"])["acuracia_char"].mean().reset_index()
    idx = {}
    for (deg, m), g in curva.groupby(["degradacao", "motor"]):
        g = g.sort_values("nivel")
        base = max(g.acuracia_char.iloc[0], 1e-9)
        idx[(deg, m)] = {
            "retencao_nivel_max": g.acuracia_char.iloc[-1] / base,
            "auc_normalizada": g.acuracia_char.mean() / base,
        }
    ind = pd.DataFrame(idx).T
    ind.index.names = ["degradacao", "motor"]
    return {
        "curva": curva,
        "indice": ind,
        "robustez_geral": ind.groupby("motor")["auc_normalizada"].mean().sort_values(ascending=False),
    }


def graficos_exp1(t: dict, pasta: Path, motores) -> dict:
    figs = {}
    r = t["resumo"]
    tb_all = t["tipo_acuracia_char"]
    gerais = [m for m in motores if m in tb_all.columns and tb_all[m].notna().all()] or list(motores)

    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    _barras_agrupadas(ax, r.loc[gerais, list(METRICAS)].T.rename(index=METRICAS_EIXO), gerais)
    ax.set_ylim(0, 105)
    ax.set_ylabel("%")
    ax.set_title("Desempenho médio por motor (média por tipo, sem pré-processamento)")
    ax.legend(ncol=len(gerais), loc="upper left", bbox_to_anchor=(0, -0.16))
    figs["resumo"] = _salvar(fig, pasta, "fig1_resumo_motores.png")

    pares = (
        ("acuracia_char", "fig2_acuracia_por_tipo.png", "Acurácia de caracteres por tipo de documento"),
        ("f1_palavra", "fig3_f1_por_tipo.png", "F1 de palavras por tipo de documento"),
    )
    for met, nome, tit in pares:
        tb = t[f"tipo_{met}"].rename(index=_rotulo_eixo)
        fig, ax = plt.subplots(figsize=(10.5, 4.4))
        _barras_agrupadas(ax, tb, motores)
        ax.set_ylim(0, 105)
        ax.set_ylabel("%")
        ax.set_title(tit)
        ax.legend(ncol=len(motores), loc="upper left", bbox_to_anchor=(0, -0.16))
        figs[met] = _salvar(fig, pasta, nome)

    tb = t["tipo_tempo_ocr_s"].rename(index=_rotulo_eixo)
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    _barras_agrupadas(ax, tb, motores, pct=False)
    ax.set_ylabel("segundos por documento (CPU)")
    ax.set_title("Tempo médio de reconhecimento por tipo de documento")
    ax.legend(ncol=len(motores), loc="upper left", bbox_to_anchor=(0, -0.16))
    figs["tempo"] = _salvar(fig, pasta, "fig4_tempo_por_tipo.png")

    if "delta_preproc" in t:
        tb = t["delta_preproc"].rename(index=_rotulo_eixo)
        fig, ax = plt.subplots(figsize=(10.5, 4.4))
        _barras_agrupadas(ax, tb, motores)
        ax.axhline(0, color=TXT2, linewidth=1)
        ax.set_ylabel("Diferença de acurácia (p.p.)")
        ax.set_title("Efeito do pré-processamento (com - sem) na acurácia de caracteres")
        ax.legend(ncol=len(motores), loc="upper left", bbox_to_anchor=(0, -0.16))
        figs["preproc"] = _salvar(fig, pasta, "fig5_efeito_preproc.png")

    return figs


def graficos_exp2(t: dict, pasta: Path, motores) -> dict:
    curva = t["curva"]
    degs = list(degrade.NIVEIS)
    fig, axs = plt.subplots(2, 3, figsize=(12, 6.5), sharey=True)
    for ax, deg in zip(axs.flat, degs):
        vals = degrade.NIVEIS[deg]["valores"]
        for m in motores:
            g = curva[(curva.degradacao == deg) & (curva.motor == m)].sort_values("nivel")
            if g.empty:
                continue
            ax.plot(
                g.nivel,
                g.acuracia_char * 100,
                color=_cor(m, motores),
                linewidth=2,
                marker="o",
                markersize=6,
                markeredgecolor="white",
                markeredgewidth=1.5,
                label=m,
            )
        ax.set_xticks(range(5), [str(v) for v in vals])
        ax.set_xlabel(degrade.NIVEIS[deg]["rotulo"])
        ax.set_ylim(0, 105)
        ax.grid(axis="x", visible=False)
    for ax in axs[:, 0]:
        ax.set_ylabel("Acurácia de caracteres (%)")
    axs[0, 0].legend(loc="lower left")
    fig.suptitle(
        "Robustez: acurácia sob degradação crescente (formulários sintéticos limpos)",
        x=0.01,
        ha="left",
        fontweight="bold",
        color=TXT,
    )
    fig.tight_layout()
    return {"robustez": _salvar(fig, pasta, "fig6_robustez.png")}


def _img64(p: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode()


def _tabela_html(
    df: pd.DataFrame,
    pct_cols=(),
    seg_cols=(),
    pct_rows=(),
    seg_rows=(),
    destacar_max=False,
    destacar_min=False,
    idx_nome=None,
):
    df = df.copy()
    cab = html.escape(idx_nome or (df.index.name or ""))
    ths = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    linhas = [f"<table><thead><tr><th>{cab}</th>{ths}</tr></thead><tbody>"]

    for i, row in df.iterrows():
        best = None
        num = pd.to_numeric(row, errors="coerce")
        if destacar_max and num.notna().any():
            best = num.idxmax()
        if destacar_min and num.notna().any():
            best = num.idxmin()

        cel = []
        for c, v in row.items():
            if isinstance(v, (float, np.floating)) and np.isnan(v):
                txt = "-"
            elif isinstance(v, (float, np.floating)):
                eh_pct = c in pct_cols or "*" in pct_cols or i in pct_rows
                eh_seg = c in seg_cols or "*" in seg_cols or i in seg_rows
                if eh_pct:
                    txt = f"{v * 100:.1f}%"
                elif eh_seg:
                    txt = f"{v:.2f} s"
                else:
                    txt = f"{v:.3f}"
            else:
                txt = html.escape(str(v))
            classe = "best" if c == best else ""
            cel.append(f"<td class='{classe}'>{txt}</td>")
        linhas.append(f"<tr><th>{html.escape(str(i))}</th>{''.join(cel)}</tr>")

    return "\n".join(linhas) + "</tbody></table>"


CSS = """
body {
  margin: 0;
  background: #f9f9f9;
  color: #191919;
  font: 15px/1.55 Arial, sans-serif;
}
main { max-width: 1040px; margin: 0 auto; padding: 28px 20px 56px; }
h1 { font-size: 26px; margin: 0 0 6px; }
h2 { font-size: 20px; margin: 36px 0 8px; padding-top: 8px; border-top: 1px solid #e7e7e7; }
h3 { font-size: 16px; margin: 22px 0 6px; }
.sub { color: #666666; margin: 0 0 18px; }
.card {
  background: #ffffff;
  border: 1px solid #e7e7e7;
  border-radius: 6px;
  padding: 14px 16px;
  margin: 12px 0;
}
img { max-width: 100%; display: block; }
table { border-collapse: collapse; width: 100%; font-size: 14px; margin: 8px 0; background: #ffffff; }
th, td { padding: 6px 10px; border-bottom: 1px solid #e7e7e7; text-align: right; }
th:first-child { text-align: left; }
thead th { color: #555555; font-weight: 600; }
td.best { font-weight: 700; background: #eaf3fd; }
ul { padding-left: 20px; }
code { background: #eeeeee; padding: 1px 5px; border-radius: 3px; }
pre { white-space: pre-wrap; background: #f4f4f4; border-radius: 4px; padding: 8px; font-size: 12.5px; }
.ex { display: flex; flex-wrap: wrap; gap: 10px; }
.ex > div { flex: 1 1 220px; }
details { margin: 8px 0; }
summary { cursor: pointer; font-weight: 600; }
"""


def gerar(pasta: Path):
    pasta = Path(pasta)
    graf = pasta / "graficos"
    graf.mkdir(exist_ok=True)
    df1 = pd.read_csv(pasta / "exp1_tipos.csv")
    p2 = pasta / "exp2_robustez.csv"
    df2 = pd.read_csv(p2) if p2.exists() else None
    amb = json.loads((pasta / "ambiente.json").read_text(encoding="utf-8")) if (pasta / "ambiente.json").exists() else {}
    motores = [m for m in CORES if m in set(df1.motor)] + sorted(set(df1.motor) - set(CORES))

    t1 = tabelas_exp1(df1)
    f1 = graficos_exp1(t1, graf, motores)
    t2 = tabelas_exp2(df2) if df2 is not None else None
    f2 = graficos_exp2(t2, graf, motores) if t2 else {}

    tab = pasta / "tabelas"
    tab.mkdir(exist_ok=True)
    md = ["# Resumo dos resultados\n"]
    todos = dict(t1)
    if t2:
        todos["robustez_indice"] = t2["indice"]
        todos["robustez_geral"] = t2["robustez_geral"]
    for k, v in todos.items():
        v.to_csv(tab / f"{k}.csv", encoding="utf-8")
        md += [f"\n## {k}\n", v.round(4).to_markdown() if hasattr(v, "to_markdown") else str(v)]
    try:
        (pasta / "RESUMO.md").write_text("\n".join(md), encoding="utf-8")
    except ImportError:
        pass

    r = t1["resumo"]
    tb_all = t1["tipo_acuracia_char"]
    tiposn = df1.tipo.nunique()
    ndocs = df1.id.nunique()

    resumo_tab = r[list(METRICAS) + ["wer", "cer_sem_acento", "tempo_ocr_s", "tempo_mediano_s"]].rename(
        columns={
            **METRICAS,
            "wer": "WER",
            "cer_sem_acento": "CER sem acento",
            "tempo_ocr_s": "Tempo médio",
            "tempo_mediano_s": "Tempo mediano",
        }
    )

    so_reais = amb.get("origem") == "reais"
    tipos_presentes = list(tb_all.index)
    if so_reais:
        fontes = [DESCRICOES_REAIS.get(t, _nome_tipo(t)) for t in tipos_presentes]
        origem_txt = "Documentos reais de conjuntos públicos: " + "; ".join(fontes) + "."
    else:
        origem_txt = f"Documentos sintéticos em português ({amb.get('n_por_tipo', '?')} por tipo)."

    def ptab(k, **kw):
        return _tabela_html(t1[k].rename(index=_nome_tipo), idx_nome="Tipo", **kw)

    titulo_pag = "OCR e IA no processamento de documentos multimídia" + (" - documentos reais" if so_reais else "")
    motores_str = ", ".join(
        f"{m} (carga {amb.get('motores', {}).get(m, {}).get('tempo_carga_s', '?')} s)" for m in motores
    )

    secoes = [
        f"""
<h1>{titulo_pag}</h1>
<p class='sub'>Redes Multimídia (EN05228) - UFPA - Tema 14 ({amb.get('data', '')})</p>
<div class='card'><b>Pergunta de investigação:</b> como o tipo de documento (formulário escaneado, cupom fiscal e
manuscrito) e as degradações típicas de captura afetam a acurácia, precisão, recall, tempo e robustez de um OCR clássico
(Tesseract) e de OCRs com aprendizado profundo (RapidOCR, EasyOCR e TrOCR)? O pré-processamento adaptativo melhora os resultados?</div>

<h2>1. Configuração experimental</h2>
<ul>
<li>{ndocs} documentos de {tiposn} tipos, com gabarito conhecido. {origem_txt}</li>
<li>O TrOCR é especializado em escrita à mão e foi executado apenas nos documentos manuscritos.</li>
<li>Motores avaliados: {motores_str}.</li>
<li>Execução em CPU: {html.escape(amb.get('cpu', ''))} | {html.escape(amb.get('plataforma', ''))} | Python {amb.get('python', '')}.</li>
<li>Tempo medido apenas na inferência (após aquecimento do modelo).</li>
</ul>

<h2>2. Resultado geral</h2>
<p>Os valores representam a macro-média entre os tipos avaliados (mesmo peso por tipo). O TrOCR foi avaliado apenas em manuscritos e, por isso, fica fora do gráfico agregado de motores gerais.</p>
<div class='card'><img src='{_img64(f1['resumo'])}' alt='Métricas médias por motor'></div>
{_tabela_html(resumo_tab.T, pct_rows=tuple(METRICAS.values()) + ('WER', 'CER sem acento'), seg_rows=('Tempo médio', 'Tempo mediano'), idx_nome='Métrica')}

<h2>3. Comparação por tipo de documento</h2>
<div class='card'><img src='{_img64(f1['acuracia_char'])}' alt='Acurácia por tipo'></div>
<h3>Acurácia de caracteres</h3>{ptab('tipo_acuracia_char', pct_cols=('*',), destacar_max=True)}
<div class='card'><img src='{_img64(f1['f1_palavra'])}' alt='F1 por tipo'></div>
<h3>Precisão de palavras</h3>{ptab('tipo_precisao_palavra', pct_cols=('*',), destacar_max=True)}
<h3>Recall de palavras</h3>{ptab('tipo_recall_palavra', pct_cols=('*',), destacar_max=True)}
<h3>F1 de palavras</h3>{ptab('tipo_f1_palavra', pct_cols=('*',), destacar_max=True)}
<h3>CER ignorando acentos e caixa (menor é melhor)</h3>{ptab('tipo_cer_sem_acento', pct_cols=('*',), destacar_min=True)}

<h2>4. Tempo de processamento</h2>
<div class='card'><img src='{_img64(f1['tempo'])}' alt='Tempo por tipo'></div>
{ptab('tipo_tempo_ocr_s', seg_cols=('*',), destacar_min=True)}
"""
    ]

    if "preproc" in f1:
        secoes.append(
            f"""<h2>5. Efeito do pré-processamento</h2>
<p>Pipeline seletivo: imagens com menos de 60% de fundo claro são tratadas como foto e seguem sem alteração;
em scans, o algoritmo amplia texto pequeno até ~30 px, corrige iluminação e corrige inclinação (deskew), sem binarizar.
Custo médio do pré-processamento: {t1['tempo_preproc'].mean():.3f} s/doc.</p>
<div class='card'><img src='{_img64(f1['preproc'])}' alt='Efeito do pré-processamento'></div>
{_tabela_html((t1['delta_preproc'] * 100).rename(index=_nome_tipo), idx_nome='Diferença em p.p. (com - sem)', destacar_max=True)}"""
        )

    if t2:
        ind = t2["indice"].reset_index()
        ind["degradacao"] = ind["degradacao"].map(lambda d: degrade.NIVEIS[d]["rotulo"])
        mr = [m for m in motores if m in set(ind.motor)]
        piv = ind.pivot_table(index="degradacao", columns="motor", values="auc_normalizada")[mr]
        ret = ind.pivot_table(index="degradacao", columns="motor", values="retencao_nivel_max")[mr]
        secoes.append(
            f"""<h2>6. Robustez</h2>
<p>Formulários sintéticos limpos submetidos a 6 degradações em 5 níveis. A <b>AUC normalizada</b> mede a média da
curva em relação ao documento sem degradação (1,00 = sem perda). A <b>retenção</b> mostra quanto da acurácia original
permanece no nível mais severo.</p>
<div class='card'><img src='{_img64(f2['robustez'])}' alt='Curvas de robustez'></div>
<h3>AUC normalizada</h3>{_tabela_html(piv, idx_nome='Degradação', destacar_max=True)}
<h3>Retenção no nível mais severo</h3>{_tabela_html(ret, pct_cols=('*',), idx_nome='Degradação', destacar_max=True)}"""
        )

    ex = []
    pasta_saidas = pasta / "saidas_ocr"
    for tipo in tb_all.index:
        did = df1[df1.tipo == tipo].id.iloc[0]
        gt_p = pasta_saidas / "_gabarito" / f"{did}.txt"
        if not gt_p.exists():
            gt_p = next((pasta.parent / "data").rglob(f"{did}.txt"), None)
        gt = gt_p.read_text(encoding="utf-8") if gt_p else ""
        cols = [f"<div><b>Gabarito</b><pre>{html.escape(gt[:500])}</pre></div>"]
        for m in motores:
            p = pasta_saidas / m / "sem_preproc" / f"{did}.txt"
            if p.exists():
                acc = df1[(df1.id == did) & (df1.motor == m) & (~df1.preproc)].acuracia_char.iloc[0]
                cols.append(
                    f"<div><b>{m}</b> ({acc * 100:.1f}%)<pre>{html.escape(p.read_text(encoding='utf-8')[:500])}</pre></div>"
                )
        ex.append(f"<details><summary>{_nome_tipo(tipo)} - {did}</summary><div class='ex'>{''.join(cols)}</div></details>")
    secoes.append("<h2>7. Exemplos de saída</h2>" + "".join(ex))

    if so_reais:
        lim = """<h2>8. Limitações</h2><ul>
<li>O gabarito de alguns conjuntos reais não anota todo o texto da imagem (por exemplo, marcas d'água no CORD e alguns campos no FUNSD), o que reduz artificialmente a precisão.</li>
<li>Apenas o XFUND-pt contém documentos reais em português; os demais estão em inglês ou trazem termos locais (CORD e SROIE).</li>
<li>O gabarito oficial do SROIE é todo em maiúsculas, exigindo comparação sem diferenciar caixa.</li>
<li>O TrOCR foi testado em manuscritos em inglês do conjunto IAM; manuscritos reais em português não foram avaliados.</li>"""
    else:
        lim = """<h2>8. Limitações</h2><ul>
<li>Os documentos sintéticos permitem controlar o gabarito e as degradações, mas não reproduzem toda a variabilidade de documentos reais.</li>
<li>Os manuscritos sintéticos usam fontes cursivas digitais, mais regulares que a escrita à mão real.</li>"""

    secoes.append(
        lim
        + """
<li>Todos os testes rodaram em CPU; com GPU, EasyOCR e TrOCR seriam mais rápidos.</li>
<li>O tempo do Tesseract inclui o custo de abrir o processo do executável a cada imagem.</li>
</ul>"""
    )

    doc = (
        "<!doctype html><html lang='pt-BR'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        f"<title>Relatório OCR - Redes Multimídia</title><style>{CSS}</style></head>"
        f"<body><main>{''.join(secoes)}</main></body></html>"
    )
    (pasta / "relatorio.html").write_text(doc, encoding="utf-8")
    print(f"Relatório: {pasta / 'relatorio.html'}")
