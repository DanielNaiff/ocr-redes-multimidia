"""Gera tabelas, gráficos (PNG para o artigo) e um relatório HTML autocontido."""
from __future__ import annotations

import base64
import html
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from . import RAIZ, degrade  # noqa: E402

# paleta categórica validada (ordem fixa por motor; a cor segue o motor em todos os gráficos)
CORES = {"Tesseract": "#257de0", "RapidOCR": "#f47230", "EasyOCR": "#00b894", "TrOCR": "#f2a600"}
EXTRA = ["#ee7fac", "#008a17", "#6a4ce2"]
TXT, TXT2, GRADE, BASE = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

NOMES_TIPO = {
    "formulario": "Formulário escaneado", "cupom_foto": "Foto de cupom", "manuscrito": "Manuscrito",
    "real_formulario": "Formulário escaneado (FUNSD)", "real_cupom_foto": "Foto de cupom (CORD)",
    "real_manuscrito": "Manuscrito real (IAM)",
    "real_formulario_pt": "Formulário em português (XFUND)", "real_cupom_scan": "Cupom escaneado (SROIE)",
    "real_manuscrito_frances": "Manuscrito em francês (RIMES)",
}
METRICAS = {
    "acuracia_char": "Acurácia (caractere)", "precisao_char": "Precisão (caractere)", "recall_char": "Recall (caractere)",
    "precisao_palavra": "Precisão (palavra)", "recall_palavra": "Recall (palavra)", "f1_palavra": "F1 (palavra)",
}

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": BASE, "axes.labelcolor": TXT2,
    "xtick.color": TXT2, "ytick.color": TXT2, "axes.spines.top": False, "axes.spines.right": False,
    "axes.spines.left": False, "axes.grid": True, "axes.grid.axis": "y", "grid.color": GRADE,
    "grid.linewidth": 0.8, "axes.axisbelow": True, "axes.titlecolor": TXT, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
    "figure.facecolor": "white", "savefig.dpi": 200, "savefig.bbox": "tight",
})


def _cor(m, motores):
    return CORES.get(m, EXTRA[list(motores).index(m) % len(EXTRA)])


def _nome_tipo(t):
    return NOMES_TIPO.get(t, t.replace("_", " ").capitalize())


def _barras_agrupadas(ax, tabela: pd.DataFrame, motores, pct=True):
    """tabela: index = categorias (eixo x), colunas = motores."""
    n = len(motores)
    x = np.arange(len(tabela.index))
    larg = 0.8 / n
    for i, m in enumerate(motores):
        if m not in tabela:
            continue
        v = tabela[m].values * (100 if pct else 1)
        ax.bar(x + (i - (n - 1) / 2) * larg, v, larg * 0.9, color=_cor(m, motores), label=m, linewidth=0)
    ax.set_xticks(x, tabela.index)
    ax.axhline(0, color=BASE, linewidth=1)


def _salvar(fig, pasta: Path, nome: str) -> Path:
    p = pasta / nome
    fig.savefig(p)
    plt.close(fig)
    return p


# ------------------------------------------------------------------ tabelas

def tabelas_exp1(df: pd.DataFrame) -> dict:
    sem = df[~df.preproc]
    cols = list(METRICAS) + ["wer", "cer", "cer_sem_acento", "tempo_ocr_s"]
    resumo = sem.groupby("motor")[cols].mean()
    resumo["tempo_mediano_s"] = sem.groupby("motor")["tempo_ocr_s"].median()
    resumo["chars_por_s"] = sem.groupby("motor").apply(lambda g: g.n_chars_gabarito.sum() / g.tempo_ocr_s.sum())
    out = {"resumo": resumo}
    for met in ("acuracia_char", "f1_palavra", "precisao_palavra", "recall_palavra", "cer_sem_acento", "tempo_ocr_s"):
        out[f"tipo_{met}"] = sem.pivot_table(index="tipo", columns="motor", values=met, aggfunc="mean")
    if df.preproc.any():
        com = df[df.preproc].pivot_table(index="tipo", columns="motor", values="acuracia_char", aggfunc="mean")
        out["delta_preproc"] = com - out["tipo_acuracia_char"]
        out["tempo_preproc"] = df[df.preproc].groupby("tipo")["tempo_preproc_s"].mean()
    ordem = [t for t in NOMES_TIPO if t in out["tipo_acuracia_char"].index] + \
            [t for t in out["tipo_acuracia_char"].index if t not in NOMES_TIPO]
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
        idx[(deg, m)] = {"retencao_nivel_max": g.acuracia_char.iloc[-1] / base,
                         "auc_normalizada": g.acuracia_char.mean() / base}
    ind = pd.DataFrame(idx).T
    ind.index.names = ["degradacao", "motor"]
    return {"curva": curva, "indice": ind,
            "robustez_geral": ind.groupby("motor")["auc_normalizada"].mean().sort_values(ascending=False)}


# ------------------------------------------------------------------ gráficos

def graficos_exp1(t: dict, pasta: Path, motores) -> dict:
    figs = {}
    r = t["resumo"]
    fig, ax = plt.subplots(figsize=(10, 4))
    _barras_agrupadas(ax, r[list(METRICAS)].T.rename(index=METRICAS), motores)
    ax.set_ylim(0, 105)
    ax.set_ylabel("%")
    ax.set_title("Desempenho médio por motor (todos os tipos, sem pré-processamento)")
    ax.legend(ncol=len(motores), loc="upper left", bbox_to_anchor=(0, -0.12))
    figs["resumo"] = _salvar(fig, pasta, "fig1_resumo_motores.png")

    for met, nome, tit in (("acuracia_char", "fig2_acuracia_por_tipo.png", "Acurácia de caracteres por tipo de documento"),
                           ("f1_palavra", "fig3_f1_por_tipo.png", "F1 de palavras por tipo de documento")):
        tb = t[f"tipo_{met}"].rename(index=_nome_tipo)
        fig, ax = plt.subplots(figsize=(10, 4))
        _barras_agrupadas(ax, tb, motores)
        ax.set_ylim(0, 105)
        ax.set_ylabel("%")
        ax.set_title(tit)
        ax.legend(ncol=len(motores), loc="upper left", bbox_to_anchor=(0, -0.08))
        figs[met] = _salvar(fig, pasta, nome)

    tb = t["tipo_tempo_ocr_s"].rename(index=_nome_tipo)
    fig, ax = plt.subplots(figsize=(10, 4))
    _barras_agrupadas(ax, tb, motores, pct=False)
    ax.set_ylabel("segundos por documento (CPU)")
    ax.set_title("Tempo médio de reconhecimento por tipo de documento")
    ax.legend(ncol=len(motores), loc="upper left", bbox_to_anchor=(0, -0.08))
    figs["tempo"] = _salvar(fig, pasta, "fig4_tempo_por_tipo.png")

    if "delta_preproc" in t:
        tb = t["delta_preproc"].rename(index=_nome_tipo)
        fig, ax = plt.subplots(figsize=(10, 4))
        _barras_agrupadas(ax, tb, motores)
        ax.axhline(0, color=TXT2, linewidth=1)
        ax.set_ylabel("Δ acurácia (pontos percentuais)")
        ax.set_title("Efeito do pré-processamento (com − sem) na acurácia de caracteres")
        ax.legend(ncol=len(motores), loc="upper left", bbox_to_anchor=(0, -0.08))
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
            ax.plot(g.nivel, g.acuracia_char * 100, color=_cor(m, motores), linewidth=2, marker="o",
                    markersize=6, markeredgecolor="white", markeredgewidth=1.5, label=m)
        ax.set_xticks(range(5), [str(v) for v in vals])
        ax.set_xlabel(degrade.NIVEIS[deg]["rotulo"])
        ax.set_ylim(0, 105)
        ax.grid(axis="x", visible=False)
    for ax in axs[:, 0]:
        ax.set_ylabel("Acurácia de caracteres (%)")
    axs[0, 0].legend(loc="lower left")
    fig.suptitle("Robustez: acurácia sob degradação crescente (formulários sintéticos limpos)", x=0.01, ha="left",
                 fontweight="bold", color=TXT)
    fig.tight_layout()
    return {"robustez": _salvar(fig, pasta, "fig6_robustez.png")}


# ------------------------------------------------------------------ HTML

def _img64(p: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(p.read_bytes()).decode()


def _tabela_html(df: pd.DataFrame, pct_cols=(), seg_cols=(), destacar_max=False, destacar_min=False, idx_nome=None):
    df = df.copy()
    linhas = ["<table><thead><tr><th>" + html.escape(idx_nome or (df.index.name or "")) + "</th>" +
              "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns) + "</tr></thead><tbody>"]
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
                txt = "—"
            elif isinstance(v, (float, np.floating)):
                txt = f"{v * 100:.1f}%" if c in pct_cols or "*" in pct_cols else (
                    f"{v:.2f} s" if c in seg_cols or "*" in seg_cols else f"{v:.3f}")
            else:
                txt = html.escape(str(v))
            cel.append(f"<td class='{'best' if c == best else ''}'>{txt}</td>")
        linhas.append(f"<tr><th>{html.escape(str(i))}</th>{''.join(cel)}</tr>")
    return "\n".join(linhas) + "</tbody></table>"


CSS = """
:root{--bg:#f9f9f9;--card:#fff;--tx:#191919;--tx2:#666;--ln:#e7e7e7;--acc:#257de0}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--tx);font:15px/1.55 system-ui,Segoe UI,sans-serif}
main{max-width:1080px;margin:0 auto;padding:32px 24px 64px}
h1{font-size:28px;margin:0 0 4px}h2{font-size:20px;margin:40px 0 8px;padding-top:8px;border-top:1px solid var(--ln)}
h3{font-size:16px;margin:24px 0 6px}.sub{color:var(--tx2);margin:0 0 20px}
.card{background:var(--card);border:1px solid var(--ln);border-radius:10px;padding:16px 18px;margin:12px 0}
img{max-width:100%;display:block}table{border-collapse:collapse;width:100%;font-size:14px;margin:8px 0;font-variant-numeric:tabular-nums}
th,td{padding:6px 10px;border-bottom:1px solid var(--ln);text-align:right}th:first-child{text-align:left}
thead th{color:var(--tx2);font-weight:600}td.best{font-weight:700;background:#eaf3fd}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px}
.kpi{background:var(--card);border:1px solid var(--ln);border-radius:10px;padding:14px}.kpi b{display:block;font-size:22px}
.kpi span{color:var(--tx2);font-size:13px}ul{padding-left:20px}code{background:#f0f0f0;padding:1px 5px;border-radius:4px}
pre{white-space:pre-wrap;background:#f6f6f6;border-radius:6px;padding:8px;font-size:12.5px;margin:4px 0}
.ex{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:10px}
details{margin:8px 0}summary{cursor:pointer;font-weight:600}
"""


def _destaques(t1, t2, motores) -> list[str]:
    d = []
    tb_all = t1["tipo_acuracia_char"]
    gerais = [m for m in tb_all.columns if tb_all[m].notna().all()]  # motores aplicados a todos os tipos
    r = t1["resumo"].loc[[m for m in t1["resumo"].index if m in gerais]]
    melhor = r["acuracia_char"].idxmax()
    rapido = r["tempo_ocr_s"].idxmin()
    d.append(f"Maior acurácia média de caracteres: <b>{melhor}</b> ({r.loc[melhor, 'acuracia_char'] * 100:.1f}%).")
    d.append(f"Mais rápido: <b>{rapido}</b> ({r.loc[rapido, 'tempo_ocr_s']:.2f} s/doc em média); "
             + ", ".join(f"{m} {r.loc[m, 'tempo_ocr_s']:.2f} s" for m in r.index if m != rapido) + ".")
    tb = t1["tipo_acuracia_char"]
    for tipo, row in tb.iterrows():
        row = row.dropna()
        d.append(f"{_nome_tipo(tipo)}: melhor motor <b>{row.idxmax()}</b> ({row.max() * 100:.1f}%), "
                 f"pior {row.idxmin()} ({row.min() * 100:.1f}%).")
    if "cer_sem_acento" in r:
        for m in r.index:
            if r.loc[m, "cer"] > 0 and r.loc[m, "cer_sem_acento"] < 0.6 * r.loc[m, "cer"]:
                d.append(f"{m}: {100 * (1 - r.loc[m, 'cer_sem_acento'] / r.loc[m, 'cer']):.0f}% dos erros de caractere "
                         f"são de acentuação/caixa (CER {r.loc[m, 'cer'] * 100:.1f}% → {r.loc[m, 'cer_sem_acento'] * 100:.1f}% ignorando acentos).")
    if "delta_preproc" in t1:
        dp = t1["delta_preproc"]
        for m in dp.columns:
            ganhos = dp[m][dp[m] > 0.01]
            if len(ganhos):
                d.append(f"Pré-processamento ajudou o {m} em: " + ", ".join(
                    f"{_nome_tipo(k)} (+{v * 100:.1f} p.p.)" for k, v in ganhos.items()) + ".")
            perdas = dp[m][dp[m] < -0.01]
            if len(perdas):
                d.append(f"Pré-processamento prejudicou o {m} em: " + ", ".join(
                    f"{_nome_tipo(k)} ({v * 100:.1f} p.p.)" for k, v in perdas.items()) + ".")
    if t2:
        rg = t2["robustez_geral"]
        d.append("Índice de robustez (AUC normalizada média, 1 = não degrada): " +
                 ", ".join(f"{m} {v:.2f}" for m, v in rg.items()) + ".")
        pior = t2["indice"]["auc_normalizada"].groupby("degradacao").mean().idxmin()
        d.append(f"Degradação mais nociva em média: <b>{degrade.NIVEIS[pior]['rotulo']}</b>.")
    return d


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

    # CSVs/Markdown de apoio ao artigo
    tab = pasta / "tabelas"
    tab.mkdir(exist_ok=True)
    md = ["# Resumo dos resultados\n"]
    for k, v in {**t1, **({"robustez_indice": t2["indice"], "robustez_geral": t2["robustez_geral"]} if t2 else {})}.items():
        v.to_csv(tab / f"{k}.csv", encoding="utf-8")
        md += [f"\n## {k}\n", v.round(4).to_markdown() if hasattr(v, "to_markdown") else str(v)]
    try:
        (pasta / "RESUMO.md").write_text("\n".join(md), encoding="utf-8")
    except ImportError:  # tabulate ausente
        pass

    dest = _destaques(t1, t2, motores)
    r = t1["resumo"]
    tiposn = df1.tipo.nunique()
    ndocs = df1.id.nunique()

    kpis = "".join(
        f"<div class='kpi'><span>{m}</span><b>{r.loc[m, 'acuracia_char'] * 100:.1f}%</b>"
        f"<span>acurácia · F1 {r.loc[m, 'f1_palavra'] * 100:.1f}% · {r.loc[m, 'tempo_ocr_s']:.2f} s/doc</span></div>"
        for m in motores)

    resumo_tab = r[list(METRICAS) + ["wer", "cer_sem_acento", "tempo_ocr_s", "tempo_mediano_s"]].rename(
        columns={**METRICAS, "wer": "WER", "cer_sem_acento": "CER s/ acento", "tempo_ocr_s": "Tempo médio",
                 "tempo_mediano_s": "Tempo mediano"})

    so_reais = amb.get("origem") == "reais"
    origem_txt = (
        "Documentos <b>reais</b> de conjuntos públicos com transcrição oficial: FUNSD (formulários escaneados), "
        "CORD (fotos de celular de cupons) e IAM (linhas manuscritas). Textos em inglês/indonésio; "
        "motores com a mesma configuração do experimento sintético (Tesseract com modelo <code>por</code>)."
        if so_reais else f"Documentos sintéticos ({amb.get('n_por_tipo', '?')} por tipo).")

    def ptab(k, **kw):
        return _tabela_html(t1[k].rename(index=_nome_tipo), idx_nome="Tipo", **kw)

    secoes = [f"""
<h1>OCR e IA no processamento de documentos multimídia{' — documentos reais' if so_reais else ''}</h1>
<p class='sub'>Redes Multimídia (EN05228) · UFPA · Tema 14 · gerado em {amb.get('data', '')}</p>
<div class='card'><b>Pergunta de investigação.</b> Como o tipo de documento (impresso, digitalizado, cupom,
tabela, manuscrito, foto, slide) e degradações típicas de captura afetam a acurácia, a precisão, o recall e o
tempo de motores de OCR clássico (Tesseract/LSTM) e baseados em aprendizado profundo (RapidOCR/PP-OCR e
EasyOCR/CRAFT+CRNN)? Um pré-processamento clássico de imagem compensa as degradações?</div>
<div class='kpis'>{kpis}</div>
<h2>Destaques</h2><ul>{''.join(f'<li>{x}</li>' for x in dest)}</ul>
<h2>1. Configuração experimental</h2>
<ul><li>{ndocs} documentos de {tiposn} tipos, gabarito conhecido. {origem_txt}</li>
<li>O TrOCR é especialista em escrita à mão e só é aplicado aos manuscritos; suas médias gerais
referem-se apenas a esse tipo.</li>
<li>Motores: {', '.join(f"{m} (carga do modelo {amb.get('motores', {}).get(m, {}).get('tempo_carga_s', '?')} s)" for m in motores)}.</li>
<li>Execução em CPU: {html.escape(amb.get('cpu', ''))} · {html.escape(amb.get('plataforma', ''))} · Python {amb.get('python', '')}.</li>
<li>Tempo medido com <code>perf_counter</code> apenas na inferência, após aquecimento; carga do modelo medida à parte.</li>
<li>Métricas após normalizar espaços. Caractere: alinhamento de Levenshtein (CER, acurácia = 1−CER, precisão = corretos/saída,
recall = corretos/gabarito). Palavra: multiconjunto de tokens (precisão, recall, F1) e WER.</li></ul>
<h2>2. Resultado geral</h2>
<div class='card'><img src='{_img64(f1['resumo'])}' alt='Métricas médias por motor'></div>
{_tabela_html(resumo_tab.T, pct_cols=('*',), idx_nome='Métrica').replace('%</td>', '%</td>')}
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
"""]
    if "preproc" in f1:
        secoes.append(f"""<h2>5. Efeito do pré-processamento</h2>
<p>Pipeline adaptativo e seletivo: se a imagem parece <b>foto</b> (menos de 60% de fundo claro) segue sem alteração;
se é <b>scan</b>: estima a altura das letras e amplia até ~30 px, corrige iluminação, corrige inclinação (deskew),
sem binarizar.
Custo médio do pré-processamento: {t1['tempo_preproc'].mean():.3f} s/doc.</p>
<div class='card'><img src='{_img64(f1['preproc'])}' alt='Efeito do pré-processamento'></div>
{_tabela_html((t1['delta_preproc'] * 100).rename(index=_nome_tipo), idx_nome='Δ p.p. (com − sem)', destacar_max=True)}""")
    if t2:
        ind = t2["indice"].reset_index()
        ind["degradacao"] = ind["degradacao"].map(lambda d: degrade.NIVEIS[d]["rotulo"])
        mr = [m for m in motores if m in set(ind.motor)]
        piv = ind.pivot_table(index="degradacao", columns="motor", values="auc_normalizada")[mr]
        ret = ind.pivot_table(index="degradacao", columns="motor", values="retencao_nivel_max")[mr]
        secoes.append(f"""<h2>6. Robustez</h2>
<p>Formulários sintéticos limpos (sem efeito de scanner) com 6 degradações em 5 níveis. <b>AUC normalizada</b> = média da acurácia nos 5 níveis ÷
acurácia sem degradação (1,00 = imune). <b>Retenção</b> = acurácia no nível mais severo ÷ acurácia sem degradação.</p>
<div class='card'><img src='{_img64(f2['robustez'])}' alt='Curvas de robustez'></div>
<h3>AUC normalizada</h3>{_tabela_html(piv, idx_nome='Degradação', destacar_max=True)}
<h3>Retenção no nível mais severo</h3>{_tabela_html(ret, pct_cols=('*',), idx_nome='Degradação', destacar_max=True)}""")

    # exemplos lado a lado
    ex = []
    pasta_saidas = pasta / "saidas_ocr"
    for tipo in t1["tipo_acuracia_char"].index:
        did = df1[df1.tipo == tipo].id.iloc[0]
        gt_p = pasta_saidas / "_gabarito" / f"{did}.txt"
        if not gt_p.exists():
            gt_p = next((RAIZ / "data").rglob(f"{did}.txt"), None)
        gt = gt_p.read_text(encoding="utf-8") if gt_p else ""
        cols = [f"<div><b>Gabarito</b><pre>{html.escape(gt[:500])}</pre></div>"]
        for m in motores:
            p = pasta_saidas / m / "sem_preproc" / f"{did}.txt"
            if p.exists():
                acc = df1[(df1.id == did) & (df1.motor == m) & (~df1.preproc)].acuracia_char.iloc[0]
                cols.append(f"<div><b>{m}</b> · {acc * 100:.1f}%<pre>{html.escape(p.read_text(encoding='utf-8')[:500])}</pre></div>")
        ex.append(f"<details><summary>{_nome_tipo(tipo)} — {did}</summary><div class='ex'>{''.join(cols)}</div></details>")
    secoes.append("<h2>7. Exemplos de saída</h2>" + "".join(ex))
    if so_reais:
        lim = """<h2>8. Limitações</h2><ul>
<li>O gabarito dos conjuntos reais não cobre todo o texto visível (CORD borra dados pessoais e não anota marcas d'água;
FUNSD não anota alguns trechos). Texto lido corretamente mas fora do gabarito conta como erro: a <b>precisão</b> fica
subestimada e o <b>recall</b> é a métrica mais confiável aqui.</li>
<li>Em formulários a ordem de leitura é ambígua (colunas, campos); métricas de caractere penalizam ordem diferente, as
de palavra (multiconjunto) não.</li>
<li>Documentos em inglês/indonésio, enquanto o Tesseract usa o modelo de português e o EasyOCR o leitor <code>pt</code>.</li>"""
    else:
        lim = """<h2>8. Limitações</h2><ul>
<li>Documentos sintéticos: controlam o gabarito e as degradações, mas não cobrem toda a variabilidade real
(ver o relatório de documentos reais em <code>resultados/reais/</code>, com os mesmos três tipos).</li>
<li>“Manuscrito” é simulado com fontes cursivas; escrita à mão real tende a ser bem mais difícil.</li>"""
    secoes.append(lim + """
<li>Execução somente em CPU; motores de deep learning ganham muito com GPU.</li>
<li>O tempo do Tesseract inclui a criação de um processo por imagem (~dezenas de ms).</li>
<li>Métricas ignoram layout/ordem de leitura além da sequência de linhas.</li></ul>""")

    doc = f"<!doctype html><html lang='pt-BR'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>" \
          f"<title>Relatório OCR — Redes Multimídia</title><style>{CSS}</style></head><body><main>{''.join(secoes)}</main></body></html>"
    (pasta / "relatorio.html").write_text(doc, encoding="utf-8")
    print(f"Relatório: {pasta / 'relatorio.html'}")
