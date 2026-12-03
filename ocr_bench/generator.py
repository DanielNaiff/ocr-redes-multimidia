"""Gerador de documentos sintéticos com gabarito (ground truth) conhecido.

Tipos de documento:
    impresso_limpo   - texto corrido digital (PDF/scan perfeito)
    digitalizado     - página impressa passada em scanner (inclinação, ruído, papel amarelado)
    cupom_fiscal     - recibo de impressora térmica (fonte monoespaçada, tinta desbotada)
    tabela           - tabela com grade, cabeçalho e números
    manuscrito       - simulação de escrita à mão (fontes cursivas, linha de base irregular)
    foto_celular     - documento fotografado (perspectiva, sombra, desfoque, JPEG)
    slide            - quadro de slide/vídeo: texto sobre fundo colorido e legenda

Cada documento gera <id>.png e <id>.txt (gabarito) em data/sinteticos/<tipo>/.
Todos os nomes, lojas e valores são fictícios.
"""
from __future__ import annotations

import json
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import RAIZ, degrade

FONTES_DIR = Path(r"C:\Windows\Fonts")
FONTES_IMPRESSO = ["times.ttf", "arial.ttf", "georgia.ttf", "calibri.ttf", "verdana.ttf"]
FONTES_MANUSCRITO = ["Inkfree.ttf", "segoepr.ttf", "segoesc.ttf"]
FONTE_MONO = "consola.ttf"
FONTE_NEGRITO = "arialbd.ttf"

FRASES = [
    "A transmissão de vídeo pela Internet depende da largura de banda disponível.",
    "O protocolo HTTP adaptativo ajusta a qualidade conforme as condições da rede.",
    "Sistemas multimídia combinam texto, áudio, imagem e vídeo em uma única aplicação.",
    "A latência é o tempo que um pacote leva para ir da origem até o destino.",
    "Codecs modernos reduzem o tamanho dos arquivos sem perda perceptível de qualidade.",
    "O reconhecimento óptico de caracteres converte imagens de texto em dados editáveis.",
    "Documentos digitalizados frequentemente apresentam ruído, manchas e inclinação.",
    "A universidade publicou o edital com as datas de inscrição e os critérios de seleção.",
    "Bibliotecas digitais preservam acervos históricos e facilitam a pesquisa acadêmica.",
    "A qualidade de experiência considera a percepção do usuário sobre o serviço.",
    "Redes de distribuição de conteúdo aproximam os dados dos usuários finais.",
    "O jitter representa a variação do atraso entre pacotes consecutivos.",
    "Na Amazônia, a conectividade ainda é um desafio para muitas comunidades ribeirinhas.",
    "Belém recebeu visitantes de várias regiões durante o festival de inverno.",
    "As notas fiscais eletrônicas simplificaram a contabilidade das pequenas empresas.",
    "O aluno deve entregar o relatório final até a próxima sexta-feira, às dezoito horas.",
    "Inteligência artificial é usada para indexar e legendar vídeos automaticamente.",
    "A compressão com perdas descarta informações menos relevantes para a visão humana.",
    "O sinal analógico é amostrado e quantizado durante o processo de digitalização.",
    "Câmeras de segurança enviam imagens para servidores na nuvem em tempo real.",
    "Uma boa iluminação melhora muito o resultado da leitura automática de documentos.",
    "O açaí, a castanha e o cupuaçu são produtos típicos da economia paraense.",
    "Os pesquisadores compararam três algoritmos em condições diferentes de ruído.",
    "A reunião do conselho foi adiada para o dia quinze de março, no auditório principal.",
    "Mensagens de voz e chamadas de vídeo exigem baixa latência para soarem naturais.",
    "O certificado será emitido somente após a confirmação da frequência mínima.",
    "Cada página do acervo foi fotografada com resolução de trezentos pontos por polegada.",
    "O índice de acertos aumentou depois que as imagens passaram por binarização.",
]

PRODUTOS = [
    "ARROZ TIPO 1 5KG", "FEIJAO CARIOCA 1KG", "ACUCAR CRISTAL 2KG", "CAFE TORRADO 500G",
    "LEITE INTEGRAL 1L", "OLEO DE SOJA 900ML", "MACARRAO ESPAGUETE", "FARINHA DE MANDIOCA",
    "SABAO EM PO 1KG", "DETERGENTE 500ML", "PAO DE FORMA", "BISCOITO RECHEADO",
    "SUCO DE ACEROLA", "AGUA MINERAL 1,5L", "MANTEIGA 200G", "QUEIJO COALHO KG",
]
LOJAS = ["MERCADINHO BOA VISTA", "SUPERMERCADO RIO GUAMA", "EMPORIO DA VILA", "ATACADO NORTE SUL"]
NOMES = ["Ana Souza", "Bruno Lima", "Carla Dias", "Diego Rocha", "Elisa Matos", "Fábio Nunes",
         "Gabriela Reis", "Hugo Pinto", "Íris Costa", "João Alves", "Lúcia Mendes", "Marcos Teles"]
CIDADES = ["Belém", "Ananindeua", "Marabá", "Santarém", "Castanhal", "Altamira", "Bragança"]


def _fonte(nome: str, tam: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTES_DIR / nome), tam)


def _quebrar(texto: str, fonte, largura: int) -> list[str]:
    linhas, atual = [], ""
    for p in texto.split():
        teste = f"{atual} {p}".strip()
        if fonte.getlength(teste) <= largura:
            atual = teste
        else:
            linhas.append(atual)
            atual = p
    if atual:
        linhas.append(atual)
    return linhas


def _pil_para_bgr(img: Image.Image) -> np.ndarray:
    return cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2BGR)


def _paragrafos(rng: random.Random, n_par=2, frases_por_par=(2, 3)) -> list[str]:
    frases = rng.sample(FRASES, n_par * frases_por_par[1])
    pars, k = [], 0
    for _ in range(n_par):
        n = rng.randint(*frases_por_par)
        pars.append(" ".join(frases[k:k + n]))
        k += n
    return pars


def _pagina_texto(rng, fonte_nome, tam=30, largura=1240, margem=80, cor=(20, 20, 20), fundo=(255, 255, 255)):
    fonte = _fonte(fonte_nome, tam)
    linhas = []
    for par in _paragrafos(rng):
        linhas += _quebrar(par, fonte, largura - 2 * margem)
        linhas.append("")
    linhas = linhas[:-1]
    passo = int(tam * 1.5)
    altura = 2 * margem + passo * len(linhas)
    img = Image.new("RGB", (largura, altura), fundo)
    d = ImageDraw.Draw(img)
    for i, l in enumerate(linhas):
        d.text((margem, margem + i * passo), l, font=fonte, fill=cor)
    return img, "\n".join(l for l in linhas if l)


# ---------------------------------------------------------------- tipos

def impresso_limpo(rng):
    img, gt = _pagina_texto(rng, rng.choice(FONTES_IMPRESSO))
    return _pil_para_bgr(img), gt


def digitalizado(rng):
    img, gt = _pagina_texto(rng, rng.choice(FONTES_IMPRESSO), cor=(35, 35, 35), fundo=(238, 232, 215))
    bgr = _pil_para_bgr(img)
    bgr = degrade.rotacao(bgr, rng.uniform(-3, 3))
    bgr = degrade.desfoque(bgr, rng.uniform(0.6, 1.1))
    bgr = degrade.ruido_gaussiano(bgr, rng.uniform(10, 22), np.random.default_rng(rng.randint(0, 10**6)))
    # manchas/pontos de poeira
    nr = np.random.default_rng(rng.randint(0, 10**6))
    for _ in range(300):
        y, x = nr.integers(0, bgr.shape[0]), nr.integers(0, bgr.shape[1])
        cv2.circle(bgr, (int(x), int(y)), int(nr.integers(1, 3)), (90, 90, 90), -1)
    return bgr, gt


def cupom_fiscal(rng):
    fonte = _fonte(FONTE_MONO, 22)
    cols = 40
    loja = rng.choice(LOJAS)
    linhas = [loja.center(cols).rstrip(), f"{rng.choice(CIDADES).upper()} - PA".center(cols).rstrip(),
              "-" * cols, "CUPOM NAO FISCAL - DOCUMENTO DE TESTE", "-" * cols]
    total = 0.0
    for p in rng.sample(PRODUTOS, rng.randint(5, 8)):
        q = rng.randint(1, 4)
        v = round(rng.uniform(2, 35), 2)
        total += q * v
        esq = f"{q}x {p}"
        dir_ = f"{q * v:.2f}".replace(".", ",")
        linhas.append(esq + " " * (cols - len(esq) - len(dir_)) + dir_)
    linhas += ["-" * cols]
    t = f"{total:.2f}".replace(".", ",")
    linhas.append("TOTAL R$" + " " * (cols - 8 - len(t)) + t)
    linhas.append(f"PAGAMENTO: {rng.choice(['PIX', 'DINHEIRO', 'CARTAO DEBITO'])}")
    linhas.append(f"{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/2026 {rng.randint(8, 21):02d}:{rng.randint(0, 59):02d}")
    largura, margem, passo = 576, 24, 32
    img = Image.new("RGB", (largura, 2 * margem + passo * len(linhas)), (250, 250, 247))
    d = ImageDraw.Draw(img)
    cinza = rng.randint(60, 110)  # impressão térmica desbotada
    for i, l in enumerate(linhas):
        d.text((margem, margem + i * passo), l, font=fonte, fill=(cinza, cinza, cinza))
    bgr = _pil_para_bgr(img).astype(float)
    # faixas verticais de desgaste do cabeçote térmico
    for _ in range(rng.randint(1, 3)):
        x, lw = rng.randint(0, largura - 40), rng.randint(10, 40)
        bgr[:, x:x + lw] = 255 - (255 - bgr[:, x:x + lw]) * rng.uniform(0.45, 0.7)
    fade = np.linspace(0.75, 1.0, bgr.shape[0])[:, None, None] if rng.random() < 0.5 else 1.0
    bgr = 255 - (255 - bgr) * fade
    bgr = degrade.ruido_gaussiano(np.clip(bgr, 0, 255).astype(np.uint8), 8, np.random.default_rng(rng.randint(0, 10**6)))
    gt = "\n".join(l for l in linhas if set(l) != {"-"})
    return bgr, gt


def tabela(rng):
    fonte, fonte_b = _fonte("arial.ttf", 24), _fonte(FONTE_NEGRITO, 24)
    cab = ["Nome", "Cidade", "Nota", "Faltas"]
    linhas = [cab] + [[n, rng.choice(CIDADES), f"{rng.uniform(4, 10):.1f}".replace(".", ","), str(rng.randint(0, 12))]
                      for n in rng.sample(NOMES, rng.randint(6, 9))]
    larg_cols = [300, 260, 140, 140]
    margem, alt_lin = 60, 52
    W, H = margem * 2 + sum(larg_cols), margem * 2 + alt_lin * len(linhas)
    img = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(img)
    d.rectangle([margem, margem, W - margem, margem + alt_lin], fill=(225, 230, 240))
    for i, row in enumerate(linhas):
        y = margem + i * alt_lin
        x = margem
        for j, cel in enumerate(row):
            d.text((x + 14, y + 12), cel, font=fonte_b if i == 0 else fonte, fill=(15, 15, 15))
            x += larg_cols[j]
    for i in range(len(linhas) + 1):
        d.line([margem, margem + i * alt_lin, W - margem, margem + i * alt_lin], fill=(60, 60, 60), width=2)
    x = margem
    for c in [0] + larg_cols:
        x += c
        d.line([x, margem, x, H - margem], fill=(60, 60, 60), width=2)
    gt = "\n".join(" ".join(r) for r in linhas)
    return _pil_para_bgr(img), gt


def manuscrito(rng):
    fonte_nome = rng.choice(FONTES_MANUSCRITO)
    tam = 34
    largura, margem = 1240, 90
    frases = rng.sample(FRASES, 3)
    fonte = _fonte(fonte_nome, tam)
    linhas = _quebrar(" ".join(frases), fonte, largura - 2 * margem - 60)
    passo = 64
    H = 2 * margem + passo * len(linhas)
    img = Image.new("RGB", (largura, H), (252, 252, 246))
    d = ImageDraw.Draw(img)
    for y in range(margem + 48, H, passo):  # papel pautado
        d.line([40, y, largura - 40, y], fill=(170, 200, 230), width=2)
    tinta = rng.choice([(20, 40, 130), (25, 25, 25), (30, 30, 90)])
    for i, l in enumerate(linhas):
        x = margem + rng.randint(-10, 10)
        for palavra in l.split():
            f = _fonte(fonte_nome, tam + rng.randint(-3, 3))
            y = margem + i * passo + rng.randint(-4, 4)
            d.text((x, y), palavra, font=f, fill=tinta)
            x += f.getlength(palavra + " ") + rng.randint(-2, 6)
    return _pil_para_bgr(img), "\n".join(linhas)


def foto_celular(rng):
    img, gt = _pagina_texto(rng, rng.choice(FONTES_IMPRESSO), tam=32)
    bgr = _pil_para_bgr(img)
    h, w = bgr.shape[:2]
    pad = 120
    W, H = w + 2 * pad, h + 2 * pad
    j = lambda: rng.uniform(-45, 45)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([[pad + j(), pad + j()], [pad + w + j(), pad + j()], [pad + w + j(), pad + h + j()], [pad + j(), pad + h + j()]])
    M = cv2.getPerspectiveTransform(src, dst)
    mesa = (int(rng.uniform(60, 110)), int(rng.uniform(80, 120)), int(rng.uniform(100, 150)))
    bgr = cv2.warpPerspective(bgr, M, (W, H), borderValue=mesa)
    # iluminação irregular (sombra em gradiente + vinheta)
    yy, xx = np.mgrid[0:H, 0:W]
    ang = rng.uniform(0, 2 * np.pi)
    grad = (np.cos(ang) * xx / W + np.sin(ang) * yy / H)
    grad = (grad - grad.min()) / (np.ptp(grad) + 1e-9)
    luz = 0.55 + 0.45 * grad
    bgr = np.clip(bgr.astype(float) * luz[..., None] * np.array([0.95, 1.0, 1.05]), 0, 255).astype(np.uint8)
    bgr = degrade.desfoque(bgr, rng.uniform(0.8, 1.4))
    bgr = degrade.ruido_gaussiano(bgr, 6, np.random.default_rng(rng.randint(0, 10**6)))
    bgr = degrade.compressao_jpeg(bgr, rng.randint(45, 70))
    return bgr, gt


def slide(rng):
    W, H = 1280, 720
    c1 = np.array([rng.randint(0, 80), rng.randint(20, 100), rng.randint(60, 160)], float)
    c2 = np.array([rng.randint(80, 200), rng.randint(20, 120), rng.randint(60, 180)], float)
    t = np.linspace(0, 1, W)[None, :, None]
    fundo = (c1 * (1 - t) + c2 * t) * np.ones((H, 1, 1))
    img = Image.fromarray(fundo.astype(np.uint8))
    d = ImageDraw.Draw(img, "RGBA")
    for _ in range(4):  # formas decorativas semitransparentes
        x, y, r = rng.randint(0, W), rng.randint(0, H), rng.randint(60, 200)
        d.ellipse([x - r, y - r, x + r, y + r], fill=(255, 255, 255, rng.randint(15, 35)))
    temas = ["Streaming Adaptativo", "Qualidade de Experiência", "Redes de Distribuição", "Codificação de Vídeo",
             "Reconhecimento de Texto", "Comunicação em Tempo Real"]
    titulo = rng.choice(temas)
    d.text((70, 60), titulo, font=_fonte(FONTE_NEGRITO, 56), fill=(255, 255, 255))
    fonte = _fonte("segoeui.ttf", 32)
    itens = []
    y = 180
    for frase in rng.sample(FRASES, 3):
        for k, l in enumerate(_quebrar(frase, fonte, W - 200)):
            if k == 0:
                d.ellipse([80, y + 16, 94, y + 30], fill=(255, 210, 90))
            d.text((110, y), l, font=fonte, fill=(245, 245, 245))
            itens.append(l)
            y += 46
        y += 14
    legenda = rng.choice(["Legenda: aula gravada em Belém, Pará", "Fonte: material didático da disciplina",
                          "Transmissão ao vivo - turma de Redes Multimídia"])
    fl = _fonte("arial.ttf", 30)
    lw = fl.getlength(legenda)
    d.rectangle([(W - lw) / 2 - 20, H - 80, (W + lw) / 2 + 20, H - 28], fill=(0, 0, 0, 170))
    d.text(((W - lw) / 2, H - 74), legenda, font=fl, fill=(255, 255, 0))
    bgr = degrade.compressao_jpeg(_pil_para_bgr(img), 75)  # quadro extraído de vídeo
    return bgr, "\n".join([titulo] + itens + [legenda])


TIPOS = {
    "impresso_limpo": impresso_limpo,
    "digitalizado": digitalizado,
    "cupom_fiscal": cupom_fiscal,
    "tabela": tabela,
    "manuscrito": manuscrito,
    "foto_celular": foto_celular,
    "slide": slide,
}


def gerar_dataset(destino: Path, n_por_tipo: int = 8, semente: int = 42) -> list[dict]:
    destino = Path(destino)
    itens = []
    for tipo, fn in TIPOS.items():
        pasta = destino / tipo
        pasta.mkdir(parents=True, exist_ok=True)
        for i in range(n_por_tipo):
            rng = random.Random(f"{semente}-{tipo}-{i}")
            img, gt = fn(rng)
            did = f"{tipo}_{i:02d}"
            cv2.imwrite(str(pasta / f"{did}.png"), img)
            (pasta / f"{did}.txt").write_text(gt, encoding="utf-8")
            itens.append({"id": did, "tipo": tipo, "imagem": str(pasta / f"{did}.png"), "gabarito": gt})
    # o índice em disco guarda caminhos relativos à raiz do projeto (portável entre máquinas)
    em_disco = [{**it, "imagem": _relativo(it["imagem"])} for it in itens]
    (destino / "indice.json").write_text(json.dumps(em_disco, ensure_ascii=False, indent=1), encoding="utf-8")
    return itens


def _relativo(caminho: str) -> str:
    try:
        return Path(caminho).resolve().relative_to(RAIZ).as_posix()
    except ValueError:
        return Path(caminho).as_posix()


def carregar_reais(pasta: Path) -> list[dict]:
    """Documentos reais: data/reais/<tipo>/<nome>.(png|jpg) + <nome>.txt com a transcrição."""
    itens = []
    pasta = Path(pasta)
    if not pasta.exists():
        return itens
    for img in sorted(pasta.rglob("*")):
        if img.suffix.lower() in {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}:
            gt = img.with_suffix(".txt")
            if gt.exists():
                nome_pasta = img.parent.name if img.parent != pasta else "outros"
                tipo = nome_pasta if nome_pasta.startswith("real_") else "real_" + nome_pasta
                itens.append({"id": f"{tipo}_{img.stem}", "tipo": tipo, "imagem": str(img),
                              "gabarito": gt.read_text(encoding="utf-8")})
    return itens
