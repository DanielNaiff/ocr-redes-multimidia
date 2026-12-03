"""Gerador de documentos sintéticos com gabarito conhecido.

Os três tipos (formulario, cupom_foto e manuscrito) espelham os conjuntos reais
usados no benchmark. Cada documento gera <id>.png e <id>.txt em data/sinteticos/<tipo>/.
"""

import json
import random
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import RAIZ, degrade

FONTES_BUSCA = [
    Path(r"C:\Windows\Fonts"),
    Path("/usr/share/fonts"),
    Path("/usr/local/share/fonts"),
    Path("/System/Library/Fonts"),
    Path("/Library/Fonts"),
]

FONTES_IMPRESSO = [
    "times.ttf",
    "arial.ttf",
    "georgia.ttf",
    "calibri.ttf",
    "verdana.ttf",
    "DejaVuSerif.ttf",
    "DejaVuSans.ttf",
    "LiberationSerif-Regular.ttf",
    "LiberationSans-Regular.ttf",
]
FONTES_NEGRITO = [
    "arialbd.ttf",
    "timesbd.ttf",
    "DejaVuSans-Bold.ttf",
    "DejaVuSerif-Bold.ttf",
    "LiberationSans-Bold.ttf",
]
FONTES_MONO = [
    "consola.ttf",
    "cour.ttf",
    "DejaVuSansMono.ttf",
    "LiberationMono-Regular.ttf",
]
FONTES_MANUSCRITO = [
    "Inkfree.ttf",
    "segoepr.ttf",
    "segoesc.ttf",
    "Z003-MediumItalic.otf",
    "DejaVuSerif-Italic.ttf",
    "DejaVuSans-Oblique.ttf",
]

_CACHE_FONTES: dict[str, Path | None] = {}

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
ORGAOS = ["COORDENAÇÃO DE PESQUISA E EXTENSÃO", "SETOR DE PROTOCOLO ACADÊMICO",
          "DEPARTAMENTO DE REDES E SISTEMAS", "SECRETARIA DE CURSOS DE GRADUAÇÃO"]
TITULOS = ["FORMULÁRIO DE SOLICITAÇÃO", "FICHA DE CADASTRO", "REQUERIMENTO DE MATRÍCULA",
           "TERMO DE ENTREGA DE DOCUMENTOS"]
CURSOS = ["Engenharia da Computação", "Sistemas de Informação", "Ciência da Computação",
          "Engenharia Elétrica", "Telecomunicações"]
ASSUNTOS = ["Revisão de nota da segunda avaliação", "Trancamento parcial de disciplina",
            "Emissão de declaração de vínculo", "Aproveitamento de estudos", "Segunda chamada de prova"]


def _procurar_fonte(nome: str) -> Path | None:
    if nome in _CACHE_FONTES:
        return _CACHE_FONTES[nome]
    encontrado = None
    for base in FONTES_BUSCA:
        if not base.exists():
            continue
        direto = base / nome
        if direto.is_file():
            encontrado = direto
            break
        achado = next(base.rglob(nome), None)
        if achado and achado.is_file():
            encontrado = achado
            break
    _CACHE_FONTES[nome] = encontrado
    return encontrado


def _disponiveis(candidatos: list[str]) -> list[str]:
    return [n for n in candidatos if _procurar_fonte(n) is not None]


def _escolher_fonte(candidatos: list[str], tam: int, rng: random.Random | None = None):
    validas = _disponiveis(candidatos)
    if validas:
        nome = rng.choice(validas) if rng is not None else validas[0]
        caminho = _procurar_fonte(nome)
        if caminho is not None:
            return ImageFont.truetype(str(caminho), tam)
    return ImageFont.load_default(size=tam)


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


def _efeito_foto(bgr: np.ndarray, rng: random.Random, pad: int = 120) -> np.ndarray:
    """Simula foto de celular com perspectiva, gradiente de iluminação, desfoque e JPEG."""
    h, w = bgr.shape[:2]
    W, H = w + 2 * pad, h + 2 * pad

    def _desvio():
        return rng.uniform(-0.35, 0.35) * pad

    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([
        [pad + _desvio(), pad + _desvio()],
        [pad + w + _desvio(), pad + _desvio()],
        [pad + w + _desvio(), pad + h + _desvio()],
        [pad + _desvio(), pad + h + _desvio()],
    ])
    M = cv2.getPerspectiveTransform(src, dst)
    mesa = (int(rng.uniform(30, 110)), int(rng.uniform(40, 120)), int(rng.uniform(50, 150)))
    bgr = cv2.warpPerspective(bgr, M, (W, H), borderValue=mesa)
    yy, xx = np.mgrid[0:H, 0:W]
    ang = rng.uniform(0, 2 * np.pi)
    grad = np.cos(ang) * xx / W + np.sin(ang) * yy / H
    grad = (grad - grad.min()) / (np.ptp(grad) + 1e-9)
    luz = 0.55 + 0.45 * grad
    bgr = np.clip(bgr.astype(float) * luz[..., None] * np.array([0.95, 1.0, 1.05]), 0, 255).astype(np.uint8)
    bgr = degrade.desfoque(bgr, rng.uniform(0.8, 1.4))
    bgr = degrade.ruido_gaussiano(bgr, 6, np.random.default_rng(rng.randint(0, 10**6)))
    return degrade.compressao_jpeg(bgr, rng.randint(45, 70))


def _efeito_scan(bgr: np.ndarray, rng: random.Random, largura_final: int) -> np.ndarray:
    """Simula scanner antigo com tons de cinza, inclinação leve, ruído e baixa resolução."""
    cinza = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    bgr = cv2.cvtColor(cinza, cv2.COLOR_GRAY2BGR)
    bgr = degrade.rotacao(bgr, rng.uniform(-1.5, 1.5))
    bgr = degrade.desfoque(bgr, rng.uniform(0.5, 0.9))
    bgr = degrade.ruido_gaussiano(bgr, rng.uniform(8, 16), np.random.default_rng(rng.randint(0, 10**6)))
    nr = np.random.default_rng(rng.randint(0, 10**6))
    for _ in range(250):
        y, x = nr.integers(0, bgr.shape[0]), nr.integers(0, bgr.shape[1])
        cv2.circle(bgr, (int(x), int(y)), int(nr.integers(1, 3)), (80, 80, 80), -1)
    f = largura_final / bgr.shape[1]
    return cv2.resize(bgr, (largura_final, int(bgr.shape[0] * f)), interpolation=cv2.INTER_AREA)


def formulario(rng: random.Random, limpo: bool = False):
    W = 1240
    f_lab = _escolher_fonte(["timesbd.ttf", "arialbd.ttf"] + FONTES_NEGRITO[2:], 26, rng)
    f_val = _escolher_fonte(FONTES_MONO + FONTES_MANUSCRITO, 26, rng)
    f_peq = _escolher_fonte(FONTES_IMPRESSO, 20)
    f_tit = _escolher_fonte(FONTES_NEGRITO, 32)
    f_op = _escolher_fonte(FONTES_IMPRESSO, 26)
    img = Image.new("RGB", (W, 1500), "white")
    d = ImageDraw.Draw(img)
    gt: list[str] = []
    y = 50
    cab = (
        f"PROTOCOLO Nº {rng.randint(2026000, 2026999)}",
        f"{rng.choice(CIDADES)}, {rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/2026",
        f"Pág. 0{rng.randint(1, 3)}",
    )
    for x, t in zip((70, 520, 1050), cab):
        d.text((x, y), t, font=f_peq, fill=(30, 30, 30))
    gt.append(" ".join(cab))
    y += 70
    for t, f in ((rng.choice(ORGAOS), f_tit), (rng.choice(TITULOS), f_lab)):
        lw = f.getlength(t)
        d.text(((W - lw) / 2, y), t, font=f, fill=(10, 10, 10))
        gt.append(t)
        y += 60
    d.line([70, y, W - 70, y], fill=(0, 0, 0), width=3)
    y += 40
    nome = rng.choice(NOMES)
    linhas_campos = [
        [("Nome:", nome)],
        [("Matrícula:", f"2026{rng.randint(10000, 99999)}"), ("Curso:", rng.choice(CURSOS))],
        [("Cidade:", rng.choice(CIDADES)), ("Telefone:", f"(91) 9{rng.randint(1000, 9999)}-{rng.randint(1000, 9999)}")],
        [("Assunto:", rng.choice(ASSUNTOS))],
        [("Data:", f"{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/2026")],
    ]
    for campos in linhas_campos:
        x = 70
        partes = []
        for k, (lab, val) in enumerate(campos):
            if k == 1:
                x = 680
            d.text((x, y), lab, font=f_lab, fill=(10, 10, 10))
            xv = x + f_lab.getlength(lab) + 14
            fim = 640 if len(campos) > 1 and k == 0 else W - 70
            d.line([xv - 4, y + 34, fim, y + 34], fill=(40, 40, 40), width=2)
            d.text((xv + 6, y + rng.randint(-3, 2)), val, font=f_val, fill=rng.choice([(15, 15, 15), (20, 30, 120)]))
            partes += [lab, val]
        gt.append(" ".join(partes))
        y += 66

    # Caixas de seleção
    d.text((70, y), "Modalidade:", font=f_lab, fill=(10, 10, 10))
    x = 70 + f_lab.getlength("Modalidade:") + 30
    opcoes = ["Presencial", "Remoto", "Híbrido"]
    marcada = rng.randrange(3)
    for i, op in enumerate(opcoes):
        d.rectangle([x, y + 6, x + 22, y + 28], outline=(0, 0, 0), width=2)
        if i == marcada:
            d.line([x + 3, y + 17, x + 10, y + 25], fill=(0, 0, 0), width=3)
            d.line([x + 10, y + 25, x + 20, y + 8], fill=(0, 0, 0), width=3)
        d.text((x + 32, y), op, font=f_op, fill=(10, 10, 10))
        x += 32 + f_op.getlength(op) + 50
    gt.append("Modalidade: " + " ".join(opcoes))
    y += 80

    # Observação em fonte menor dentro de um quadro
    obs = "OBSERVAÇÃO: " + " ".join(rng.sample(FRASES, 2))
    linhas_obs = _quebrar(obs, f_peq, W - 200)
    d.rectangle([70, y - 12, W - 70, y + 30 * len(linhas_obs) + 8], outline=(0, 0, 0), width=2)
    for l in linhas_obs:
        d.text((90, y), l, font=f_peq, fill=(20, 20, 20))
        gt.append(l)
        y += 30
    y += 50
    rod = f"Rua Fictícia, {rng.randint(10, 999)} - {rng.choice(CIDADES)} - PA"
    d.text(((W - f_peq.getlength(rod)) / 2, y), rod, font=f_peq, fill=(30, 30, 30))
    gt.append(rod)
    img = img.crop((0, 0, W, y + 70))
    bgr = _pil_para_bgr(img)
    if not limpo:
        bgr = _efeito_scan(bgr, rng, largura_final=rng.randint(780, 880))
    return bgr, "\n".join(gt)


def _cupom_render(rng):
    fonte = _escolher_fonte(FONTES_MONO, 22)
    cols = 40
    loja = rng.choice(LOJAS)
    linhas = [
        loja.center(cols).rstrip(),
        f"{rng.choice(CIDADES).upper()} - PA".center(cols).rstrip(),
        "-" * cols,
        "CUPOM NAO FISCAL - DOCUMENTO DE TESTE",
        "-" * cols,
    ]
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
    cinza = rng.randint(60, 110)
    for i, l in enumerate(linhas):
        d.text((margem, margem + i * passo), l, font=fonte, fill=(cinza, cinza, cinza))
    bgr = _pil_para_bgr(img).astype(float)
    for _ in range(rng.randint(1, 3)):  # faixas de desgaste térmico
        x, lw = rng.randint(0, largura - 40), rng.randint(10, 40)
        bgr[:, x:x + lw] = 255 - (255 - bgr[:, x:x + lw]) * rng.uniform(0.45, 0.7)
    fade = np.linspace(0.75, 1.0, bgr.shape[0])[:, None, None] if rng.random() < 0.5 else 1.0
    bgr = np.clip(255 - (255 - bgr) * fade, 0, 255).astype(np.uint8)
    gt = "\n".join(l for l in linhas if set(l) != {"-"})
    return bgr, gt


def cupom_foto(rng: random.Random):
    bgr, gt = _cupom_render(rng)
    return _efeito_foto(bgr, rng, pad=140), gt


def manuscrito(rng: random.Random):
    validas = _disponiveis(FONTES_MANUSCRITO)
    fonte_candidatas = [rng.choice(validas)] if validas else FONTES_MANUSCRITO
    tam = 34
    largura, margem = 1240, 90
    frases = rng.sample(FRASES, 3)
    fonte = _escolher_fonte(fonte_candidatas, tam)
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
            f = _escolher_fonte(fonte_candidatas, tam + rng.randint(-3, 3))
            y = margem + i * passo + rng.randint(-4, 4)
            d.text((x, y), palavra, font=f, fill=tinta)
            x += f.getlength(palavra + " ") + rng.randint(-2, 6)
    return _pil_para_bgr(img), "\n".join(linhas)


TIPOS = {"formulario": formulario, "cupom_foto": cupom_foto, "manuscrito": manuscrito}


def _relativo(caminho: str) -> str:
    try:
        return Path(caminho).resolve().relative_to(RAIZ).as_posix()
    except ValueError:
        return Path(caminho).as_posix()


def _salvar(pasta: Path, did: str, tipo: str, img, gt) -> dict:
    pasta.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(pasta / f"{did}.png"), img)
    (pasta / f"{did}.txt").write_text(gt, encoding="utf-8")
    return {"id": did, "tipo": tipo, "imagem": str(pasta / f"{did}.png"), "gabarito": gt}


def gerar_dataset(destino: Path, n_por_tipo: int = 8, semente: int = 42) -> list[dict]:
    destino = Path(destino)
    itens = []
    for tipo, fn in TIPOS.items():
        for i in range(n_por_tipo):
            img, gt = fn(random.Random(f"{semente}-{tipo}-{i}"))
            itens.append(_salvar(destino / tipo, f"{tipo}_{i:02d}", tipo, img, gt))
    em_disco = [{**it, "imagem": _relativo(it["imagem"])} for it in itens]
    (destino / "indice.json").write_text(json.dumps(em_disco, ensure_ascii=False, indent=1), encoding="utf-8")
    return itens


def gerar_base_robustez(destino: Path, n: int = 4, semente: int = 42) -> list[dict]:
    """Gera formulários limpos como base para as degradações do experimento de robustez."""
    pasta = Path(destino) / "formulario_limpo"
    itens = []
    for i in range(n):
        rng = random.Random(f"{semente}-robustez-{i}")
        img, gt = formulario(rng, limpo=True)
        itens.append(_salvar(pasta, f"formulario_limpo_{i:02d}", "formulario_limpo", img, gt))
    return itens


def carregar_reais(pasta: Path) -> list[dict]:
    """Lê imagens reais e seus respectivos gabaritos .txt de data/reais/<tipo>/."""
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
                itens.append({
                    "id": f"{tipo}_{img.stem}",
                    "tipo": tipo,
                    "imagem": str(img),
                    "gabarito": gt.read_text(encoding="utf-8"),
                    "maiusculas": (img.parent / "_gabarito_em_maiusculas").exists(),
                })
    return itens
