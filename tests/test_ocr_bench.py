import random
import re
import shutil
import sys
from pathlib import Path

import numpy as np

RAIZ_PROJETO = Path(__file__).resolve().parent.parent
if str(RAIZ_PROJETO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROJETO))

from ocr_bench import RAIZ, degrade, engines, generator, metrics, preprocess, report


def test_metrics_identicos_e_vazios():
    r_igual = metrics.avaliar("Olá, mundo!", "Olá, mundo!")
    assert r_igual["cer"] == 0.0
    assert r_igual["acuracia_char"] == 1.0
    assert r_igual["f1_palavra"] == 1.0
    assert r_igual["wer"] == 0.0

    r_vazio = metrics.avaliar("   ", "")
    assert r_vazio["cer"] == 0.0
    assert r_vazio["acuracia_char"] == 1.0
    assert r_vazio["f1_palavra"] == 1.0
    assert r_vazio["wer"] == 0.0


def test_metrics_erros_e_acentos():
    r = metrics.avaliar("Ação rápida", "Acao rapida")
    assert r["cer"] > 0.0
    assert r["cer_sem_acento"] == 0.0

    r2 = metrics.avaliar("um dois tres", "um quatro")
    assert 0.0 < r2["precisao_palavra"] < 1.0
    assert 0.0 < r2["recall_palavra"] < 1.0
    assert r2["wer"] > 0.0


def test_preprocess_foto_e_scan():
    foto = np.full((120, 160, 3), 40, dtype=np.uint8)
    info_foto = {}
    out_foto = preprocess.preprocessar(foto, info_foto)
    assert info_foto["modo"].startswith("foto")
    assert np.array_equal(out_foto, foto)

    scan = np.full((200, 300, 3), 245, dtype=np.uint8)
    scan[60:80, 40:260] = 20
    info_scan = {}
    out_scan = preprocess.preprocessar(scan, info_scan)
    assert info_scan["modo"] == "scan"
    assert out_scan.ndim == 3 and out_scan.shape[2] == 3
    assert out_scan.dtype == np.uint8


def test_degrade_todos_niveis():
    img = np.full((120, 160, 3), 240, dtype=np.uint8)
    img[40:60, 30:130] = 30
    for tipo in degrade.NIVEIS:
        out0, _ = degrade.aplicar(img, tipo, 0)
        assert np.array_equal(out0, img)
        for nivel in range(1, 5):
            out, _ = degrade.aplicar(img, tipo, nivel)
            assert out.dtype == np.uint8
            assert out.ndim == 3 and out.shape[2] == 3


def test_generator_multiplataforma():
    for i, tipo in enumerate(("formulario", "cupom_foto", "manuscrito")):
        img, gt = generator.TIPOS[tipo](random.Random(f"teste-{tipo}-{i}"))
        assert isinstance(img, np.ndarray)
        assert img.ndim == 3 and img.shape[0] > 50 and img.shape[1] > 50
        assert isinstance(gt, str) and len(gt.strip()) > 10


def test_engines_destokenizar_e_trocr_detector():
    assert engines.destokenizar("Hello , world ! It 's ( fine ) .") == "Hello, world! It's (fine)."
    det = engines.RapidOCR(latino=False)
    trocr = engines.TrOCR(detector=det)
    assert trocr._det is det


def test_report_html_sem_bugs_e_graficos(tmp_path: Path):
    origem = RAIZ / "resultados" / "reais"
    shutil.copy2(origem / "exp1_tipos.csv", tmp_path / "exp1_tipos.csv")
    shutil.copy2(origem / "ambiente.json", tmp_path / "ambiente.json")
    report.gerar(tmp_path)

    html_txt = (tmp_path / "relatorio.html").read_text(encoding="utf-8")
    assert "impresso, digitalizado, cupom, tabela" not in html_txt
    assert "modelo <code>por</code>" not in html_txt

    secao2 = re.search(r"<h2>2\. Resultado geral</h2>.*?<h2>3\.", html_txt, re.S)
    assert secao2 is not None
    bloco = secao2.group(0)
    linha_tempo_medio = re.search(r"<tr><th>Tempo médio</th>.*?</tr>", bloco)
    linha_tempo_mediano = re.search(r"<tr><th>Tempo mediano</th>.*?</tr>", bloco)
    assert linha_tempo_medio is not None
    assert linha_tempo_mediano is not None
    assert " s<" in linha_tempo_medio.group(0)
    assert "%" not in linha_tempo_medio.group(0)
    assert " s<" in linha_tempo_mediano.group(0)
    assert "%" not in linha_tempo_mediano.group(0)

    graficos = tmp_path / "graficos"
    for nome in (
        "fig1_resumo_motores.png",
        "fig2_acuracia_por_tipo.png",
        "fig3_f1_por_tipo.png",
        "fig4_tempo_por_tipo.png",
        "fig5_efeito_preproc.png",
    ):
        assert (graficos / nome).is_file()
