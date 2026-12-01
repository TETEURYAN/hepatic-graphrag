"""Gera as matrizes de confusão por doença de S7/S8 como código TikZ
(vetorial, na identidade visual da tese) em vez de PNG.

Mesmos dados e mesma lógica de `gera_matrizes_confusao.py` (reutiliza as
funções dele): uma matriz 2x2 por doença (real x previsto). A intensidade
da cor de cada célula é a proporção dentro da classe real (normalização
por linha), o que torna visível em que direção -- falso positivo ou falso
negativo -- se concentra o erro de cada classe.

Estilo adaptado do código-fonte de OA-RAG (arXiv:2610.36335): separadores
brancos entre células, rótulo interno com texto branco sobre fundo
escuro e legenda em quadro de cantos arredondados.

Uso:
    uv run --no-sync python3 experiments/grid_search/gera_matrizes_confusao_tikz.py [pasta_saida]
"""

import sys
from pathlib import Path

from sklearn.metrics import confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gera_matrizes_confusao as base  # noqa: E402

SAIDA_PADRAO = base._REPO_ROOT / "ufal-tesis" / "tesis" / "Cap05" / "figuras"

NOMES = {
    "cirrose_hepatica": "Cirrose hepática",
    "esquistossomose": "Esquistossomose",
    "hepatite_c": "Hepatite C",
    "hepatite_b": "Hepatite B",
    "esteatose_hepatica": "Esteatose hepática",
    "hipertensao_portal": "Hipertensão portal",
    "hemorragia_digestiva_alta": "HDA",
    "pbe": "PBE",
}

CELL_W, CELL_H = 1.60, 0.85          # célula da matriz (cm)
TILE_W = 2 * CELL_W                  # largura da matriz de uma doença
GAP_X, GAP_Y = 0.55, 1.45            # espaço entre matrizes
LABEL_W = 1.00                       # coluna dos rótulos "real"
COR = "modoDrift"                    # S7/S8 são do modo drift


def br(x: float, casas: int = 1) -> str:
    return f"{x:.{casas}f}".replace(".", ",")


def coleta(sid: str, arquivo: str, gt: dict) -> tuple[int, float, dict]:
    prog = base.carrega_progresso(arquivo)
    y_true = {c: [] for c in base.CLASSES}
    y_pred = {c: [] for c in base.CLASSES}
    n = exatos = 0
    for pid, gt_set in gt.items():
        chave = f"{sid}__{pid}"
        if chave not in prog or prog[chave].get("status") != "ok":
            continue
        pred_set = set(prog[chave].get("doencas_previstas", []))
        n += 1
        exatos += pred_set == gt_set
        for c in base.CLASSES:
            y_true[c].append(int(c in gt_set))
            y_pred[c].append(int(c in pred_set))
    matrizes = {c: confusion_matrix(y_true[c], y_pred[c], labels=[0, 1]) for c in base.CLASSES}
    return n, exatos / n, matrizes


def tikz(sid: str, metodo: str, nivel: int, n: int, em: float, matrizes: dict) -> str:
    L = []
    largura_total = LABEL_W + 4 * TILE_W + 3 * GAP_X
    L.append(f"% Gerado por experiments/grid_search/gera_matrizes_confusao_tikz.py -- não editar à mão")
    L.append(r"\begin{tikzpicture}[x=1cm, y=1cm, font=\footnotesize]")
    # Legenda (quadro arredondado, como no OA-RAG)
    L.append(
        rf"\node[anchor=north, draw=black!40, line width=0.4pt, rounded corners=2pt, inner xsep=4pt, inner ysep=2.5pt, font=\scriptsize] at ({largura_total / 2:.3f},1.45) "
        rf"{{\textbf{{{sid}}} (\textit{{{metodo}}}, nível {nivel}) \quad $N={n}$ \quad correspondência exata: {br(100 * em)}\%"
        rf"\qquad proporção na classe real: 0\%\,"
        rf"\tikz[baseline=-0.6ex]{{\shade[left color=white, right color={COR}, draw=black!40, line width=0.3pt] (0,-0.09) rectangle (1.2,0.09);}}\,100\%}};"
    )
    for k, c in enumerate(base.CLASSES):
        col, lin = k % 4, k // 4
        x0 = LABEL_W + col * (TILE_W + GAP_X)
        y0 = -lin * (2 * CELL_H + GAP_Y)
        tn, fp, fn, tp = matrizes[c].ravel()
        p = tp / (tp + fp) if (tp + fp) else 0.0
        r = tp / (tp + fn) if (tp + fn) else 0.0
        L.append(rf"\node[anchor=base, font=\footnotesize\bfseries, inner sep=0pt] at ({x0 + TILE_W / 2:.3f},{y0 + 0.42:.3f}) {{{NOMES[c]}}};")
        L.append(rf"\node[anchor=base, font=\scriptsize, text=black!60, inner sep=0pt] at ({x0 + TILE_W / 2:.3f},{y0 + 0.10:.3f}) {{P = {br(p, 2)} \textperiodcentered\ R = {br(r, 2)}}};")
        celulas = [  # (linha, coluna, contagem, total da linha real)
            (0, 0, tn, tn + fp), (0, 1, fp, tn + fp),
            (1, 0, fn, fn + tp), (1, 1, tp, fn + tp),
        ]
        for i, j, v, tot in celulas:
            taxa = v / tot if tot else 0.0
            xa, ya = x0 + j * CELL_W, y0 - i * CELL_H
            intens = round(100 * taxa)
            texto = "white" if taxa > 0.55 else "black"
            L.append(rf"\path[fill={COR}!{intens}!white, draw=white, line width=0.8pt] ({xa:.3f},{ya:.3f}) rectangle ({xa + CELL_W:.3f},{ya - CELL_H:.3f});")
            L.append(
                rf"\node[align=center, inner sep=0pt, text={texto}, font=\footnotesize] at ({xa + CELL_W / 2:.3f},{ya - CELL_H / 2:.3f}) "
                rf"{{\textbf{{{v}}}\\[1pt]{{\scriptsize {br(100 * taxa)}\%}}}};"
            )
        L.append(rf"\draw[black!40, line width=0.4pt] ({x0:.3f},{y0:.3f}) rectangle ({x0 + TILE_W:.3f},{y0 - 2 * CELL_H:.3f});")
        # rótulos das colunas (previsto) sob cada matriz
        for j, rot in enumerate(("não", "sim")):
            L.append(rf"\node[anchor=north, font=\scriptsize, text=black!65, inner sep=1.5pt] at ({x0 + (j + 0.5) * CELL_W:.3f},{y0 - 2 * CELL_H:.3f}) {{{rot}}};")
        L.append(rf"\node[anchor=north, font=\scriptsize\itshape, text=black!50, inner sep=0pt] at ({x0 + TILE_W / 2:.3f},{y0 - 2 * CELL_H - 0.36:.3f}) {{previsto}};")
        # rótulos das linhas (real) só na primeira coluna
        if col == 0:
            for i, rot in enumerate(("não", "sim")):
                L.append(rf"\node[anchor=east, font=\scriptsize, text=black!65, inner sep=2pt] at ({x0:.3f},{y0 - (i + 0.5) * CELL_H:.3f}) {{{rot}}};")
            L.append(rf"\node[rotate=90, font=\scriptsize\itshape, text=black!50, inner sep=0pt] at ({x0 - 0.78:.3f},{y0 - CELL_H:.3f}) {{real}};")
    L.append(r"\end{tikzpicture}")
    return "\n".join(L) + "\n"


def main():
    saida = Path(sys.argv[1]) if len(sys.argv) > 1 else SAIDA_PADRAO
    saida.mkdir(parents=True, exist_ok=True)
    gt = base.carrega_ground_truth()
    for sid, metodo, nivel, arquivo in base.SISTEMAS:
        if metodo != "drift":
            continue
        n, em, matrizes = coleta(sid, arquivo, gt)
        destino = saida / f"matriz_confusao_{sid}.tex"
        destino.write_text(tikz(sid, metodo, nivel, n, em, matrizes), encoding="utf-8")
        print(f"✔ {sid}: N={n}, exact-match={em:.3f} -> {destino}")


if __name__ == "__main__":
    main()
