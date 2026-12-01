"""Gera em pgfplots/TikZ as figuras do capítulo de resultados da tese que
antes eram imagens do matplotlib, com a paleta e as fontes do documento:

  - analise_estrutural_subgrafos.tex: histogramas de entidades, relações e
    comunidades por prontuário e dispersão entidades x relações
    (a partir de tcc-results-01/stats_subgrafos_por_prontuario.csv);
  - acertos_erros_drift.tex: boxplot do tamanho do texto dos pares
    (prontuário, doença) acertados e errados pelo drift (S7/S8);
  - subgrafo_paciente_<ROTULO>.tex: subgrafo de entidades de um paciente,
    com leiaute de Kamada-Kawai (determinístico).

O número do prontuário do subgrafo é passado só na linha de comando e não
aparece na saída, que usa o rótulo pseudonimizado (ex.: "A").

Uso:
    uv run --no-sync python3 experiments/grid_search/gera_figuras_tikz_tese.py \\
        --saida ufal-tesis/tesis/Cap05/figuras \\
        --paciente <PRONTUARIO_ID> --rotulo A --comunidades 457 460
"""

import argparse
import csv
import sys
from pathlib import Path

import networkx as nx
import numpy as np

_AQUI = Path(__file__).resolve().parent
_REPO_ROOT = _AQUI.parents[1]
for _p in (_AQUI, _REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

STATS_CSV = _REPO_ROOT / "tcc-results-01" / "stats_subgrafos_por_prontuario.csv"

# cores da paleta da tese (estilo-visual.tex), na ordem da paleta categórica
CORES_COMUNIDADE = ["vAzul", "vLaranja", "vVerde", "vRoxo", "vAmbar", "vTeal"]

_CAB = "% Gerado por experiments/grid_search/gera_figuras_tikz_tese.py -- não editar à mão\n"


def _num(x: float) -> str:
    return f"{x:.4g}"


def _escapa(texto: str) -> str:
    trocas = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
              "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\^{}"}
    return "".join(trocas.get(c, c) for c in texto)


# --------------------------------------------------------------------------
# 1. Análise estrutural dos subgrafos
# --------------------------------------------------------------------------
def _barras(valores, bins) -> str:
    contagens, bordas = np.histogram(valores, bins=bins)
    pts = " ".join(f"({_num(b)},{c})" for b, c in zip(bordas[:-1], contagens))
    return pts + f" ({_num(bordas[-1])},0)"


def figura_estrutural(saida: Path) -> None:
    with open(STATS_CSV, encoding="utf-8") as f:
        linhas = [r for r in csv.DictReader(f) if int(r["n_nos"]) > 0]
    nos = np.array([int(r["n_nos"]) for r in linhas])
    arestas = np.array([int(r["n_arestas"]) for r in linhas])
    comunidades = np.array([int(r["n_comunidades"]) for r in linhas])
    r = np.corrcoef(nos, arestas)[0, 1]

    hist = ("ybar interval, fill opacity=1, draw=white, line width=0.3pt")
    disp = " ".join(f"({n},{a})" for n, a in zip(nos, arestas))
    tex = _CAB + r"""\begin{tikzpicture}
\begin{groupplot}[
  group style={group size=2 by 2, horizontal sep=1.6cm, vertical sep=1.9cm},
  width=0.5\textwidth, height=5.2cm,
  tick label style={font=\scriptsize}, label style={font=\footnotesize},
  title style={font=\footnotesize\bfseries, yshift=-1mm},
  axis lines=left, axis line style={black!45}, tick style={black!45},
  ymajorgrids, grid style={black!10}, ymin=0,
  /pgf/number format/use comma, /pgf/number format/1000 sep={.},
]
\nextgroupplot[title={Entidades por prontuário}, xlabel={Entidades}, ylabel={Prontuários}]
\addplot[""" + hist + r""", fill=vAzul] coordinates {""" + _barras(nos, 30) + r"""};
\nextgroupplot[title={Relações por prontuário}, xlabel={Relações}, ylabel={Prontuários}]
\addplot[""" + hist + r""", fill=vLaranja] coordinates {""" + _barras(arestas, 30) + r"""};
\nextgroupplot[title={Entidades $\times$ relações}, xlabel={Entidades}, ylabel={Relações}, xmin=0]
\addplot[only marks, mark=*, mark size=1.1pt, color=vVerde, fill opacity=0.45, draw opacity=0] coordinates {""" + disp + r"""};
\node[anchor=north west, font=\scriptsize, fill=white, inner sep=2pt] at (rel axis cs:0.03,0.97) {$r = """ + f"{r:.3f}".replace(".", "{,}") + r"""$};
\nextgroupplot[title={Comunidades distintas por prontuário}, xlabel={Comunidades distintas (nível 1)}, ylabel={Prontuários}]
\addplot[""" + hist + r""", fill=vRoxo] coordinates {""" + _barras(comunidades, np.arange(0, comunidades.max() + 2)) + r"""};
\end{groupplot}
\end{tikzpicture}
"""
    (saida / "analise_estrutural_subgrafos.tex").write_text(tex, encoding="utf-8")
    print(f"✔ analise_estrutural_subgrafos.tex ({len(linhas)} prontuários, r = {r:.3f})")


# --------------------------------------------------------------------------
# 2. Acertos e erros do drift por tamanho do texto (boxplot)
# --------------------------------------------------------------------------
def figura_acertos_erros(saida: Path) -> None:
    from plota_acertos_erros_drift import coleta_tamanhos

    acertos, erros = coleta_tamanhos()
    grupos = [("Acerto", np.array(acertos), "vAzul"), ("Erro", np.array(erros), "vLaranja")]
    caixas, notas = [], []
    for i, (nome, dados, cor) in enumerate(grupos, start=1):
        p5, q1, med, q3, p95 = np.percentile(dados, [5, 25, 50, 75, 95])
        caixas.append(
            rf"\addplot[boxplot prepared={{lower whisker={p5:.0f}, lower quartile={q1:.0f}, "
            rf"median={med:.0f}, upper quartile={q3:.0f}, upper whisker={p95:.0f}, draw position={i}}}, "
            rf"fill={cor}!35, draw={cor}!80!black, line width=0.6pt] coordinates {{}};"
        )
        n_fmt = f"{len(dados):,}".replace(",", ".")
        med_fmt = f"{med:,.0f}".replace(",", ".")
        notas.append(rf"\node[anchor=west, font=\scriptsize, text=black!70] at (axis cs:{p95 * 1.15:.0f},{i}) "
                     rf"{{$n = {n_fmt}$; mediana: {med_fmt} caracteres}};")
        print(f"  {nome}: n={len(dados)}, mediana={med:.0f}, Q1={q1:.0f}, Q3={q3:.0f}, P5={p5:.0f}, P95={p95:.0f}")

    tex = _CAB + r"""\begin{tikzpicture}
\begin{axis}[
  width=0.78\textwidth, height=4.6cm, clip=false,
  xmode=log, log basis x=10, xmin=50, xmax=4e5,
  ytick={1,2}, yticklabels={Acerto, Erro}, ymin=0.4, ymax=2.6,
  xlabel={Tamanho do texto do prontuário (caracteres, escala logarítmica)},
  tick label style={font=\scriptsize}, label style={font=\footnotesize},
  axis lines=left, axis line style={black!45}, tick style={black!45},
  xmajorgrids, grid style={black!10},
  log ticks with fixed point, /pgf/number format/use comma, /pgf/number format/1000 sep={.},
]
""" + "\n".join(caixas) + "\n" + "\n".join(notas) + r"""
\end{axis}
\end{tikzpicture}
"""
    (saida / "acertos_erros_drift.tex").write_text(tex, encoding="utf-8")
    print("✔ acertos_erros_drift.tex")


# --------------------------------------------------------------------------
# 3. Subgrafo de um paciente (TikZ, mesmo leiaute do matplotlib)
# --------------------------------------------------------------------------
def figura_subgrafo(saida: Path, pid: str, rotulo: str, comunidades: list[int]) -> None:
    from plota_subgrafo_paciente import NIVEL_COMUNIDADE, monta_subgrafo

    resultado = monta_subgrafo(pid, comunidades)
    if resultado is None:
        raise SystemExit("paciente não encontrado no índice")
    G, destacadas, contagem = resultado
    pos = nx.kamada_kawai_layout(G)   # distribui os nós de forma mais uniforme que o spring_layout

    xs = np.array([p[0] for p in pos.values()]); ys = np.array([p[1] for p in pos.values()])
    larg, alt = 14.0, 9.5
    def coord(n):
        x, y = pos[n]
        return ((x - xs.min()) / (xs.max() - xs.min()) * larg, (y - ys.min()) / (ys.max() - ys.min()) * alt)

    cor = {c: CORES_COMUNIDADE[i % len(CORES_COMUNIDADE)] for i, c in enumerate(destacadas)}
    ids = {n: f"n{i}" for i, n in enumerate(G.nodes())}
    linhas = [_CAB + r"\begin{tikzpicture}[x=1cm, y=1cm]"]
    for u, v in G.edges():
        linhas.append(rf"\draw[black!22, line width=0.35pt] ({coord(u)[0]:.2f},{coord(u)[1]:.2f}) -- ({coord(v)[0]:.2f},{coord(v)[1]:.2f});")
    for n in G.nodes():
        x, y = coord(n)
        c = G.nodes[n]["comunidade"]
        if c in cor:
            linhas.append(rf"\node[circle, minimum size=5mm, inner sep=0pt, fill={cor[c]}, draw={cor[c]}!70!black, line width=0.5pt] ({ids[n]}) at ({x:.2f},{y:.2f}) {{}};")
            linhas.append(rf"\node[font=\sffamily\scriptsize\bfseries, fill=white, fill opacity=0.8, text opacity=1, inner sep=1pt, anchor=south] at ({x:.2f},{y + 0.27:.2f}) {{{_escapa(n)}}};")
        else:
            linhas.append(rf"\node[circle, minimum size=3mm, inner sep=0pt, fill=vNeutro, draw=black!45, line width=0.4pt] ({ids[n]}) at ({x:.2f},{y:.2f}) {{}};")
            linhas.append(rf"\node[font=\sffamily\fontsize{{5.5}}{{6.5}}\selectfont, text=black!70, fill=white, fill opacity=0.75, text opacity=1, inner sep=0.6pt, anchor=south] at ({x:.2f},{y + 0.17:.2f}) {{{_escapa(n)}}};")
    legenda = r"\hspace{10pt}".join(rf"\chip{{{cor[c]}}}Comunidade {c} (nível {NIVEL_COMUNIDADE}, {contagem[c]} entidades)" for c in destacadas)
    legenda += r"\hspace{10pt}\chip{vNeutro}Vizinhos diretos (outras comunidades)"
    linhas.append(rf"\node[anchor=north, font=\scriptsize, draw=black!40, line width=0.4pt, rounded corners=2pt, inner sep=3pt] at ({larg / 2:.2f},-0.5) {{{legenda}}};")
    linhas.append(r"\end{tikzpicture}")
    nome = f"subgrafo_paciente_{rotulo}.tex"
    (saida / nome).write_text("\n".join(linhas) + "\n", encoding="utf-8")
    print(f"✔ {nome} ({G.number_of_nodes()} nós, {G.number_of_edges()} arestas)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--saida", required=True, type=Path)
    ap.add_argument("--paciente", help="pseudônimo PRONT-NNN ou número do prontuário (não é gravado na saída)")
    ap.add_argument("--rotulo", default="A", help="pseudônimo usado no nome do arquivo")
    ap.add_argument("--comunidades", nargs="*", type=int, default=None)
    args = ap.parse_args()
    args.saida.mkdir(parents=True, exist_ok=True)
    figura_estrutural(args.saida)
    figura_acertos_erros(args.saida)
    if args.paciente:
        from src.core.dataset.pseudonimos import resolve
        figura_subgrafo(args.saida, resolve(args.paciente), args.rotulo, args.comunidades)


if __name__ == "__main__":
    main()
