"""Paleta e acabamento visual das figuras matplotlib da tese.

As cores são as mesmas de `ufal-tesis/tesis/estilo-visual.tex`, adaptadas do
código-fonte de OA-RAG (arXiv:2610.36335), para que as figuras geradas em
Python e as desenhadas em TikZ compartilhem a mesma identidade visual.
"""

import matplotlib as mpl

AZUL = "#2A78D6"
VERDE = "#1BAF7A"
LARANJA = "#EB6834"
AMBAR = "#EDA100"
ROXO = "#4A3AA7"
VERMELHO = "#E34948"
TEAL = "#2A9D8F"
ROSA = "#E87BA4"
CINZA = "#9B9A94"
NEUTRO = "#DDDCD5"

MODO = {"basic": AZUL, "local": VERDE, "global": ROXO, "drift": LARANJA}

# Sequência categórica (ex.: comunidades de um grafo), na ordem do artigo
CATEGORICA = [AZUL, LARANJA, VERDE, AMBAR, ROXO, VERMELHO, TEAL, ROSA, CINZA]


def aplica_estilo() -> None:
    """Acabamento dos gráficos do OA-RAG: sem molduras superior/direita,
    grade suave, eixos em cinza e legenda com moldura cinza arredondada."""
    mpl.rcParams.update({
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#8C8C8C",
        "axes.linewidth": 0.6,
        "axes.grid": True,
        "grid.color": "#E6E6E6",
        "grid.linewidth": 0.5,
        "axes.axisbelow": True,
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.color": "#555555",
        "ytick.color": "#555555",
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.frameon": True,
        "legend.edgecolor": "#999999",
        "legend.fancybox": True,
        "legend.fontsize": 9,
        "font.family": "serif",
    })
