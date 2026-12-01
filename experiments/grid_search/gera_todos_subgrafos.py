"""Gera o subgrafo de entidades/relações pra CADA um dos 537 prontuários
usados no experimento -- uma imagem por paciente -- mais:
  1) uma imagem comparando os N maiores grafos (mais entidades/relações);
  2) .txt com o texto de algumas comunidades (as mais citadas na amostra);
  3) análises visuais agregadas (distribuição de tamanho, densidade etc).

Carrega os parquets do índice UMA VEZ (3-4s) e reusa pra todos os 537
pacientes, em vez de recarregar a cada chamada (como o script anterior,
plota_subgrafo_paciente.py, fazia por paciente individual).

Uso:
    uv run --no-sync python3 experiments/grid_search/gera_todos_subgrafos.py
"""

import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

import paleta_tese as paleta

_REPO_ROOT = Path(__file__).resolve().parents[2]
INDICE_DIR = _REPO_ROOT / "experimentos" / "local copy" / "output"
RESULTADOS_DIR = _REPO_ROOT / "tcc-results-01"
SAIDA_GRAFOS = RESULTADOS_DIR / "grafos_por_prontuario"
SAIDA_COMUNIDADES_TXT = RESULTADOS_DIR / "comunidades_texto"
NIVEL_COMUNIDADE = 1
N_MAIORES_PARA_COMPARAR = 6


def carrega_ids_prontuarios() -> list[str]:
    with open(_REPO_ROOT / "progresso" / "ground_truth_segunda_opiniao.csv", encoding="utf-8-sig") as f:
        return [row["prontuario_id"].strip() for row in csv.DictReader(f)]


def monta_grafo_paciente(pid: str, tu: pd.DataFrame, entities: pd.DataFrame,
                          ent_para_comunidade: dict, rel: pd.DataFrame) -> nx.Graph | None:
    tu_paciente = tu[tu["text"].str.contains(pid, na=False, regex=False)]
    if tu_paciente.empty:
        return None

    entity_ids = set()
    for ids in tu_paciente["entity_ids"]:
        if ids is not None:
            entity_ids.update(ids)
    if not entity_ids:
        return None

    ents = entities[entities["id"].isin(entity_ids)]
    ents_titulos = set(ents["title"])
    rel_sub = rel[rel["source"].isin(ents_titulos) & rel["target"].isin(ents_titulos)]

    G = nx.Graph()
    for _, e in ents.iterrows():
        G.add_node(e["title"], comunidade=ent_para_comunidade.get(e["id"]), tipo=e["type"])
    for _, r in rel_sub.iterrows():
        G.add_edge(r["source"], r["target"], weight=r.get("weight", 1))
    G.remove_nodes_from(list(nx.isolates(G)))
    return G


def desenha_grafo(G: nx.Graph, titulo: str, ax=None, com_legenda=True):
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(10, 8))

    contagem = pd.Series([d["comunidade"] for _, d in G.nodes(data=True)]).value_counts()
    destacadas = contagem[contagem >= 2].index.tolist()
    cats = paleta.CATEGORICA
    cor_por_comunidade = {c: cats[i % len(cats)] for i, c in enumerate(destacadas)}
    cores = [cor_por_comunidade.get(G.nodes[n]["comunidade"], paleta.NEUTRO) for n in G.nodes()]
    tamanhos = [500 if G.nodes[n]["comunidade"] in destacadas else 220 for n in G.nodes()]

    pos = nx.spring_layout(G, k=1.6, seed=7, iterations=60)
    nx.draw_networkx_edges(G, pos, ax=ax, alpha=0.4, edge_color=paleta.CINZA, width=0.6)
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=cores, node_size=tamanhos,
                            edgecolors="#666666", linewidths=0.4)

    labels = {n: n for n in G.nodes() if G.nodes[n]["comunidade"] in destacadas}
    nx.draw_networkx_labels(G, pos, labels=labels, ax=ax, font_size=6, font_weight="bold")

    ax.set_title(titulo, fontsize=10, fontweight="bold")
    ax.axis("off")
    if standalone:
        plt.tight_layout()
        return fig
    return None


def gera_imagens_individuais(ids: list[str], tu, entities, ent_para_comunidade, rel) -> pd.DataFrame:
    SAIDA_GRAFOS.mkdir(parents=True, exist_ok=True)
    stats = []
    for i, pid in enumerate(ids, 1):
        G = monta_grafo_paciente(pid, tu, entities, ent_para_comunidade, rel)
        if G is None or G.number_of_nodes() == 0:
            stats.append({"prontuario_id": pid, "n_nos": 0, "n_arestas": 0, "n_comunidades": 0})
            continue

        n_comunidades = len({d["comunidade"] for _, d in G.nodes(data=True) if d["comunidade"] is not None})
        stats.append({
            "prontuario_id": pid, "n_nos": G.number_of_nodes(),
            "n_arestas": G.number_of_edges(), "n_comunidades": n_comunidades,
        })

        fig, ax = plt.subplots(figsize=(10, 8))
        desenha_grafo(G, f"Prontuário {pid} — {G.number_of_nodes()} entidades, {G.number_of_edges()} relações", ax=ax)
        fig.savefig(SAIDA_GRAFOS / f"{pid}.png", dpi=100, bbox_inches="tight")
        plt.close(fig)

        if i % 25 == 0:
            print(f"  [{i}/{len(ids)}] processados...", flush=True)

    return pd.DataFrame(stats)


N_COMUNIDADES_COLORIDAS = 6
# Pseudônimos dos pacientes na tese: A-D já são usados no Capítulo 5; os seis
# maiores grafos recebem E-J, na ordem de tamanho. Nenhum número de prontuário
# nem rótulo de entidade (que pode conter nome de pessoa) vai para a figura.
PSEUDONIMOS_MAIORES = "EFGHIJ"


def layout_por_comunidade(G: nx.Graph) -> tuple[dict, dict]:
    """Posiciona cada comunidade como um aglomerado circular, sem sobreposição.

    As comunidades são ordenadas por tamanho e colocadas, gulosamente, no
    primeiro ponto livre de uma espiral de Vogel (a maior fica no centro); os
    nós de cada comunidade são distribuídos dentro do seu círculo por um
    spring layout local. Devolve (posições dos nós, {comunidade: (centro, raio)}).
    """
    import math

    grupos: dict = {}
    for n, d in G.nodes(data=True):
        chave = d["comunidade"] if d["comunidade"] is not None else f"_sem_{n}"
        grupos.setdefault(chave, []).append(n)
    ordem = sorted(grupos, key=lambda c: -len(grupos[c]))

    raio = {c: 0.06 * math.sqrt(len(grupos[c])) for c in ordem}
    colocados: list[tuple[float, float, float]] = []
    centros = {}
    angulo_ouro = math.pi * (3 - math.sqrt(5))
    for c in ordem:
        r = raio[c]
        k = 0
        while True:
            dist, ang = 0.035 * math.sqrt(k), k * angulo_ouro
            x, y = dist * math.cos(ang), dist * math.sin(ang)
            if all(math.hypot(x - cx, y - cy) >= r + cr + 0.02 for cx, cy, cr in colocados):
                break
            k += 1
        colocados.append((x, y, r))
        centros[c] = ((x, y), r)

    pos = {}
    for c in ordem:
        (x, y), r = centros[c]
        nos = grupos[c]
        if len(nos) == 1:
            pos[nos[0]] = (x, y)
            continue
        local = nx.spring_layout(G.subgraph(nos), seed=7, scale=r * 0.62, center=(x, y))
        pos.update(local)
    return pos, {c: centros[c] for c in ordem if len(grupos[c]) > 1}


def desenha_grafo_por_comunidade(G: nx.Graph, titulo: str, ax) -> None:
    contagem = pd.Series([d["comunidade"] for _, d in G.nodes(data=True)]).dropna().value_counts()
    maiores = contagem.head(N_COMUNIDADES_COLORIDAS).index.tolist()
    cores_cat = [paleta.AZUL, paleta.LARANJA, paleta.VERDE, paleta.AMBAR, paleta.ROXO, paleta.VERMELHO]
    cor_comunidade = {c: cores_cat[i] for i, c in enumerate(maiores)}

    pos, circulos = layout_por_comunidade(G)
    for c, ((x, y), r) in circulos.items():
        cor = cor_comunidade.get(c, paleta.CINZA)
        ax.add_patch(plt.Circle((x, y), r, facecolor=cor, alpha=0.08 if c in cor_comunidade else 0.05,
                                edgecolor=cor, linewidth=0.5))

    intra = [(u, v) for u, v in G.edges() if G.nodes[u]["comunidade"] == G.nodes[v]["comunidade"]]
    inter = [(u, v) for u, v in G.edges() if G.nodes[u]["comunidade"] != G.nodes[v]["comunidade"]]
    nx.draw_networkx_edges(G, pos, edgelist=inter, ax=ax, alpha=0.10, edge_color=paleta.CINZA, width=0.3)
    nx.draw_networkx_edges(G, pos, edgelist=intra, ax=ax, alpha=0.45, edge_color="#666666", width=0.4)

    cores = [cor_comunidade.get(G.nodes[n]["comunidade"], paleta.NEUTRO) for n in G.nodes()]
    bordas = ["#555555" if G.nodes[n]["comunidade"] in cor_comunidade else paleta.CINZA for n in G.nodes()]
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=cores, edgecolors=bordas, linewidths=0.3, node_size=22)

    ax.set_title(titulo, fontsize=14)
    ax.set_aspect("equal")
    ax.axis("off")


TEXTOS_FIGURA = {
    "pt": {"paciente": "Paciente", "ent": "entidades", "rel": "relações", "com": "comunidades",
           "sep": ".", "leg": ["{n} maiores comunidades do paciente (uma cor cada)", "demais comunidades de nível 1",
                               "relação dentro da comunidade", "relação entre comunidades"]},
    "en": {"paciente": "Patient", "ent": "entities", "rel": "relations", "com": "communities",
           "sep": ",", "leg": ["patient's {n} largest communities (one colour each)", "other level-1 communities",
                               "relation within a community", "relation between communities"]},
}


def gera_comparacao_maiores(ids_maiores: list[str], tu, entities, ent_para_comunidade, rel,
                            saida_extra: Path | None = None, idioma: str = "pt", slide: bool = False):
    """slide=True: variante para slide 16:9 (títulos em duas linhas, legenda à direita)."""
    t = TEXTOS_FIGURA[idioma]
    n = len(ids_maiores)
    cols = 3
    rows = -(-n // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, (4.0 if slide else 4.4) * rows))
    axes = list(axes.flat) if n > 1 else [axes]

    for ax, pid, rotulo in zip(axes, ids_maiores, PSEUDONIMOS_MAIORES):
        G = monta_grafo_paciente(pid, tu, entities, ent_para_comunidade, rel)
        n_com = len({d["comunidade"] for _, d in G.nodes(data=True) if d["comunidade"] is not None})
        fmt = lambda v: f"{v:,}".replace(",", t["sep"])
        if slide:
            titulo = (f"{t['paciente']} {rotulo}: {n_com} {t['com']}\n"
                      f"{fmt(G.number_of_nodes())} {t['ent']}, {fmt(G.number_of_edges())} {t['rel']}")
        else:
            titulo = (f"{t['paciente']} {rotulo}\n{fmt(G.number_of_nodes())} {t['ent']}, "
                      f"{fmt(G.number_of_edges())} {t['rel']}\n{n_com} {t['com']}")
        desenha_grafo_por_comunidade(G, titulo, ax)

    for ax in axes[n:]:
        ax.axis("off")

    from matplotlib.lines import Line2D
    legenda = [
        Line2D([], [], marker="o", linestyle="", markersize=10, markerfacecolor=paleta.AZUL,
               markeredgecolor="#555555", label=t["leg"][0].format(n=N_COMUNIDADES_COLORIDAS)),
        Line2D([], [], marker="o", linestyle="", markersize=10, markerfacecolor=paleta.NEUTRO,
               markeredgecolor=paleta.CINZA, label=t["leg"][1]),
        Line2D([], [], color="#666666", linewidth=0.8, label=t["leg"][2]),
        Line2D([], [], color=paleta.CINZA, alpha=0.5, linewidth=0.8, label=t["leg"][3]),
    ]
    if slide and rows == 1:
        fig.legend(handles=legenda, loc="lower center", ncol=2, frameon=False, fontsize=14,
                   bbox_to_anchor=(0.5, -0.04))
        plt.tight_layout(rect=(0, 0.08, 1, 1), w_pad=0.4)
    elif slide:
        plt.tight_layout(h_pad=0.4, w_pad=0.2)
        fig.legend(handles=legenda, loc="center left", ncol=1, frameon=False, fontsize=14,
                   bbox_to_anchor=(1.0, 0.5), labelspacing=1.1)
    else:
        fig.legend(handles=legenda, loc="lower center", ncol=2, frameon=False, fontsize=14,
                   bbox_to_anchor=(0.5, -0.02))
        plt.tight_layout(rect=(0, 0.035, 1, 1))
    # a figura da tese (6 grafos, pt) também vai para tcc-results-01; as variantes de slide/inglês, só para o destino pedido
    destinos = ([RESULTADOS_DIR / "comparacao_maiores_grafos.png"] if idioma == "pt" and not slide else []) + ([saida_extra] if saida_extra else [])
    for saida in destinos:
        fig.savefig(saida, dpi=200, bbox_inches="tight")
        print(f"✔ Comparação dos maiores grafos: {saida}")
    plt.close(fig)


def exporta_comunidades_txt(comunidades_alvo: list[int], reports: pd.DataFrame):
    SAIDA_COMUNIDADES_TXT.mkdir(parents=True, exist_ok=True)
    for comm_id in comunidades_alvo:
        r = reports[(reports["community"] == comm_id) & (reports["level"] == NIVEL_COMUNIDADE)]
        if r.empty:
            continue
        row = r.iloc[0]
        texto = (
            f"COMUNIDADE {comm_id} (nível {NIVEL_COMUNIDADE})\n"
            f"Título: {row['title']}\n\n"
            f"RESUMO:\n{row['summary']}\n\n"
            f"CONTEÚDO COMPLETO:\n{row['full_content']}\n"
        )
        (SAIDA_COMUNIDADES_TXT / f"comunidade_{comm_id}.txt").write_text(texto, encoding="utf-8")
    print(f"✔ {len(comunidades_alvo)} comunidades exportadas em: {SAIDA_COMUNIDADES_TXT}")


def gera_analises_visuais(stats: pd.DataFrame):
    validos = stats[stats["n_nos"] > 0]

    paleta.aplica_estilo()
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    axes[0, 0].hist(validos["n_nos"], bins=30, color=paleta.AZUL, edgecolor="white", linewidth=0.6)
    axes[0, 0].set_title("Distribuição: nº de entidades por prontuário")
    axes[0, 0].set_xlabel("Entidades")
    axes[0, 0].set_ylabel("Nº de prontuários")

    axes[0, 1].hist(validos["n_arestas"], bins=30, color=paleta.LARANJA, edgecolor="white", linewidth=0.6)
    axes[0, 1].set_title("Distribuição: nº de relações por prontuário")
    axes[0, 1].set_xlabel("Relações")
    axes[0, 1].set_ylabel("Nº de prontuários")

    axes[1, 0].scatter(validos["n_nos"], validos["n_arestas"], alpha=0.45, color=paleta.VERDE, edgecolors="none")
    axes[1, 0].set_title("Entidades vs. Relações (densidade do subgrafo)")
    axes[1, 0].set_xlabel("Entidades")
    axes[1, 0].set_ylabel("Relações")

    axes[1, 1].hist(validos["n_comunidades"], bins=range(0, int(validos["n_comunidades"].max()) + 2),
                     color=paleta.ROXO, edgecolor="white", linewidth=0.6)
    axes[1, 1].set_title("Distribuição: nº de comunidades distintas tocadas por prontuário")
    axes[1, 1].set_xlabel("Comunidades distintas (nível 1)")
    axes[1, 1].set_ylabel("Nº de prontuários")

    plt.tight_layout()
    saida = RESULTADOS_DIR / "analise_estrutural_subgrafos.png"
    fig.savefig(saida, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"✔ Análise estrutural: {saida}")

    print("\n--- resumo estatístico ---")
    print(validos[["n_nos", "n_arestas", "n_comunidades"]].describe())
    print(f"\nPacientes sem nenhum dado no índice: {(stats['n_nos'] == 0).sum()} de {len(stats)}")


def main():
    so_figuras_tese = "--so-figuras-tese" in sys.argv
    ids = carrega_ids_prontuarios()
    print(f"Total de prontuários: {len(ids)}")

    print("Carregando índice...")
    tu = pd.read_parquet(INDICE_DIR / "text_units.parquet")
    entities = pd.read_parquet(INDICE_DIR / "entities.parquet")
    communities = pd.read_parquet(INDICE_DIR / "communities.parquet")
    rel = pd.read_parquet(INDICE_DIR / "relationships.parquet")
    reports = pd.read_parquet(INDICE_DIR / "community_reports.parquet")

    comms_nivel = communities[communities["level"] == NIVEL_COMUNIDADE]
    ent_para_comunidade = {}
    for _, c in comms_nivel.iterrows():
        ids_comunidade = c["entity_ids"]
        if ids_comunidade is None:
            continue
        for eid in ids_comunidade:
            ent_para_comunidade[eid] = c["community"]
    print(f"{len(ent_para_comunidade)} entidades mapeadas pra comunidade (nível {NIVEL_COMUNIDADE})\n")

    if so_figuras_tese:
        # reaproveita as estatísticas da última execução completa, sem redesenhar os 537 grafos
        stats = pd.read_csv(RESULTADOS_DIR / "stats_subgrafos_por_prontuario.csv", dtype={"prontuario_id": str})
    else:
        print("=== Gerando imagem individual por prontuário ===")
        stats = gera_imagens_individuais(ids, tu, entities, ent_para_comunidade, rel)
        stats.to_csv(RESULTADOS_DIR / "stats_subgrafos_por_prontuario.csv", index=False)
        print(f"✔ {len(ids)} imagens em: {SAIDA_GRAFOS}\n")

    print("=== Comparando os maiores grafos ===")
    maiores = stats.sort_values("n_nos", ascending=False).head(N_MAIORES_PARA_COMPARAR)
    saida_tese = None
    if "--saida-tese" in sys.argv:
        saida_tese = Path(sys.argv[sys.argv.index("--saida-tese") + 1])
    idioma = "en" if "--ingles" in sys.argv else "pt"
    ids_maiores = maiores["prontuario_id"].tolist()
    if "--n" in sys.argv:  # p.ex. --n 3 na versão da apresentação: os n maiores, com os mesmos pseudônimos
        ids_maiores = ids_maiores[: int(sys.argv[sys.argv.index("--n") + 1])]
    gera_comparacao_maiores(ids_maiores, tu, entities, ent_para_comunidade, rel,
                            saida_extra=saida_tese, idioma=idioma, slide="--slide" in sys.argv)
    if "--so-comparacao" in sys.argv:
        return

    if not so_figuras_tese:
        print("\n=== Exportando texto de comunidades ===")
        comunidades_mais_citadas = pd.Series(list(ent_para_comunidade.values())).value_counts().head(10).index.tolist()
        exporta_comunidades_txt(comunidades_mais_citadas, reports)

    print("\n=== Análises visuais agregadas ===")
    gera_analises_visuais(stats)


if __name__ == "__main__":
    main()
