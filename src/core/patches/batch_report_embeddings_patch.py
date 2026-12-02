"""Hotfix de performance (2026-10-19): `read_indexer_report_embeddings`, usada
pelo `drift_search` pra carregar o embedding de CADA resumo de comunidade
antes de montar o contexto do primer, faz UMA consulta ao vector store POR
comunidade, em loop (`graphrag/query/indexer_adapters.py`):

    for report in community_reports:
        report.full_content_embedding = embeddings_store.search_by_id(report.id).vector

Com ~500 comunidades no nível 1, isso é ~500 round-trips sequenciais ao
LanceDB. Isolado (ver testes de 2026-10-19), cada `search_by_id` não é caro
por si só, mas a soma de ~500 chamadas sequenciais num disco montado via
WSL (/mnt/c/...) é o gargalo real por trás dos travamentos do `drift` que
pareciam raciocínio do modelo -- confirmado como a última causa restante
depois dos fixes de `reasoning_effort_patch.py` e `graphrag_json_patch.py`
(ambos desse mesmo diagnóstico).

Este hotfix substitui o loop por UMA consulta em lote, usando o filtro
`id IN (...)` que o próprio `LanceDBVectorStore.filter_by_id` já constrói,
lendo todos os embeddings necessários de uma vez. Cai para o comportamento
original (loop) se o vector store não for um `LanceDBVectorStore` (ex.:
Azure AI Search, CosmosDB), já que o filtro em lote é específico da API do
LanceDB.
"""

import json

import graphrag.api.query as _api_query
import graphrag.query.indexer_adapters as _indexer_adapters
from graphrag.vector_stores.base import VectorStoreDocument
from graphrag.vector_stores.lancedb import LanceDBVectorStore


def _read_indexer_report_embeddings_em_lote(community_reports, embeddings_store):
    if not isinstance(embeddings_store, LanceDBVectorStore) or not community_reports:
        return _original_read_indexer_report_embeddings(community_reports, embeddings_store)

    ids = [report.id for report in community_reports]
    filtro = embeddings_store.filter_by_id(ids)
    linhas = embeddings_store.document_collection.search().where(filtro, prefilter=True).to_list()

    por_id = {}
    for linha in linhas:
        doc = VectorStoreDocument(
            id=linha[embeddings_store.id_field],
            text=linha[embeddings_store.text_field],
            vector=linha[embeddings_store.vector_field],
            attributes=json.loads(linha[embeddings_store.attributes_field]),
        )
        por_id[str(doc.id)] = doc

    for report in community_reports:
        doc = por_id.get(str(report.id))
        report.full_content_embedding = doc.vector if doc else None


_original_read_indexer_report_embeddings = _indexer_adapters.read_indexer_report_embeddings
_indexer_adapters.read_indexer_report_embeddings = _read_indexer_report_embeddings_em_lote
# `graphrag/api/query.py` faz `from ...indexer_adapters import
# read_indexer_report_embeddings` e chama pelo nome direto -- captura sua
# PRÓPRIA referência no namespace do módulo no momento do import, então
# patchear só `indexer_adapters` não afeta quem já importou de lá.
_api_query.read_indexer_report_embeddings = _read_indexer_report_embeddings_em_lote
