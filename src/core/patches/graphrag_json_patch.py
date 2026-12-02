"""
Hotfix para `graphrag query` (v2.7+): os passos "map" da busca global e
"primer" da busca drift forçam response_format={"type": "json_object"} na
chamada ao LLM, ignorando a config `model_supports_json` do settings.yaml.
Isso quebra contra roteamentos do OpenRouter (ex.: provider Novita) cujo
modelo só aceita response_format=json_schema:

    litellm...OpenAIError: Model 'tencent/hy3' does not support 'json_object'
    response format. Supported formats: json_schema.

Os prompts do GraphRAG já pedem JSON em texto e o parsing já é tolerante
(graphrag.query.llm.text_utils.try_parse_json_object), então remover o
response_format forçado tem o mesmo efeito pretendido por
`model_supports_json: false` — só que aplicado de fato.

ESCOPO (correção 2026-09-25): a implementação original removia
`response_format`/`json` de TODA chamada de LLM (`_get_kwargs` é
compartilhado por `achat`/`chat`/`achat_stream`/`chat_stream`, usado por
QUALQUER passo, não só map/primer) — isso incluía sem querer a chamada de
`rate_relevancy` (usada por `--dynamic-community-selection`), que também
passa `json=True`. Diagnosticado (ver docs/log_operacoes.md) que remover o
enforcement de JSON ali, combinado com um modelo de raciocínio
(`ling-3.0-flash`), fazia a maioria das avaliações de relevância de
community sair malformada — centenas de chamadas reais e cobradas
desperdiçadas por query, e a query inteira estourando timeout antes de
terminar a etapa de seleção de comunidades.

Confirmado por teste direto que o provedor (Novita) SUPORTA
`response_format=json_object` normalmente pro `ling-3.0-flash` — não há
incompatibilidade real ali, só a herança indevida do escopo do patch.
Este fix restringe a remoção às chamadas que de fato têm o problema
original (map/primer, que forçam `response_format` fora do fluxo normal de
`json=True`) via inspeção de pilha, preservando o enforcement de JSON pra
`rate_relevancy` e qualquer outro chamador que dependa dele.
"""

import sys

from graphrag.language_model.providers.litellm.chat_model import LitellmChatModel

_original_get_kwargs = LitellmChatModel._get_kwargs

# Módulos cuja chamada de LLM tem a incompatibilidade real de response_format
# documentada (map da busca global via response_format direto em
# map_llm_params; primer da busca drift via json=True) -- só nesses casos
# response_format/json são removidos. Qualquer outro chamador (rate_relevancy,
# reduce, local search, etc.) mantém o comportamento nativo do GraphRAG.
_MODULOS_COM_PROBLEMA_CONHECIDO = {
    "graphrag.query.structured_search.global_search.search",
    "graphrag.query.structured_search.drift_search.primer",
}


def _chamada_vem_de_modulo_problematico() -> bool:
    # Hotfix de performance (2026-10-19): a versão anterior usava
    # `inspect.stack()` + `inspect.getmodule(frame)`, que resolve o caminho
    # real (realpath/stat) de cada frame -- em disco montado via WSL
    # (/mnt/c/...), cada stat() cruza a camada 9P/DrvFS e é ordens de
    # magnitude mais lento que em disco nativo. Numa pilha de chamadas
    # assíncrona profunda (drift -> primer -> achat -> litellm -> pydantic
    # -> asyncio -> typer -> click), isso sozinho consumia minutos por
    # chamada de LLM -- medido como a causa real do "drift trava" que
    # parecia ser raciocínio do modelo. `frame.f_globals["__name__"]` dá o
    # mesmo nome de módulo sem nenhuma chamada de sistema.
    frame = sys._getframe(1)
    while frame is not None:
        nome_modulo = frame.f_globals.get("__name__")
        if nome_modulo in _MODULOS_COM_PROBLEMA_CONHECIDO:
            return True
        frame = frame.f_back
    return False


def _get_kwargs_json_escopado(self, **kwargs):
    if not _chamada_vem_de_modulo_problematico():
        return _original_get_kwargs(self, **kwargs)

    kwargs = dict(kwargs)
    kwargs.pop("json", None)
    kwargs.pop("response_format", None)
    kwargs.pop("json_model", None)
    return _original_get_kwargs(self, **kwargs)


LitellmChatModel._get_kwargs = _get_kwargs_json_escopado
