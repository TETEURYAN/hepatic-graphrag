"""
Hotfix: `reasoning_effort` do settings.yaml do GraphRAG (LanguageModelConfig)
vira um kwarg top-level `reasoning_effort=...` passado ao litellm — mas com
`model_provider: openai` (endpoint genérico apontando pro OpenRouter) e
`drop_params: True`, o litellm não sabe mapear esse parâmetro pra esse tipo
de provedor e descarta silenciosamente, sem erro (confirmado empiricamente:
setar `reasoning_effort: low` não mudou a duração da query nem um segundo).

Modelos de raciocínio servidos via OpenRouter (ex.: `ling-3.0-flash`)
esperam o controle de raciocínio aninhado dentro de `extra_body`.

Histórico: a primeira versão deste hotfix injetava
`extra_body={"reasoning": {"effort": "low"}}` (mesma forma que já funcionou
pro `dots-studio/dots-3-note-preview:free`, ver
experiments/ground_truth_second_opinion/run.py). Medido empiricamente
(2026-10-18) que isso NÃO reduz a latência do `ling-3.0-flash` de forma
confiável -- consultas de `drift` ainda travaram em timeouts de até 90min
mesmo com effort=low (ver testa_fix_hda_drift.py). Testando a API do
OpenRouter direto, `{"effort": "low"}` ainda deixa o modelo decidir quanto
"pensar"; só `{"enabled": False}` zera `reasoning_tokens` de fato (testado:
chamada de ~3s em vez de minutos/horas, com `usage.completion_tokens_details
.reasoning_tokens == 0`). Por isso este hotfix agora desliga o raciocínio
por completo em vez de só baixar o esforço.
"""

from graphrag.language_model.providers.litellm import chat_model as _chat_model_module

_original_create_base_completions = _chat_model_module._create_base_completions

_REASONING_EXTRA_BODY = {"enabled": False}


def _create_base_completions_sem_raciocinio(model_config):
    completion, acompletion = _original_create_base_completions(model_config)

    def completion_sem_raciocinio(**kwargs):
        kwargs.setdefault("extra_body", {})["reasoning"] = _REASONING_EXTRA_BODY
        return completion(**kwargs)

    async def acompletion_sem_raciocinio(**kwargs):
        kwargs.setdefault("extra_body", {})["reasoning"] = _REASONING_EXTRA_BODY
        return await acompletion(**kwargs)

    return (completion_sem_raciocinio, acompletion_sem_raciocinio)


_chat_model_module._create_base_completions = _create_base_completions_sem_raciocinio
