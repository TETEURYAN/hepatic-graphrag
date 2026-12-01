"""Tradução entre os pseudônimos de prontuário usados no repositório e os
números reais.

O repositório é público e não guarda números reais de prontuário: código,
documentação e notebooks usam pseudônimos estáveis no formato ``PRONT-NNN``.
O mapa entre pseudônimo e número real fica num arquivo local, não versionado
(``progresso/pseudonimos_prontuarios.json`` por padrão; caminho ajustável pela
variável de ambiente ``PSEUDONIMOS_PRONTUARIOS``), no formato::

    {"pseudonimo_para_prontuario": {"PRONT-001": "<número real>", ...}}

Scripts que precisam buscar um prontuário específico chamam ``resolve`` (ou
``resolve_lista``) na hora de rodar. Um valor que não é pseudônimo passa
inalterado, então também é possível informar o número real diretamente.
"""

import json
import re
from functools import lru_cache

from src.core.paths import PSEUDONIMOS_PRONTUARIOS

_PADRAO_PSEUDONIMO = re.compile(r"PRONT-\d{3}")


@lru_cache(maxsize=1)
def _mapa() -> dict[str, str]:
    if not PSEUDONIMOS_PRONTUARIOS.exists():
        raise FileNotFoundError(
            f"Mapa de pseudônimos não encontrado em {PSEUDONIMOS_PRONTUARIOS}. "
            "Ele é local (não versionado); defina PSEUDONIMOS_PRONTUARIOS ou "
            "informe o número real do prontuário."
        )
    with open(PSEUDONIMOS_PRONTUARIOS, encoding="utf-8") as f:
        return json.load(f)["pseudonimo_para_prontuario"]


def eh_pseudonimo(valor: str) -> bool:
    return bool(_PADRAO_PSEUDONIMO.fullmatch(valor.strip()))


def resolve(valor: str) -> str:
    """Devolve o número real se ``valor`` for um pseudônimo; senão, ``valor`` inalterado."""
    valor = valor.strip()
    if not eh_pseudonimo(valor):
        return valor
    try:
        return _mapa()[valor]
    except KeyError:
        raise KeyError(f"Pseudônimo {valor} não está no mapa {PSEUDONIMOS_PRONTUARIOS}.") from None


def resolve_lista(valores) -> list[str]:
    return [resolve(v) for v in valores]
