import litelm_patch  # aplica o hotfix antes de carregar o GraphRAG
import graphrag_json_patch  # remove response_format=json_object forçado (global/drift search)
import reasoning_effort_patch  # injeta extra_body={"reasoning": {"enabled": False}} (reasoning_effort do settings.yaml não tem efeito via OpenRouter)
import batch_report_embeddings_patch  # troca ~500 consultas sequenciais ao LanceDB por 1 consulta em lote (drift)
import sys
from graphrag.__main__ import main

if __name__ == "__main__":
    sys.exit(main())
