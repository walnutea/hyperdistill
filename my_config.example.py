# Example configuration for the HyperDistill paper release.

LLM_BASE_URL = "https://your-llm-endpoint/v1"
LLM_API_KEY = "your-llm-api-key"
LLM_MODEL = "your-llm-model"

EMB_BASE_URL = "https://your-embedding-endpoint/v1"
EMB_API_KEY = "your-embedding-api-key"
EMB_MODEL = "your-embedding-model"
EMB_DIM = 1536

API_PROVIDER = "openai_compatible"
CONCURRENCY = 10

ENTRO_RAG_CONFIG = {
    "query_relevance_weight": 0.30,
    "anchor_coverage_weight": 0.45,
    "bridge_centrality_weight": 0.20,
    "entity_diversity_weight": 0.05,
    "min_entity_rank": 3.0,
    "min_hyperedge_rank": 2.0,
    "max_entities": 20,
    "max_hyperedges": 30,
    "max_sources": 12,
    "entropy_boost": 3.0,
    "softmax_tau": 0.20,
    "rank_tiebreak_weight": 0.15,
}
