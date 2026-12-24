"""Build the shared HTTP reranker; model inference stays in the configured vLLM service."""
from src.retrieval.retriever.reranker.models.qwen_vllm import QwenReranker


def build_reranker_pipeline(config):
    if not config.get('enabled'):
        return None
    return QwenReranker(config.get('url', 'http://127.0.0.1:8003'),
        batch_size=int(config.get('batch_size', 4)), timeout=float(config.get('timeout', 120)),
        image_preparation=config.get('image_preparation'))
