"""Joint reference-image/text encoding, shared by API and agent plans."""


def composed_search(system, text, image_paths, top_k, pool_k, model_key=None):
    semantic = system.orchestrator.semantic_search
    index = semantic._resolve(model_key)
    embedding = index.encode_composed(text or '', image_paths)
    result = semantic.multi_query_search(
        [text or 'Reference images'], top_k=top_k, candidate_k=max(top_k, pool_k),
        query_embeddings=embedding, model_key=model_key)
    if len(result):
        from src.retrieval.context_scoring import unit_scores, SCORING_PROFILE
        result['visual_score'] = unit_scores(result['avg_score'].to_numpy())
        result['retrieval_score'] = result['score'] = result['visual_score']
        result['scoring_profile'] = SCORING_PROFILE
        result['search_mode'] = 'semantic'
        result['query_composition'] = 'joint'
    return result
