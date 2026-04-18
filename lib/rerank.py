from sentence_transformers import CrossEncoder

reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def reranking(query, results):
    print(f"Reranking {len(results)} results...")
    pairs = [(query, r.payload["page_content"]) for r in results]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(results, scores), key=lambda x: x[1], reverse=True)
    #return results
    return [r[0] for r in ranked]

def rerankin1(query, results):
    if not results:
        return []

    print(f"Reranking {len(results)} results...")
    
    # Ensure query is a string
    query_str = str(query)
    
    # Create pairs: Each item in the list must be [query, document]
    # We use .get() to ensure we extract a string from the payload
    pairs = [[query_str, str(r.payload.get("page_content", ""))] for r in results]

    # Predict returns a list of float scores
    try:
        scores = reranker.predict(pairs)
    except Exception as e:
        print(f"Reranker failed: {e}")
        # Fallback: return original results if reranking fails
        return results

    # Sort the results based on the new scores
    ranked = sorted(zip(results, scores), key=lambda x: x[1], reverse=True)
    
    return [r[0] for r in ranked]