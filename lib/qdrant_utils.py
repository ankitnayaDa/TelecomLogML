import os
import uuid
import numpy as np
from qdrant_client import QdrantClient, models
from dotenv import load_dotenv
import httpx

COLLECTION_NAME = "mme_log_data_collection"

def get_qdrant_api_key():
    """
    Get the Qdrant API key from environment variables.
    """
    load_dotenv()
    return os.getenv("QDRANT_API_KEY")

def create_qdrant_client():
    url = "https://7e10364c-1f37-44bd-84eb-20607ed8c38f.eu-central-1-0.aws.cloud.qdrant.io"
    api_key = get_qdrant_api_key()
    client = QdrantClient(url=url, api_key=api_key,port=None,timeout=120)
    return client

def create_qdrant_collection():
    client = create_qdrant_client()
    collections = client.get_collections().collections
    print(f"Existing Collections: {[col.name for col in collections]}")
    if any(col.name == COLLECTION_NAME for col in collections):
        print("Collection already exists ✅")
        return
    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config={"text-dense": models.VectorParams(size=384,distance=models.Distance.COSINE)},
        sparse_vectors_config={"text-sparse": models.SparseVectorParams(modifier=models.Modifier.IDF)}
    )

def upsert_data_to_qdrant(chunks, dense_vectors, sparse_vectors):
    client = create_qdrant_client()
    client.delete_collection(COLLECTION_NAME)
    create_qdrant_collection()
    points = []

    for i, text in enumerate(chunks):
        if i >= len(dense_vectors):
            break 
        vector = { "text-dense": dense_vectors[i].tolist()}
        # Only add sparse if it exists
        if sparse_vectors is not None:
            vector["text-sparse"] = sparse_vectors[i].as_object()
        points.append(
            models.PointStruct(
                id=str(uuid.uuid4()),
                vector=vector,
                payload={"page_content": text,"source": COLLECTION_NAME,"chunk_index": i}))

    client.upsert(collection_name=COLLECTION_NAME,points=points)
    print(f"Inserted {len(points)} points!")

def query_qdrant_hybrid(query_text, dense_vector, top_k=5):
    client = create_qdrant_client()
    
    # We use query_batch or prefetch to perform Hybrid Search
    results = client.query_points(
        collection_name=COLLECTION_NAME,
        prefetch=[
            # 1. Semantic (Dense) Prefetch
            models.Prefetch(
                query=dense_vector, 
                using="text-dense", 
                limit=top_k * 2
            ),
            # 2. Keyword (Sparse/BM25) Prefetch
            # We pass the raw text if the collection is configured for auto-sparse
            models.Prefetch(
                query=query_text, 
                using="text-sparse", 
                limit=top_k * 2
            ),
        ],
        # 3. The Fusion Step (RRF)
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=top_k
    )
    
    return results.points

def query_qdrant(query_vector, top_k=8):
    client = create_qdrant_client()   
    #if isinstance(query_vector, (np.ndarray, list)):
    #    query_vector = [float(x) for x in np.array(query_vector).flatten()]
    search_result = client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector, 
        using="text-dense",
        limit=top_k,
        with_payload=True,
        timeout=180
    )
    print(f"Found {len(search_result.points)} results.")
    return search_result.points

def retrieve_vectors_database(query,query_vector):
    results = query_qdrant(query_vector)
    #results = query_qdrant_hybrid(query,query_vector)
    print(f"\n--- Found {len(results)} Matches for your Nokia (query: {query}) ---\n")

    for i, r in enumerate(results, 1):
        score = r.score
        text = r.payload.get("page_content", "No text found in payload")
        print(f"Result #{i} [Similarity Score: {score:.4f}]")
        print(f"Content: {text[:500]}...") # Printing first 500 characters
        print("-" * 50)
    return results

"""
    print("\n--- Generating Answer Based on Retrieved Context ---\n")
    context = "\n".join([
            r.payload["page_content"] for r in results
        ])

    return context
"""