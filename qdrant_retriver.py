from lib.utils import read_pdf, process_in_chunks, build_context
from lib.lib import embedding_text_dense, embedding_text_sparse
from lib.qdrant_utils import upsert_data_to_qdrant, query_qdrant,create_qdrant_client

def qdrant_retriever():
    text = read_pdf("retriver/data/")
    chunks = process_in_chunks(text)
    print(f"Total text created: {len(text)}")
    print(f"Total chunks created: {len(chunks)}")

    dense_vectors = embedding_text_dense(chunks)
    print(type(dense_vectors)) # Should be numpy.ndarray or list
    print(len(dense_vectors))  # Should be 384

    # Upsert the data into Qdrant
    upsert_data_to_qdrant(chunks=chunks, dense_vectors=dense_vectors, sparse_vectors=None)

    client = create_qdrant_client()
    print(client.get_collections())
