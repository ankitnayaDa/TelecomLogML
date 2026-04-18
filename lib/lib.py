import re
import hdbscan
import numpy as np
from transformers import pipeline
from transformers import logging
from fastembed import SparseTextEmbedding
from sentence_transformers import SentenceTransformer

logging.set_verbosity_error()

def embedding_text_dense(text_list):
    print(f"\n=== SentenceTransformer Dense Embeddings ===\n")
    model = SentenceTransformer("all-MiniLM-L6-v2",device="cpu")
    dense_vectors = model.encode(text_list,batch_size=32,show_progress_bar=True,normalize_embeddings=True)
    print("Lenght of Dense Vectors:",len(dense_vectors))
    return dense_vectors

def embedding_text_sparse(text_list):
    print(f"\n=== SentenceTransformer Sparse Embeddings ===\n")
    bm25_model = SparseTextEmbedding(model_name="Qdrant/bm25", device="cpu")
    sparse_vectors = list(bm25_model.embed(text_list))
    print("Lenght of Sparse Vectors:",len(sparse_vectors))
    return sparse_vectors

def zero_shot_classification(text_list, candidate_labels, hypothesis_template, model: str = "facebook/bart-large-mnli"):
    print(f"\n=== zero-shot-classification ===\n")
    classifier = pipeline("zero-shot-classification", model=model, device=-1)
    results = classifier(text_list, candidate_labels=candidate_labels, hypothesis_template=hypothesis_template)
    return results

def hdbscan_clustering(embeddings, min_cluster_size=8, min_samples=3):
    print(f"\n=== HDBSCAN Clustering ===\n")
    cluster = hdbscan.HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples, metric='euclidean')
    cluster_labels = cluster.fit_predict(np.array(embeddings))
    return cluster_labels, cluster.probabilities_

def mask_logs(text):
    # Mask timestamps
    text = re.sub(r'\d{4}/\d{2}/\d{2} \d{2}:\d{2}:\d{2}\.\d+', '<TIME>', text)
    # Mask Hex codes (0x...)
    text = re.sub(r'0x[0-9a-fA-F]+', '<HEX>', text)
    # Mask IDs (S1AP_ID, IMSI, etc)
    text = re.sub(r'\S+\.(cpp|h|c):\d+', '', text)
    text = re.sub(r'<TIME>\s+\(\w+\)\s+', '', text)
    text = re.sub(r'ID=\d+', 'ID=<ID>', text)
    text = re.sub(r'IMSI\[[\d:]+\]', 'IMSI[<IMSI>]', text)
    return text
