import pandas as pd
from lib.lib import mask_logs,embedding_text_dense,embedding_text_sparse,zero_shot_classification,hdbscan_clustering
from lib.anomaly_detector import detect_anomalies

def log_embedding_clustering():
    with open("data/mme_1.003.log", encoding="utf-8", errors="ignore") as f:
        lines = f.read().splitlines()

    log = pd.DataFrame({"text": lines})
    log = log[log["text"].str.strip() != ""].iloc[7:110]
    log["clean_log"] = log["text"].apply(mask_logs)

    labels = [
        "normal operation without errors",
        "authentication failure or identity issue",
        "device attach failure",
        "network internal error",
        "tracking area update failure",
        "device detach procedure"
   ] 

    pd.set_option('display.max_rows', None)

    #classifiers
    results = zero_shot_classification(log.clean_log.tolist(), candidate_labels=labels, hypothesis_template="This LTE network event represents {}.")
    log["Category"] = [r["labels"][0] for r in results] # type: ignore
    #print(log.head(5))

    # Embeddings
    log["dense_embeddings"] = embedding_text_dense(log["clean_log"].tolist()).tolist()
    #print(log.head(5))

    # Clustering
    cluster_labels, cluster_probabilities = hdbscan_clustering(log["dense_embeddings"].tolist())
    log["cluster_confidence"] = cluster_probabilities
    log["cluster"] = cluster_labels
    print(log[[ "Category", "cluster", "cluster_confidence"]].head(5))

    return log