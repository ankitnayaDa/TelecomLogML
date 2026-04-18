def detect_anomalies(df):
    results = []

    cluster_sizes = df["cluster"].value_counts(normalize=True)
    mean_size = cluster_sizes.mean()
    std_size = cluster_sizes.std()

    stats = {"mean": mean_size, "std": std_size}

    for cluster_id in cluster_sizes.index:
        cluster_data = df[df["cluster"] == cluster_id]

        logs = cluster_data["clean_log"].tolist()

        size_ratio = cluster_sizes[cluster_id]
        error_ratio = compute_error_ratio(logs)
        avg_conf = cluster_data["cluster_confidence"].mean()

        anomaly, score, flags = compute_anomaly_score(
            size_ratio, error_ratio, avg_conf, stats
        )

        results.append({
            "cluster_id": int(cluster_id),
            "size_ratio": round(size_ratio, 4),
            "error_ratio": round(error_ratio, 4),
            "avg_confidence": round(avg_conf, 4),
            "anomaly": anomaly,
            "flags": flags,
            "score": round(score, 2)
        })

    return results

def compute_anomaly_score(size_ratio, error_ratio, avg_conf, stats):
    score = 0
    flags = []

    # Rare cluster
    if size_ratio < (stats["mean"] - stats["std"]):
        score += 0.4
        flags.append("Rare Cluster")

    # High error density
    if error_ratio > 0.3:
        score += 0.4
        flags.append("High Error Density")

    # Low confidence
    if avg_conf < 0.5:
        score += 0.2
        flags.append("Low Confidence")

    anomaly = score >= 0.5

    return anomaly, score, flags

def compute_size_ratio(df, cluster_id):
    total = len(df)
    cluster_size = len(df[df["cluster"] == cluster_id])
    return cluster_size / total


def is_rare_cluster(size_ratio, mean_size, std_size):
    return size_ratio < (mean_size - std_size)

ERROR_TERMS = [
    "reject", "failure", "timeout", "error",
    "abort", "denied", "invalid",
    "authentication failure",
    "identity issue",
    "context release cause",
    "radio failure"
]


def compute_error_ratio(logs):
    total = len(logs)
    error_count = sum(
        any(term in log.lower() for term in ERROR_TERMS)
        for log in logs
    )
    return error_count / total if total > 0 else 0

def compute_confidence_flag(df, cluster_id, threshold=0.5):
    cluster_data = df[df["cluster"] == cluster_id]
    avg_conf = cluster_data["cluster_confidence"].mean()

    if avg_conf < threshold:
        return True, avg_conf
    return False, avg_conf