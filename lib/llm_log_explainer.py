import json
from dotenv import load_dotenv
from pathlib import Path
import os
import time
from google import genai
from google.genai import errors
from sklearn.feature_extraction.text import TfidfVectorizer
from lib.log_embedding import log_embedding_clustering
from lib.qdrant_utils import retrieve_vectors_database
from lib.rerank import reranking
from lib.lib import embedding_text_dense
from lib.utils import build_context
from lib.anomaly_detector import detect_anomalies

PROMPT_PATH = Path("prompts/cluster_explainer_prompt.txt")

def load_prompt():
    return PROMPT_PATH.read_text()

def explain_cluster(output_file="output/cluster_explanations.json"):
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY")
    client = genai.Client(api_key=api_key)
    MODEL_NAME = "gemini-2.5-flash-lite"

    log = log_embedding_clustering()

    #detect_anomalous_clusters(log)
    print(f"\n=== detect_anomalous_clustersdetect_anomalies ===\n")
    anomalies_stats = detect_anomalies(log)
    print(anomalies_stats)

    cluster_prompts = generate_cluster_prompts(log, anomalies_stats)

    all_explanations = {}
    print("Generating content (handling potential rate limits)...")

    for cluster_id, prompt in cluster_prompts.items():
        cluster_key = str(cluster_id)
        explanation_text = None
        success = False

        for attempt in range(3):
            try:
                response = client.models.generate_content(model=MODEL_NAME, contents=prompt)
                explanation_text = response.text or ""
                success = True
                break

            except errors.ClientError as e:
                if "429" in str(e):
                    wait = 5 * (attempt + 1)
                    print(f"Rate limit hit for cluster {cluster_key}. Sleeping {wait}s...")
                    time.sleep(wait)
                else:
                    raise

            except errors.ServerError as e:
                if "503" in str(e) or "overloaded" in str(e).lower():
                    wait = 20 * (attempt + 1)
                    print(
                        f"MODEL OVERLOADED (503) for cluster {cluster_key}. "
                        f"Retrying in {wait}s..."
                    )
                    time.sleep(wait)
                else:
                    raise

        if not success:
            explanation_text = "Error: Failed to generate explanation."

        # STORE RESULT PER CLUSTER
        all_explanations[cluster_key] = explanation_text
        print(f"\n=== Cluster {cluster_key} Explanation ===\n")
        print(explanation_text)
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(all_explanations, f, indent=4, ensure_ascii=False)

    print(f"Saved cluster explanations to: {output_file}")
    return all_explanations

def generate_cluster_prompts(df, anomalies_stats, max_logs=15):
    cluster_prompts = {}
    for cluster_id in sorted(df.cluster.unique()):
        if cluster_id == -1:
            continue  # skip noise
        cluster_df = df[df.cluster == cluster_id]
        sample_logs = (cluster_df["clean_log"].head(max_logs).tolist())
        keywords = extract_cluster_keywords(df, cluster_id)
        cluster_label = f"Cluster-{cluster_id}"
        query_vector = embedding_text_dense(keywords)[0].tolist()  # type: ignore
        keywords = ", ".join(keywords)
        results = retrieve_vectors_database(keywords,query_vector)
        reranked_results  = reranking(keywords, results)
        context=build_context(reranked_results)
        prompt = build_cluster_prompt(cluster_label=cluster_label,keywords=keywords,sample_logs=sample_logs,anomaly_info=anomalies_stats,retrieved_docs=context)
        cluster_prompts[cluster_id] = prompt
        print(f"\n=== generate_cluster_prompts for cluster_id {cluster_id} ===\n",cluster_id)
        print(f"\n=== Generated prompts for Clusters ===\n",prompt)

    return cluster_prompts

def build_cluster_prompt(cluster_label,keywords,sample_logs,anomaly_info,retrieved_docs):
    print(f"\n=== build_cluster_prompt ===\n")
    formatted_anomalies = [f"Cluster {d['cluster_id']}: Anomaly={d['anomaly']}, Error Ratio={d['error_ratio']:.2f}, Flags={d['flags']}" for d in anomaly_info]
    prompt =execute_prompt(cluster_label, keywords, sample_logs, formatted_anomalies, retrieved_docs)
    return prompt

def extract_cluster_keywords(df, cluster_id, top_n=5):
    cluster_logs = df[df.cluster == cluster_id]["clean_log"].tolist()
    if len(cluster_logs) < 2:
        return []

    vectorizer = TfidfVectorizer(max_features=50,stop_words="english",ngram_range=(1, 2))
    X = vectorizer.fit_transform(cluster_logs)
    scores = X.mean(axis=0).A1  # type: ignore
    terms = vectorizer.get_feature_names_out()
    keywords = sorted(zip(terms, scores),key=lambda x: x[1],reverse=True)[:top_n]
    return [k[0] for k in keywords]

def execute_prompt(cluster_label,keywords,sample_logs,anomaly_info,retrieved_docs):
    sample_logs="\n".join(sample_logs)
    prompt = f"""
### SYSTEM ROLE
You are a Senior Telecom Core Network Engineer specializing in LTE/5G (MME/SGSN). Your task is to perform Root Cause Analysis (RCA) on log clusters.

### INPUT DATA
1. **Cluster Label:** 
{cluster_label}

2. **Cluster Keywords:** 
{keywords}

3. **Current Cluster Stats:** *(Note: Focus on Cluster -1 if it is the primary anomaly)*
{anomaly_info}

4. **Sample Logs (Target Cluster):**
{sample_logs}

5. **Retrieved Technical Reference:**
{retrieved_docs}

### TASK
Based on the above information, analyze the log cluster and provide a detailed explanation of the potential root cause(s) for the observed anomalies. Consider the following in your analysis:
1. **Telecom Procedure:** Identify the specific 3GPP procedure (e.g., S1 Handover, EN-DC Setup, RAT fallback).
2. **Anomaly Assessment:** Compare the sample logs against the "Detected Anomaly" stats. Explain if the "High Error Density" in Cluster -1 correlates with these logs.
3. **Likely Root Cause:** Based on the "SetRAT" context and "High Error Density," suggest causes (e.g., MME-eNB S1AP signaling failure, UE capability mismatch, or neighbor frequency misconfiguration).
4. **Supporting Evidence:** Reference specific keywords or error ratios from the data.
5. **Action Plan:** List specific MME or eNodeB/gNodeB commands to run (e.g., s1ap show, rat-capability checks).
6. **Confidence Level:** (High/Medium/Low) based on the clarity of the logs.

### CONSTRAINTS
- Strictly use 3GPP terminology.
- If the logs provided are "Info" but the stats say "Error," acknowledge the mismatch.
- Do NOT hallucinate specific IDs not present in the logs.

Answer:
"""
    print("Generated Prompt for LLM:")
    #print(prompt)
    #response = generate_with_single_input(prompt)
    return prompt