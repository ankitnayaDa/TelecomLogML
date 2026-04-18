LLM Telecom Log Intelligence
=============================

This repository contains a telecom log intelligence pipeline designed for LTE/5G MME-style logs.
The project analyzes raw signaling logs, groups similar events into clusters, detects anomalies, and uses an LLM to generate human-readable explanations for each cluster.

Why this matters
-----------------
Telecom network logs are large, noisy, and full of protocol-specific details. This project simplifies analysis by:
- grouping similar log behaviors automatically,
- surfacing the most representative log lines,
- detecting clusters with unusual error or anomaly patterns,
- generating a contextual explanation using a large language model.

What the pipeline does
----------------------
1. Reads raw telecom logs from `data/mme_1.003.log`.
2. Cleans and masks sensitive values such as timestamps, IDs, and hex codes.
3. Applies a zero-shot classifier to assign high-level telecom event categories.
4. Computes dense sentence embeddings for each log line.
5. Uses HDBSCAN to cluster similar logs.
6. Extracts keywords for each cluster using TF-IDF.
7. Optionally retrieves related reference content from Qdrant.
8. Builds an LLM prompt for each cluster and generates a natural-language explanation.

Key features
------------
- Log masking and cleaning with regex-based rules.
- Zero-shot telecom event classification using Hugging Face transformers.
- Sentence-transformer embeddings via `sentence-transformers`.
- Density-based clustering with `hdbscan`.
- TF-IDF keyword extraction for cluster summaries.
- Google Gemini integration for summary generation via `google-genai`.
- Optional Qdrant retrieval of PDF-based reference documents.

Models Used
-----------
This project uses the following pre-trained models and algorithms:

**Large Language Model (LLM)**
- **Model:** `gemini-2.5-flash-lite`
- **Provider:** Google AI
- **Purpose:** Generates human-readable explanations for log clusters based on contextual prompts.
- **Configuration:** Accessed via `google-genai` library with API key authentication.

**Dense Embeddings**
- **Model:** `all-MiniLM-L6-v2` (SentenceTransformer)
- **Purpose:** Converts log lines into 384-dimensional dense vectors for semantic similarity matching.
- **Size:** Lightweight model optimized for CPU inference.
- **Used for:** Clustering and similarity-based retrieval.

**Sparse Embeddings**
- **Model:** `Qdrant/bm25` (FastEmbed)
- **Purpose:** Generates sparse vector representations for efficient keyword-based retrieval.
- **Used for:** Qdrant vector database queries for document retrieval.

**Zero-shot Text Classification**
- **Model:** `facebook/bart-large-mnli` (Hugging Face Transformers)
- **Purpose:** Classifies each log line into predefined telecom event categories without fine-tuning.
- **Categories:** Normal operation, authentication failure, device attach failure, network errors, tracking area update failure, device detach procedures.

**Clustering Algorithm**
- **Algorithm:** HDBSCAN (Hierarchical Density-Based Spatial Clustering of Applications with Noise)
- **Parameters:** `min_cluster_size=8`, `min_samples=3`, `metric='euclidean'`
- **Purpose:** Groups similar log lines based on their dense embeddings.

**Keyword Extraction**
- **Method:** TF-IDF Vectorizer (scikit-learn)
- **Configuration:** `max_features=50`, `ngram_range=(1, 2)`, English stop words removed.
- **Purpose:** Extracts the most representative keywords for each cluster.

**Anomaly Detection**
- **Method:** Statistical analysis (error ratios, flag patterns)
- **Purpose:** Identifies clusters with unusual error patterns or behaviors.

Repository structure
--------------------
- `pipeline.py`
  - Main entrypoint. Calls `lib.llm_log_explainer.explain_cluster()`.

- `lib/llm_log_explainer.py`
  - Orchestrates the explanation pipeline.
  - Loads clustered logs, detects anomalies, generates prompts, and calls the LLM.
  - Saves results to `output/cluster_explanations.json`.

- `lib/log_embedding.py`
  - Loads `data/mme_1.003.log`.
  - Cleans logs, creates the `clean_log` field, classifies each line, generates embeddings, and clusters the data.

- `lib/lib.py`
  - Helper functions for embeddings, classification, clustering, and log masking.

- `lib/qdrant_utils.py`
  - Qdrant client helpers for collection creation, insertion, and retrieval.

- `qdrant_retriver.py`
  - Utility script to load PDF documents from `retriver/data/`, create embeddings, and upload them to Qdrant.

- `lib/utils.py`
  - PDF reading, chunking, and extracted context formatting.

- `prompts/cluster_explainer_prompt.txt`
  - Prompt template used during LLM generation.

Requirements
------------
- Python 3.8+
- Dependencies are pinned in `requirements.txt`.

Install
-------
Install the Python packages with:

```bash
pip install -r requirements.txt
```

If you plan to use spaCy for any additional NLP tasks, install the English model:

```bash
python -m spacy download en_core_web_sm
```

Configuration
-------------
Create a `.env` file in the root of the project and add the following keys:

```bash
GEMINI_API_KEY=your_gemini_api_key_here
QDRANT_API_KEY=your_qdrant_api_key_here
```

If you do not use Qdrant, only `GEMINI_API_KEY` is required for the default pipeline.

Running the pipeline
--------------------
Execute the main pipeline with:

```bash
python pipeline.py
```

This runs the full explain-cluster flow and writes output to:

```bash
output/cluster_explanations.json
```

Expected output
---------------
The output file is a JSON object keyed by cluster ID. Each value contains the text explanation returned by the LLM for that cluster.

Example output structure:

```json
{
  "0": "Explanation text for cluster 0",
  "1": "Explanation text for cluster 1"
}
```

Qdrant retrieval setup
----------------------
To support external document retrieval, add PDFs to `retriver/data/` and run:

```bash
python qdrant_retriver.py
```

That script:
- extracts text from PDF files,
- chunks the extracted text into smaller passages,
- creates embeddings using the same dense embedding helper,
- uploads the documents to a Qdrant collection.

`lib/llm_log_explainer.py` then retrieves relevant documents during prompt generation to enrich the LLM context.

Data details
------------
- The default log file is `data/mme_1.003.log`.
- The pipeline reads the file, removes empty lines, and uses a fixed slice of lines from 8 to 110.
- Each log line is stored as raw text and a cleaned version in `clean_log`.

How the main components work
----------------------------
- `lib/log_embedding.py`
  - Loads the log file.
  - Applies `lib.lib.mask_logs()` to hide sensitive or variable fields.
  - Runs a zero-shot classifier to label events.
  - Generates dense embeddings and clusters them with HDBSCAN.

- `lib/llm_log_explainer.py`
  - Calls `lib.log_embedding.log_embedding_clustering()`.
  - Detects anomalies with `lib.anomaly_detector.detect_anomalies()`.
  - Extracts keywords using TF-IDF.
  - Builds a cluster prompt and retrieves external documents from Qdrant if available.
  - Calls `google.genai` to generate a natural language explanation.

- `lib/qdrant_utils.py`
  - Provides Qdrant client creation, collection management, upsert, and query functions.

Customization notes
-------------------
- Change the LLM model by editing `MODEL_NAME` in `lib/llm_log_explainer.py`.
- Adjust the number of sample logs or keyword extraction logic in `generate_cluster_prompts()`.
- Review `lib/lib.py` to modify log masking or clustering parameters.
- If you want to process more log lines, update the slice in `lib/log_embedding.py`.

Troubleshooting
---------------
- If `output/cluster_explanations.json` is not created, verify that `GEMINI_API_KEY` is set and valid.
- If Qdrant queries fail, ensure `QDRANT_API_KEY` is present and the collection exists.
- If embedding creation is slow or fails, check that `sentence-transformers` and `torch` are installed correctly.

License
-------
- No license specified.