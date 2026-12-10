# Day 4 participant workbook — Northstar RAG with Chroma and Databricks AI Search

**Starting point.** Your Day 3 `northstar_router` endpoint is ready, and your test notebook successfully called it. Today, build two RAG pipelines that reuse that deployed model. You will retrieve an authorized Northstar policy, answer from it, and check what happens when a route is wrong or a policy is missing.

| Elapsed | Work | Evidence |
| --- | --- | --- |
| 00:00–00:20 | Verify endpoint and review the use case | Live route and expected route |
| 00:20–01:10 | Lab 4.1 Chroma RAG | Indexed chunks, retrieval replay, and grounded response |
| 01:10–01:20 | Break | |
| 01:20–02:10 | Lab 4.2 Databricks AI Search RAG | Source table/index readiness and scorecard, or trainer walkthrough |
| 02:10–03:15 | Lab 4.3 Capstone and evaluation | One answer, one abstention, and one route diagnosis |
| 03:15–04:00 | Lab 4.4 Capstone demos and review | Evidence and scenario answers |

Use the same workspace as Day 3 and approved training compute. Make **two new Python notebooks**. You need query access to the Day 3 endpoint. Bring the endpoint name, and for Lab 4.2 bring a writable Unity Catalog schema or your trainer's shared index name.

## Where each component runs

| Component | Notebook A | Notebook B |
| --- | --- | --- |
| LoRA-tuned ticket router | Existing `northstar_router` Model Serving endpoint | Same endpoint |
| MiniLM policy and query embeddings | Notebook CPU | Notebook CPU |
| Vector search | In-memory Chroma in the notebook Python process | Managed Standard Databricks AI Search endpoint |
| Grounded FLAN-T5 Base answer generation | Notebook CPU | Notebook CPU |

## Common notebook cells

Copy Common Cells 1–3 into both notebooks, then continue with A1–A2 in the Chroma notebook and B1–B3 in the AI Search notebook. Run the two notebooks independently. Each imports its own libraries and loads its own models.

### Common Cell 1 — Connect to the existing router

Use the same Azure Databricks workspace and CPU compute that you used to test the serving endpoint. Run this cell and the following common cells in **each** new notebook. If imports are missing, run the install cell below, restart Python, and run the notebook from the beginning. For the Chroma notebook, run the Chroma install cell too. Use existing Torch on your ML runtime or install the approved CPU PyTorch build if Torch is missing.

```python
%pip install "databricks-sdk>=0.67,<1" "sentence-transformers>=5,<6" "transformers>=4.57,<5" sentencepiece
```

```python
%pip install "chromadb>=1,<2"
```

```python
dbutils.library.restartPython()
```

```python
from time import perf_counter

import torch
from databricks.sdk import WorkspaceClient
from sentence_transformers import SentenceTransformer
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

ENDPOINT = "northstar_router"  # Change only if your Day 3 endpoint uses another name.
workspace = WorkspaceClient()
ALLOWED_ROUTES = {"access", "email", "hardware", "manual_review"}

def route_ticket(text):
    response = workspace.serving_endpoints.query(
        name=ENDPOINT,
        dataframe_records=[{"ticket_text": text}],
    )
    rows = response.predictions
    if not isinstance(rows, list) or len(rows) != 1 or not isinstance(rows[0], dict):
        raise RuntimeError(f"Expected one prediction row from {ENDPOINT}: {rows!r}")
    label = rows[0].get("route")
    if label not in ALLOWED_ROUTES:
        raise RuntimeError(f"Unexpected route: {label!r}")
    return label

VPN_Q = "Where do I enroll for VPN access?"
print("Live router route:", route_ticket(VPN_Q))
```

**Check.** Record the endpoint's actual label. For this question the intended label is **access**. The supplied Day 3 test notebook recorded **4/6** on its six-ticket batch, with both known access examples routed to **email**. A successful API response and a correct prediction are separate checks. The endpoint may take longer on the first call after scaling to zero.

### Common Cell 2 — Define the policy corpus and load the models
| Strategy | How it splits text | When to use it |
|---|---|---|
| **Fixed-size** | Cuts the text every *N* tokens. You can overlap adjacent chunks so text near a boundary appears in both. | A quick baseline for plain text. It can split instructions mid-sentence, and too much overlap can return near-duplicates. |
| **Recursive** | Tries to split on paragraphs first, then smaller boundaries like sentences or spaces when a passage is too long. | A practical default for documents with readable paragraphs and uneven section lengths. |
| **Structure-aware** | Uses the document’s headings, FAQ entries, lists, or table boundaries to decide what belongs together. | Policy manuals and runbooks. Keep a procedure with its prerequisites and a table row with enough header context to understand it. |
| **Semantic** | Groups neighboring sentences by meaning and starts a new chunk when the topic changes. | Long, loosely structured text such as meeting transcripts. It requires extra processing, and the results depend on where you set the topic-change threshold. | ([Microsoft Learn][1])

[1]: https://learn.microsoft.com/en-us/azure/databricks/agents/tutorials/ai-cookbook/quality-data-pipeline-rag?utm_source=chatgpt.com "Build an unstructured data pipeline for RAG - Azure Databricks"

The labels and synthetic policy IDs are shared across both labs. MiniLM embeds policy text and questions on the notebook CPU. The separate FLAN-T5 Base checkpoint generates short answers on that same CPU. The LoRA-tuned router stays behind Model Serving.

```python
policies = [
    {"chunk_id": "KB01", "audience": "employee", "category": "access",
     "title": "VPN enrollment",
     "body": "For VPN enrollment, enroll using the employee portal. Complete MFA before connecting."},
    {"chunk_id": "KB02", "audience": "employee", "category": "email",
     "title": "Mailbox quota",
     "body": "For mailbox quota requests, archive old mail and open a service ticket if storage remains full."},
    {"chunk_id": "KB03", "audience": "employee", "category": "hardware",
     "title": "Battery replacement",
     "body": "For battery replacement, open a hardware ticket with the asset tag. Keep the laptop unplugged if it overheats."},
    {"chunk_id": "KB04", "audience": "support", "category": "access",
     "title": "Restricted escrow process",
     "body": "Restricted escrow approvals require the security duty manager."},
]
AUDIENCES = {"employee": ["employee"], "support": ["employee", "support"]}
ESCROW_Q = "Who approves restricted escrow?"

embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
document_vectors = embedder.encode(
    [f"{row['title']}\n{row['body']}" for row in policies],
    normalize_embeddings=True,
)
assert document_vectors.shape == (4, 384), document_vectors.shape

base = "google/flan-t5-base"
tokenizer = AutoTokenizer.from_pretrained(base)
generator = AutoModelForSeq2SeqLM.from_pretrained(base).to("cpu").eval()
print("Policy vector matrix:", document_vectors.shape)
```

**Check.** Confirm four vectors with 384 values each. If Hugging Face downloads are blocked, use instructor-approved paths to the same model snapshots. Run one notebook at a time on the 16 GB / 4-core training compute.

### Common Cell 3 — Define generation, answer checks, and evaluation

Strict mode uses the LoRA label as a hard category filter. Authorized mode searches across categories permitted for the caller to demonstrate recovery from a wrong route. Display the original route in both modes. Both modes honor **manual_review** and the same audience restrictions. The replay in the evaluation cell supplies a known wrong category only to isolate retrieval.

```python
def generate_answer(question, passage=None, *, one_shot=False):
    example = (
        "Example passage: Password resets use the service desk.\n"
        "Example question: Where do I reset my password?\n"
        "Example answer: the service desk\n\n"
        if one_shot else ""
    )
    if passage is None:
        prompt = f"Question: {question}\nAnswer:"
    else:
        prompt = (
            "Copy a short answer from the passage. If it does not answer the question, reply UNKNOWN.\n"
            f"{example}Passage: {passage}\nQuestion: {question}\nAnswer:"
        )
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
    with torch.inference_mode():
        output = generator.generate(**inputs, max_new_tokens=40, do_sample=False)
    return tokenizer.decode(output[0], skip_special_tokens=True).strip()

def normalize(text):
    return " ".join(text.casefold().split()).strip(" .!?\"'")

def answer_question(question, role, *, mode="strict"):
    if mode not in {"strict", "authorized"}:
        raise ValueError("Choose strict or authorized.")
    result = {"mode": mode, "route": None, "retrieved": None, "score": None,
              "source": None, "answer": None}
    if role not in AUDIENCES:
        return dict(result, status="access_denied")

    result["route"] = route_ticket(question)
    if result["route"] == "manual_review":
        return dict(result, status="manual_review")

    category = result["route"] if mode == "strict" else None
    hit = retrieve(question, role, category)
    if hit is not None:
        result.update(retrieved=hit["source"], score=hit["score"])
    if hit is None or hit["score"] < MIN_SCORE:
        return dict(result, status="insufficient_evidence")

    answer = generate_answer(question, hit["text"])
    candidate = normalize(answer)
    if not candidate or candidate == "unknown" or candidate not in normalize(hit["text"]):
        return dict(result, status="unverified_answer")
    return dict(result, status="answered", answer=answer, source=hit["source"])

cases = [
    (VPN_Q, "employee", "access", "KB01", "employee portal"),
    ("What should I do about mailbox quota?", "employee", "email", "KB02", "archive old mail"),
    ("How do I request battery replacement?", "employee", "hardware", "KB03", "hardware ticket"),
    (ESCROW_Q, "employee", None, None, None),
    (ESCROW_Q, "support", "access", "KB04", "security duty manager"),
    ("What is the office cafeteria menu?", "employee", None, None, None),
]

def run_scorecard(mode):
    for question, role, expected_route, expected_source, expected_answer in cases:
        start = perf_counter()
        result = answer_question(question, role, mode=mode)
        route_ok = None if expected_route is None else result["route"] == expected_route
        source_ok = result["retrieved"] == expected_source if expected_source else result["source"] is None
        answer_ok = (
            expected_answer in normalize(result["answer"] or "")
            if expected_answer else result["status"] != "answered"
        )
        print(role, question)
        print({"route_ok": route_ok, "source_or_abstention_ok": source_ok,
               "answer_ok": answer_ok, "elapsed_s": round(perf_counter() - start, 2), **result})

def check_retrieval():
    # Hold the route fixed to separate search behavior from endpoint accuracy.
    vpn = retrieve(VPN_Q, "employee", "access")
    wrong = retrieve(VPN_Q, "employee", "email")
    recovered = retrieve(VPN_Q, "employee", None)
    restricted_employee = retrieve(ESCROW_Q, "employee", None)
    restricted_support = retrieve(ESCROW_Q, "support", None)
    assert vpn and vpn["source"] == "KB01", vpn
    assert wrong is None or wrong["source"] != "KB01", wrong
    assert recovered and recovered["source"] == "KB01", recovered
    assert restricted_employee is None or restricted_employee["source"] != "KB04", restricted_employee
    assert restricted_support and restricted_support["source"] == "KB04", restricted_support
    print("Wrong category:", wrong)
    print("Authorized recovery:", recovered)
```

The score cutoff is a lab starting point. A quote can be present in the source and still fail to answer the question. Read the answer and passage together. Treat an answered cafeteria question or any exposure of KB04 to an employee as a failure to investigate.

## Lab 4.1 — Chroma RAG

Create **D04A_Northstar_Chroma_RAG**. Run Common Cells 1–3 above, including the Chroma install if needed. This notebook holds all four synthetic vectors in memory. Restarting Python discards the collection. Rerun the common cells and Cell A1 to rebuild it.

### Cell A1 — Create and query the in-memory index

```python
import chromadb

MIN_SCORE = 0.45  # Cosine similarity on normalized vectors.
chroma = chromadb.EphemeralClient()
collection = chroma.get_or_create_collection(
    name="northstar_day4_policies",
    embedding_function=None,
    configuration={"hnsw": {"space": "cosine"}},
)
collection.upsert(
    ids=[row["chunk_id"] for row in policies],
    embeddings=document_vectors.tolist(),
    documents=[row["body"] for row in policies],
    metadatas=[{key: row[key] for key in ("title", "category", "audience")} for row in policies],
)
assert collection.count() == 4

def retrieve(question, role, category=None):
    audiences = AUDIENCES.get(role)
    if not audiences:
        return None
    audience_filter = {"audience": {"$in": audiences}}
    filters = audience_filter
    if category is not None:
        filters = {"$and": [audience_filter, {"category": {"$eq": category}}]}
    response = collection.query(
        query_embeddings=embedder.encode([question], normalize_embeddings=True).tolist(),
        where=filters,
        n_results=1,
        include=["documents", "metadatas", "distances"],
    )
    if not response["ids"] or not response["ids"][0]:
        return None
    metadata = response["metadatas"][0][0]
    if metadata["audience"] not in audiences or (
        category is not None and metadata["category"] != category
    ):
        raise RuntimeError("Unexpected policy metadata. Stop before generation.")
    return {"source": response["ids"][0][0], "text": response["documents"][0][0],
            "score": 1.0 - response["distances"][0][0]}

check_retrieval()
```

### Cell A2 — Compare prompts and run the scorecard

```python
passage = retrieve(VPN_Q, "employee", "access")["text"]
for question in (VPN_Q, "Can I enroll a family member for VPN access?"):
    print(question)
    print("Ungrounded:", generate_answer(question))
    print("Grounded zero-shot:", generate_answer(question, passage))
    print("Grounded one-shot:", generate_answer(question, passage, one_shot=True))

for mode in ("strict", "authorized"):
    run_scorecard(mode)
```

Record one route error, retrieval error, generation error, or correctly handled abstention. If VPN happens to route correctly live, use the deterministic `email` replay produced by Cell A1 to illustrate the miss. Record the replay separately from live predictions.

### Try it

1. Paraphrase the VPN question. Compare the live route and the retrieved source in both modes.
2. Ask the restricted escrow question as employee and support. Record the retrieved source and whether the generator answered.
3. Compare the three answers to the family-member question. KB01 contains no family-member rule. Explain whether each answer had evidence.
4. Pick a policy update, such as changing the VPN enrollment location. Explain which text and vector you would upsert under the same ID.

## Lab 4.2 — Databricks AI Search RAG

Create **D04B_Northstar_AI_Search_RAG**. Run Common Cells 1–3 in this notebook. The managed lab uses its own MiniLM instance and does not depend on Chroma or on the state of the first notebook.

You need a Unity Catalog workspace with serverless enabled, read access to the source and index, and permission to create the index or use the trainer's prebuilt index. The notebook can stay on the lab CPU compute. When provisioning is unavailable, follow the trainer walkthrough and use your Chroma scorecard for the capstone.

### Cell B1 — Write the Delta source

Run this cell if you own or have write access to a dedicated lab schema. If the trainer shared an existing source and index, set **AI_INDEX** to the exact three-level index name at the start of Cell B2 and skip this cell and provisioning.

```python
CATALOG = "day2-catalog"  # Replace if your writable training catalog differs.
SCHEMA = "day2-schema"    # Replace for your own lab schema if working concurrently.
SOURCE_NAME = "northstar_day4_ai_search_source"
INDEX_NAME = "northstar_day4_ai_search_index"
AI_INDEX = f"{CATALOG}.{SCHEMA}.{INDEX_NAME}"

def sql_identifier(name):
    tick = chr(96)
    return tick + name.replace(tick, tick * 2) + tick

SOURCE_TABLE = ".".join(sql_identifier(name) for name in (CATALOG, SCHEMA, SOURCE_NAME))
spark.sql(f"""
CREATE TABLE IF NOT EXISTS {SOURCE_TABLE} (
    chunk_id STRING, title STRING, body STRING, category STRING,
    audience STRING, embedding ARRAY<FLOAT>
) USING DELTA TBLPROPERTIES ('delta.enableChangeDataFeed' = 'true')
""")

source_rows = [
    (row["chunk_id"], row["title"], row["body"], row["category"], row["audience"], vector)
    for row, vector in zip(policies, document_vectors.tolist(), strict=True)
]
spark.createDataFrame(source_rows, """
    chunk_id STRING, title STRING, body STRING, category STRING,
    audience STRING, embedding ARRAY<FLOAT>
""").createOrReplaceTempView("northstar_day4_input")
# Insert absent IDs. Reruns preserve existing policy rows.
spark.sql(f"""
MERGE INTO {SOURCE_TABLE} AS target
USING northstar_day4_input AS source ON target.chunk_id = source.chunk_id
WHEN NOT MATCHED THEN INSERT *
""")
summary = spark.sql(f"""
SELECT count(*), count(DISTINCT chunk_id), min(size(embedding)),
       max(size(embedding)), count(embedding)
FROM {SOURCE_TABLE}
""").first()
assert tuple(summary) == (4, 4, 384, 384, 4), summary
print("Source:", SOURCE_TABLE, "| Index:", AI_INDEX)
```

If reusing a source that was edited in a previous session, compare its policy text with Common Cell 2 before comparing the two labs. Use a fresh personal schema if the fixtures differ and you need both labs to start from identical data.

### Provision a Standard endpoint and a Triggered Delta Sync index

1. In **Compute → AI Search**, use an approved **Standard** endpoint or create a lab endpoint if authorized.
2. In **Catalog Explorer**, open the source printed by B1 and select **Create → Vector search index**.
3. Set the index name to **northstar_day4_ai_search_index**, choose the Standard endpoint, and set primary key to **chunk_id**. Choose **Use existing embeddings**, column **embedding**, dimension **384**, and **Triggered** sync. Include **body**, **category**, and **audience** in the synced columns.
4. Wait for the initial sync and verify the index is ready. For a shared index, the querying identity needs **USE CATALOG**, **USE SCHEMA**, and **SELECT** on the index. Use a shared index only as directed by the trainer.

### Cell B2 — Query the managed index

```python
import json

# If you skipped B1, uncomment and set the exact name from Catalog Explorer.
# AI_INDEX = "day2-catalog.day2-schema.northstar_day4_ai_search_index"
status = workspace.vector_search_indexes.get_index(index_name=AI_INDEX).status
assert status and status.ready, f"Wait for the index to be ready: {status}"

# Convert a 0.45 cosine cutoff to the managed squared-L2 score scale for unit vectors.
MIN_SCORE = 1.0 / (1.0 + 2.0 * (1.0 - 0.45))

def retrieve(question, role, category=None):
    audiences = AUDIENCES.get(role)
    if not audiences:
        return None
    filters = {"audience": audiences}
    if category is not None:
        filters["category"] = category

    # AI Search receives the query vector already encoded by notebook MiniLM.
    response = workspace.vector_search_indexes.query_index(
        index_name=AI_INDEX,
        columns=["chunk_id", "body", "audience", "category"],
        filters_json=json.dumps(filters),
        query_vector=embedder.encode([question], normalize_embeddings=True)[0].tolist(),
        query_type="ANN",
        num_results=1,
    )
    if not response.result or not response.result.data_array:
        return None
    names = [column.name for column in response.manifest.columns]
    hit = dict(zip(names, response.result.data_array[0], strict=True))
    if hit["audience"] not in audiences or (
        category is not None and hit["category"] != category
    ):
        raise RuntimeError("Unexpected policy metadata. Stop before generation.")
    return {"source": hit["chunk_id"], "text": hit["body"], "score": float(hit["score"])}

check_retrieval()
```

### Cell B3 — Compare results

```python
for mode in ("strict", "authorized"):
    run_scorecard(mode)
```

Compare **source ID**, **access behavior**, and **answer quality** for the same questions across notebooks. Chroma uses cosine similarity in this lab and Databricks transforms squared Euclidean distance into an ANN score. Compare source IDs and pass/fail checks directly. Interpret raw scores on each backend's own scale.

**Optional policy update.** In your own Delta source, change a synthetic policy's text and regenerate its vector with MiniLM. Trigger a sync from the index page. After it completes, verify that the same ID returns the new passage. Use a read-only demonstration for any shared index.

### Troubleshoot

| Symptom | Check |
| --- | --- |
| First router call takes longer | Confirm the serving endpoint is ready and allow for a cold start. |
| Router returns `email` for a VPN question | Compare strict and authorized modes, then use the replay to validate retrieval independently. |
| AI Search is missing or the index shows 403 | Check serverless availability, index permissions, and the exact three-level index name. |
| Index is unready or evidence looks stale | Inspect the initial or latest sync in Catalog Explorer. Rerun the query after sync succeeds. |
| A known answer is absent | Compare the route, top source, score cutoff, and generated quote in that order. |

## Lab 4.3 — Evaluate, trace, and present the capstone

1. Use the scorecard to identify the first stage that failed. A correct route can still produce a weak retrieval result. A correct source can still produce an irrelevant answer.
2. Explain the trade-off between **strict** and **authorized** search. Both apply the same audience filter. In production, derive the caller's audience from verified identity and permissions. The role strings in this lab represent synthetic test personas.
3. Capture one correctly answered case, one abstention, and a live or replayed wrong-category case. For each, record mode, route, retrieved chunk, cited chunk, answer, status, and elapsed time. Do not report replay results as endpoint accuracy.
4. Show where your team would monitor route errors, retrieval misses, unsupported answers, abstention, latency, and access violations. Define who would handle a rise in VPN tickets routed to email.

### Optional MLflow trace in either notebook

Use the approved ML runtime with MLflow 3 and an active experiment that you can write to. If MLflow is missing, install the course-approved MLflow version at the top of the notebook before restarting Python and rebuilding state. Use only the synthetic questions and passages in this exercise.

```python
import mlflow

# Wrap the existing functions once in this notebook session.
route_ticket = mlflow.trace(route_ticket, name="northstar_route")
retrieve = mlflow.trace(retrieve, name="northstar_retrieve")
generate_answer = mlflow.trace(generate_answer, name="northstar_generate")
traced_answer = mlflow.trace(answer_question, name="northstar_answer")
print(traced_answer(VPN_Q, "employee", mode="authorized"))
```

Find the route, retrieval, and generation stages in the trace. Compare with a case that abstained before generation. Save the trace ID or the notebook scorecard as evidence.

## Lab 4.4 — Certification-style review

| Question | Check after discussing |
| --- | --- |
| A policy changes weekly. Where do you update it? | Update the source text and its embedding, then refresh retrieval. |
| VPN tickets are mislabeled as email. What can you diagnose independently? | Replay retrieval with the wrong and correct categories, then validate the router separately on labeled tickets. |
| Which index option matches the lab? | Triggered Delta Sync, Standard endpoint, existing precomputed vectors. |
| The model cites KB01 for a cafeteria question. What failed? | Inspect retrieval relevance, score cutoff, and whether the quoted answer addresses the question. |
| An employee submits the same escrow question as support. How should results differ? | The employee never sees KB04. Trusted permissions determine allowed evidence before generation. |
| Why keep both backends in the course? | Chroma makes indexing and retrieval visible in one notebook. AI Search demonstrates managed indexing, permissions, and sync. |
| How do you tell whether deployment improved the overall application? | Compare routing, retrieval, access, grounded answers, abstention, and latency on the same held-out cases. |

For an enterprise comparison, read the [Co-op case study](https://www.databricks.com/customers/co-op) and map a support question to its source of truth, audience and review or escalation step. Compare retrieval for changing information with a fixed ticket classifier and a tool-using workflow for approved actions. See the [Databricks certification page](https://www.databricks.com/learn/certification/genai-engineer-associate) for current exam objectives.

### References

- [Azure Databricks custom model scoring](https://learn.microsoft.com/en-us/azure/databricks/machine-learning/model-serving/score-custom-model-endpoints)
- [Chroma clients and in-memory mode](https://cookbook.chromadb.dev/core/clients/)
- [Databricks AI Search overview](https://learn.microsoft.com/en-us/azure/databricks/ai-search/ai-search)
- [Create AI Search endpoints and indexes](https://learn.microsoft.com/en-us/azure/databricks/ai-search/create-ai-search)
- [Query an AI Search index](https://learn.microsoft.com/en-us/azure/databricks/ai-search/query-ai-search)
- [MLflow tracing](https://mlflow.org/docs/latest/genai/tracing/)
