# Azure Databricks GenAI training — documentation and reading links

Use this guide alongside the trainer demos and participant workbooks for the four-day course. Start with the references needed for the day's lab, then use the additional reading and self-checks to prepare for the [Databricks Certified Generative AI Engineer Associate exam](https://www.databricks.com/learn/certification/genai-engineer-associate). The self-checks use the same fictional Northstar support workflow as the labs.

All links were checked on 7 December 2026. You can read the references without signing in. Running the Azure Databricks exercises requires a workspace and the permissions described in the lab guides. Additional reading includes topics for independent study after class.

## Day 1 — GenAI foundations, Databricks workspace, and prompting

Start with a prompt and follow it through tokenization, model inference, and generation. Then use the workspace and AI Playground to test prompts and save the Northstar support tickets in Delta.

### Generative AI and industry applications

| Topic | Reference |
| --- | --- |
| Generative AI, LLMs, and enterprise use cases | [Microsoft Learn • Generative AI fundamentals](https://learn.microsoft.com/en-us/training/modules/fundamentals-generative-ai/) |
| Tokens, token IDs, embeddings, and Transformer architectures | [Hugging Face • How Transformers work](https://huggingface.co/learn/llm-course/chapter1/4) |
| Self-attention and next-token prediction | [Hugging Face • Decoder models](https://huggingface.co/learn/llm-course/chapter1/6) |

### How LLMs work

A generation model converts the prompt into token IDs and embeddings, processes context through Transformer layers, and scores the next token. It selects a token, adds it to the sequence, and repeats until it reaches a stopping condition.

| Topic | Reference |
| --- | --- |
| How LLMs work from input to generated text | [Hugging Face • Introduction to large language models](https://huggingface.co/learn/llm-course/chapter1/8) |
| Transformer architecture, optional research reading | [Research paper • Attention Is All You Need](https://arxiv.org/abs/1706.03762) |
| Encoder–decoder models | [Hugging Face • Sequence-to-sequence models](https://huggingface.co/learn/llm-course/chapter1/7) |
| Tokenization and detokenization | [Hugging Face • Tokenizers](https://huggingface.co/learn/llm-course/chapter2/4) |

### Decoding and sampling demos

Use the same ticket prompt for each demo and change one setting at a time. Temperature changes how sharply probabilities favor the leading candidates. Top-p changes how many candidates are needed to reach a cumulative probability threshold. Top-k keeps a fixed number of leading candidates.

For example, with probabilities of 60%, 25%, 10%, and 5%, top-p at 0.90 keeps three candidates, and top-k at 2 keeps two. Use the notebook for any controls your Playground model does not expose.

| Topic | Reference |
| --- | --- |
| Greedy decoding, temperature, top-p, and top-k | [Hugging Face • Generation configuration](https://huggingface.co/docs/transformers/main/en/main_classes/text_generation) |
| Temperature demo · change the probability distribution | [Hugging Face blog • Illustrated guide to decoding](https://huggingface.co/blog/how-to-generate) |
| Top-p demo · keep enough tokens to reach a probability threshold | [Research paper • Neural Text Degeneration and Nucleus Sampling](https://arxiv.org/abs/1904.09751) |
| Top-k demo · keep a fixed number of candidates | [Hugging Face blog • Top-K sampling walkthrough](https://huggingface.co/blog/how-to-generate#top-k-sampling) |

### Databricks workspace, compute, and Delta

| Topic | Reference |
| --- | --- |
| Databricks GenAI capabilities | [Microsoft Learn • Build GenAI agents on Azure Databricks](https://learn.microsoft.com/en-us/azure/databricks/agents/) |
| AI functions for classification and summarization | [Microsoft Learn • Transform unstructured data using AI Functions](https://learn.microsoft.com/en-us/azure/databricks/large-language-models/ai-functions) |
| Classroom compute | [Microsoft Learn • Configure classic compute](https://learn.microsoft.com/en-us/azure/databricks/compute/configure) |
| Machine learning runtime used in the labs | [Microsoft Learn • Databricks Runtime 18 LTS ML](https://learn.microsoft.com/en-us/azure/databricks/release-notes/runtime/18ml) |
| Notebook cells and Python/SQL | [Microsoft Learn • Run code in Databricks notebooks](https://learn.microsoft.com/en-us/azure/databricks/notebooks/notebooks-code) |
| Spark and PySpark DataFrames | [Apache Spark • PySpark DataFrame quickstart](https://spark.apache.org/docs/latest/api/python/getting_started/quickstart_df.html) |
| SQL queries and ticket counts | [Microsoft Learn • SELECT](https://learn.microsoft.com/en-us/azure/databricks/sql/language-manual/sql-ref-syntax-qry-select) |
| Unity Catalog and three-part table names | [Microsoft Learn • Unity Catalog](https://learn.microsoft.com/en-us/azure/databricks/data-governance/unity-catalog/) |
| Persist the ticket handoff as a Delta table | [Microsoft Learn • Create a table](https://learn.microsoft.com/en-us/azure/databricks/getting-started/create-table) |
| Temporary views for lab queries | [Apache Spark • createOrReplaceTempView](https://spark.apache.org/docs/latest/api/python/reference/pyspark.sql/api/pyspark.sql.DataFrame.createOrReplaceTempView.html) |

### Prompt engineering and AI Playground

| Topic | Reference |
| --- | --- |
| Playground and prompt comparison | [Microsoft Learn • Query models in AI Playground](https://learn.microsoft.com/en-us/azure/databricks/ai-gateway/query-models-playground) |
| GPT-OSS 20B and other hosted models | [Microsoft Learn • Supported Foundation Model APIs](https://learn.microsoft.com/en-us/azure/databricks/machine-learning/foundation-model-apis/supported-models) |
| Prompt instructions, examples, and supplied context | [Microsoft Learn • Prompt engineering techniques](https://learn.microsoft.com/en-us/azure/foundry/openai/concepts/prompt-engineering) |
| JSON output and schema enforcement on supported endpoints | [Microsoft Learn • Structured outputs](https://learn.microsoft.com/en-us/azure/databricks/machine-learning/model-serving/structured-outputs) |

### Additional reading — platform and model fundamentals

Know where code runs, where data lives, and which identity can access it. In the ticket lab, a table stores structured ticket records. A volume can hold the source PDF files used by the policy assistant. The SQL warehouse, notebook compute, and serving endpoint perform different jobs.

| Topic | Reference |
| --- | --- |
| Workspace, classic vs. serverless compute, and SQL warehouses | [Microsoft Learn • Compute](https://learn.microsoft.com/en-us/azure/databricks/compute/) |
| Workspace objects, permissions, and compute access modes | [Microsoft Learn • Access control lists](https://learn.microsoft.com/en-us/azure/databricks/security/auth/access-control/) |
| Managed versus external data and file storage | [Microsoft Learn • Unity Catalog volumes](https://learn.microsoft.com/en-us/azure/databricks/volumes/) |
| Context length, input/output token budget, and hosted model selection | [Microsoft Learn • Foundation Model API limits](https://learn.microsoft.com/en-us/azure/databricks/machine-learning/foundation-model-apis/limits) |
| Embeddings for finding similar text | [Sentence Transformers • Semantic search](https://www.sbert.net/examples/sentence_transformer/applications/semantic-search/README.html) |

**Self-check** — Design a prompt that returns a ticket category and a reason in predictable fields. Explain how context length affects the source text you can attach and what you would validate before saving a result.

## Day 2 — LLM workflows, fine-tuning, and experiment tracking

Use the same tickets to run a FLAN-T5 baseline, train a LoRA adapter on labeled examples, and log both runs in MLflow. Save and reload the router for Day 3.

### Building the first LLM workflow

| Topic | Reference |
| --- | --- |
| Pretraining versus task fine-tuning | [Hugging Face • Fine-tuning a pretrained model](https://huggingface.co/learn/llm-course/chapter3/1) |
| Hugging Face integration on Azure Databricks | [Microsoft Learn • Hugging Face Transformers](https://learn.microsoft.com/en-us/azure/databricks/machine-learning/train-model/huggingface/) |
| Classroom model and task | [Google on Hugging Face • FLAN-T5 Small model card](https://huggingface.co/google/flan-t5-small) |
| Load tokenizers and models through Auto classes | [Hugging Face • Transformers Auto classes](https://huggingface.co/docs/transformers/en/model_doc/auto) |
| Pre-stage model files for restricted environments | [Hugging Face • Download files from the Hub](https://huggingface.co/docs/huggingface_hub/en/guides/download) |
| Notebook package installation and Python restart | [Microsoft Learn • Notebook-scoped Python libraries](https://learn.microsoft.com/en-us/azure/databricks/libraries/notebooks-python-libraries) |
| Serverless notebook dependencies, if used | [Microsoft Learn • Configure your serverless environment](https://learn.microsoft.com/en-us/azure/databricks/compute/serverless/dependencies) |

### Fine-tuning methods and training practices

| Topic | Reference |
| --- | --- |
| Full fine-tuning and validation with Transformers | [Hugging Face • Fine-tune a pretrained model](https://huggingface.co/docs/transformers/en/training) |
| PEFT, LoRA configuration, and adapter merging | [Hugging Face • LoRA reference](https://huggingface.co/docs/peft/en/package_reference/lora) |
| LoRA adapter design, optional research reading | [Research paper • LoRA](https://arxiv.org/abs/2106.09685) |
| Training loop, batches, loss, and optimization | [PyTorch • Optimizing model parameters](https://docs.pytorch.org/tutorials/beginner/basics/optimization_tutorial.html) |
| AdamW optimizer | [PyTorch • AdamW](https://docs.pytorch.org/docs/2.15/generated/torch.optim.AdamW.html) |
| Seeds and repeatability | [PyTorch • Reproducibility](https://docs.pytorch.org/docs/2.15/notes/randomness.html) |

### MLflow tracking and model packaging

| Topic | Reference |
| --- | --- |
| Baseline and tuned runs, parameters, metrics, and artifacts | [MLflow • Experiment tracking](https://mlflow.org/docs/latest/ml/tracking/) |
| Package and reload the ticket router | [MLflow • Python model API](https://mlflow.org/docs/latest/api_reference/python_api/mlflow.pyfunc.html) |
| Model signature and input example | [MLflow • Model signatures](https://mlflow.org/docs/latest/ml/model/signatures/) |

### Additional reading — choose and compare approaches

Start with a prompt baseline for ticket routing. Use retrieval when the answer depends on a policy that changes. Consider fine-tuning when you have representative examples and need more consistent task behavior. Compare model choices on the same held-out cases and track quality, latency, and cost.

| Topic | Reference |
| --- | --- |
| Review model task, intended use, limitations, and licensing | [Hugging Face • Model cards](https://huggingface.co/docs/hub/model-cards) |
| Prompting, RAG, and fine-tuning as design choices | [Microsoft Learn • Retrieval-augmented generation](https://learn.microsoft.com/en-us/azure/databricks/agents/retrieval-augmented-generation) |
| Manage, version, and promote prompts | [MLflow • Prompt Registry](https://mlflow.org/docs/latest/genai/prompt-registry/) |
| Compare model results with a consistent evaluation dataset | [MLflow • Evaluation datasets](https://mlflow.org/docs/latest/genai/datasets/) |

**Self-check** — Explain how you would adapt the same support assistant for changing policy answers and for consistent ticket routing. Identify the data and metric you would use to test each change.

## Day 3 — Model evaluation, deployment, and inference

Review held-out results, register a version in Unity Catalog, and run the same acceptance payload against the served or notebook-loaded router. Preserve a known-good version for the rollback exercise. The lab also records valid-label rate, the fraction of outputs in the allowed route list.

### Evaluation before deployment

| Topic | Reference |
| --- | --- |
| Held-out ticket routing metrics and per-class results | [scikit-learn • Classification metrics](https://scikit-learn.org/stable/modules/model_evaluation.html) |
| Exact match for one label per ticket | [scikit-learn • Accuracy score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.accuracy_score.html) |
| Macro-F1 and class imbalance | [scikit-learn • F1 score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html) |
| Read Day 2 run evidence | [MLflow • Tracking client API](https://mlflow.org/docs/latest/api_reference/python_api/mlflow.client.html) |

### Deployment and lifecycle

| Topic | Reference |
| --- | --- |
| Choose managed foundation models, custom online serving, or external serving | [Microsoft Learn • Azure Databricks Model Serving](https://learn.microsoft.com/en-us/azure/databricks/machine-learning/model-serving/) |
| Nightly or scheduled batch scoring | [Microsoft Learn • Batch inference](https://learn.microsoft.com/en-us/azure/databricks/machine-learning/model-inference/) |
| Registration, Unity Catalog permissions, versions, and aliases | [Microsoft Learn • Manage model lifecycle in Unity Catalog](https://learn.microsoft.com/en-us/azure/databricks/machine-learning/manage-model-lifecycle/) |
| Deploy a pinned model version and configure capacity or traffic | [Microsoft Learn • Create and manage custom serving endpoints](https://learn.microsoft.com/en-us/azure/databricks/machine-learning/model-serving/create-manage-serving-endpoints) |
| Query endpoints, DataFrame-shaped payloads, and acceptance checks | [Microsoft Learn • Query a custom model endpoint](https://learn.microsoft.com/en-us/azure/databricks/machine-learning/model-serving/score-custom-model-endpoints) |

### Scaling and monitoring

| Topic | Reference |
| --- | --- |
| Concurrency, autoscaling, and scale-to-zero | [Microsoft Learn • Model Serving concepts](https://learn.microsoft.com/en-us/azure/databricks/machine-learning/model-serving/glossary) |
| Endpoint health, performance, and diagnostics | [Microsoft Learn • Monitor serving endpoints](https://learn.microsoft.com/en-us/azure/databricks/machine-learning/model-serving/monitor-diagnose-endpoints) |

### Additional reading — operating and evaluating a deployment

Use offline evaluation to compare candidates before release. After deployment, monitor quality alongside p95 latency, failure rate, token use, and cost. Pair automated scorers with human review on examples where the business impact is high.

| Topic | Reference |
| --- | --- |
| Batch text generation in SQL with ai_query | [Microsoft Learn • ai_query function](https://learn.microsoft.com/en-us/azure/databricks/sql/language-manual/functions/ai_query) |
| Endpoint access and permissions | [Microsoft Learn • Manage serving endpoint permissions](https://learn.microsoft.com/en-us/azure/databricks/security/auth/access-control/) |
| Endpoint identity and access to Unity Catalog resources | [Microsoft Learn • Access Databricks resources from a serving endpoint](https://learn.microsoft.com/en-us/azure/databricks/machine-learning/model-serving/store-env-variable-model-serving) |
| Use judges and identify when a reference answer is needed | [Microsoft Learn • Built-in LLM judges](https://learn.microsoft.com/en-us/azure/databricks/mlflow3/genai/eval-monitor/concepts/judges/) |
| Define a custom scorer for business rules | [MLflow • Custom scorers](https://mlflow.org/docs/latest/genai/eval-monitor/scorers/custom/) |
| Evaluate production traffic and surface regressions | [Microsoft Learn • GenAI monitoring](https://learn.microsoft.com/en-us/azure/databricks/mlflow3/genai/eval-monitor/production-monitoring) |
| Collect payloads and monitor deployed model or agent traffic | [Microsoft Learn • Inference tables](https://learn.microsoft.com/en-us/azure/databricks/ai-gateway/inference-tables) |
| Rate limits, guardrails, and usage tracking | [Microsoft Learn • Unity Gateway](https://learn.microsoft.com/en-us/azure/databricks/ai-gateway/) |
| Track platform usage and investigate cost | [Microsoft Learn • Billable usage system table](https://learn.microsoft.com/en-us/azure/databricks/admin/system-tables/billing) |
| Break down gateway traffic and model usage | [Microsoft Learn • Track model usage](https://learn.microsoft.com/en-us/azure/databricks/ai-gateway/usage-tracking) |

**Self-check** — The overnight ticket backlog can wait, but an interactive support request needs an immediate response. Pick a deployment for each workload. Name one authorization check, one quality measure, and one operational metric for the interactive path.

## Day 4 — Enterprise applications, capstone, and certification

Build a Northstar support assistant that routes tickets and answers policy questions from authorized evidence. Test grounded answers, abstentions, and access filtering, then review the exam guide.

### Enterprise applications and architecture

| Topic | Reference |
| --- | --- |
| Enterprise case study · internal colleague support | [Databricks customer story • Co-op](https://www.databricks.com/customers/co-op) |
| Enterprise case study · technical service operations | [Databricks engineering blog • Mazda](https://www.databricks.com/blog/legacy-lakehouse-how-mazda-accelerated-genai-technical-service-operations) |
| Enterprise patterns and RAG architecture | [Microsoft Learn • Retrieval-augmented generation](https://learn.microsoft.com/en-us/azure/databricks/agents/retrieval-augmented-generation) |

### Capstone — preparation, retrieval, and generation

| Topic | Reference |
| --- | --- |
| Policy document preparation and chunking | [Microsoft Learn • Prepare data for RAG](https://learn.microsoft.com/en-us/azure/databricks/agents/tutorials/ai-cookbook/quality-data-pipeline-rag) |
| TF-IDF keyword retrieval baseline | [scikit-learn • TfidfVectorizer](https://scikit-learn.org/stable/modules/generated/sklearn.feature_extraction.text.TfidfVectorizer.html) |
| Normalize prompts, require evidence, and handle missing answers | [Microsoft Learn • Prompt engineering techniques](https://learn.microsoft.com/en-us/azure/foundry/openai/concepts/prompt-engineering) |
| Apply audience access controls before generating | [Microsoft Learn • Unity Catalog row filters and column masks](https://learn.microsoft.com/en-us/azure/databricks/data-governance/unity-catalog/filters-and-masks/) |
| Trace router, retrieval, and generation | [MLflow • Tracing for GenAI](https://mlflow.org/docs/latest/genai/tracing/) |
| Evaluate answer quality, retrieval, and groundedness | [Microsoft Learn • TruLens evaluation scorers](https://learn.microsoft.com/en-us/azure/databricks/mlflow3/genai/eval-monitor/third-party-scorers/trulens) |

### Optional capstone extension — managed retrieval

Use the same acceptance questions for both retrieval implementations. Compare recall at k and latency, and verify that audience filtering happens before retrieved text reaches the generation prompt.

| Topic | Reference |
| --- | --- |
| Managed AI Search and semantic retrieval extension | [Microsoft Learn • Databricks AI Search](https://learn.microsoft.com/en-us/azure/databricks/ai-search/ai-search) |
| Delta Change Data Feed for the applicable index configuration | [Microsoft Learn • Use Delta Lake change data feed](https://learn.microsoft.com/en-us/azure/databricks/tables/features/change-data-feed) |
| Create or sync a Delta Sync index | [Microsoft Learn • Create AI Search endpoints and indexes](https://learn.microsoft.com/en-us/azure/databricks/ai-search/create-ai-search) |
| Query the index and apply audience filters | [Microsoft Learn • Query an AI Search index](https://learn.microsoft.com/en-us/azure/databricks/ai-search/query-ai-search) |
| Compare document Q&A with tool-using agents | [Microsoft Learn • Author an AI agent](https://learn.microsoft.com/en-us/azure/databricks/agents/custom-agents/author-agent) |

### Additional reading — document preparation and retrieval quality

For the policy assistant, preserve section headings, policy version, and access metadata when you make chunks. Check whether the correct passage reaches the top results before evaluating the answer. The exam guide uses the term **Vector Search** for the capability documented as **AI Search** in current Azure documentation.

| Topic | Reference |
| --- | --- |
| Extract text from PDFs, images, and office documents | [Microsoft Learn • ai_parse_document](https://learn.microsoft.com/en-us/azure/databricks/sql/language-manual/functions/ai_parse_document) |
| Compare fixed, recursive, and document-aware chunking | [LangChain • Text splitters](https://docs.langchain.com/oss/python/integrations/splitters) |
| Measure retrieval quality using ranked results | [Sentence Transformers • Information retrieval evaluator](https://www.sbert.net/docs/package_reference/sentence_transformer/evaluation.html) |
| Compare keyword, semantic, and hybrid search and apply reranking | [Microsoft Learn • Query an AI Search index](https://learn.microsoft.com/en-us/azure/databricks/ai-search/query-ai-search) |

### Additional reading — chains, agents, and deployment

A chain can follow fixed steps to retrieve a policy and draft an answer. A tool-using agent can choose among approved actions or data sources. For example, it can query structured ticket statistics through Genie and retrieve a policy through a knowledge assistant. Decide how to validate tool inputs, persist state, and promote changes before going live.

| Topic | Reference |
| --- | --- |
| Build deterministic chains and tool-using agents | [LangChain • Agents](https://docs.langchain.com/oss/python/langchain/agents) |
| Define governed tools and choose managed, external, or custom MCP | [Microsoft Learn • MCP on Databricks](https://learn.microsoft.com/en-us/azure/databricks/agents/mcp-tools/) |
| Choose Knowledge Assistant, Information Extraction, or Multiagent Supervisor | [Microsoft Learn • Agent Bricks](https://learn.microsoft.com/en-us/azure/databricks/agents/concepts/) |
| Use Genie to answer governed questions over structured data | [Microsoft Learn • What is Genie?](https://learn.microsoft.com/en-us/azure/databricks/genie/) |
| Persist intermediate agent state and chat history | [Microsoft Learn • Agent memory](https://learn.microsoft.com/en-us/azure/databricks/agents/custom-agents/stateful-agents) |
| Build a user-facing interface and manage app authorization | [Microsoft Learn • Databricks Apps](https://learn.microsoft.com/en-us/azure/databricks/dev-tools/databricks-apps/) |
| Deploy across environments and test application components | [Microsoft Learn • Declarative Automation Bundles](https://learn.microsoft.com/en-us/azure/databricks/dev-tools/bundles/) |
| Stage and validate governed tools | [Microsoft Learn • Unity Catalog functions as agent tools](https://learn.microsoft.com/en-us/azure/databricks/agents/custom-agents/create-custom-tool) |

### Additional reading — governance and human feedback

Authorize access before retrieval, use the caller's identity to enforce data permissions, mask sensitive fields where appropriate, and capture reviewer feedback on ambiguous or incorrect answers.

| Topic | Reference |
| --- | --- |
| Identify data that needs anonymization, masking, or exclusion | [Microsoft Learn • ai_mask](https://learn.microsoft.com/en-us/azure/databricks/sql/language-manual/functions/ai_mask) |
| Recognize prompt injection and protect tool access | [OWASP • Prompt Injection](https://genai.owasp.org/llmrisk/llm01-prompt-injection/) |
| Check dataset sources and license metadata before use | [Hugging Face • Dataset cards](https://huggingface.co/docs/hub/datasets-cards) |
| Collect reviewer feedback and use it to improve evaluation | [MLflow • Human feedback](https://mlflow.org/docs/latest/genai/assessments/feedback/) |

### Certification preparation

| Topic | Reference |
| --- | --- |
| Certification objectives and official exam guide | [Databricks • Generative AI Engineer Associate](https://www.databricks.com/learn/certification/genai-engineer-associate) |
| Exam syllabus and official practice questions | [Databricks • Exam guide (PDF)](https://www.databricks.com/sites/default/files/2026-03/Databricks-Certified-Generative-AI-Engineer-Associate-Exam-Guide-Mar26.pdf) |

#### Exam domains mapped to the training

| Exam domain | Where to study | What to be able to do |
| --- | --- | --- |
| 1. Design Applications | Days 1 and 4 | Turn a business goal into inputs, outputs, and ordered steps. Choose between a prompt, chain, retrieval workflow, and Agent Bricks capability. |
| 2. Data Preparation | Days 1 and 4 | Choose and parse source files, remove noise, chunk by document structure, store the results in governed Delta tables, and assess retrieval and reranking. |
| 3. Application Development | Days 1, 2, and 4 | Compare models and embedding limits, improve prompts, use model cards, choose a framework, and use MLflow traces to diagnose a chain or agent. |
| 4. Assembling and Deploying Applications | Days 2–4 | Package a model or chain with its dependencies and signature, register it in Unity Catalog, query an index, choose serving or batch scoring, and manage tools, app state, and releases. |
| 5. Governance | Days 1, 3, and 4 | Set resource permissions, enforce document access, check licenses, mask sensitive data, and defend the workflow against untrusted instructions. |
| 6. Evaluation and Monitoring | Days 2–4 | Compare models with consistent datasets, choose judges and custom scorers, collect feedback, and track production traffic, quality, latency, and cost. |

#### Scenario practice

| Scenario | Expected approach |
| --- | --- |
| The operations team wants markdown summaries for people and machine-readable categories for dashboards. What would you design? | Specify the human and machine outputs separately. For the dashboard path, ask for a structured schema and validate categories before writing records to Delta. |
| The policy retriever misses the right procedure when a question uses a product acronym. What would you change first? | Keep a labeled query set, inspect chunk boundaries and metadata, then compare keyword, semantic, and hybrid retrieval. Evaluate recall at k before and after reranking. |
| The correct passage reaches the model, but its answer cites the wrong policy. Where would you inspect the failure? | Inspect the generation prompt and source IDs in the trace. Score citation validity and groundedness separately from retrieval, and route unsupported answers to abstention. |
| How would you deploy a new router version while preserving a quick rollback? | Validate the input/output signature, register the tested model version, deploy with a controlled traffic change, and keep the prior version available. Use scheduled batch inference for backlogs. |
| A user requests a restricted policy and asks the agent to ignore its access rules. What prevents disclosure? | Enforce access controls at retrieval using verified identity, restrict tool permissions, mask sensitive fields as appropriate, and treat user and retrieved text as untrusted. |
| The support assistant becomes more expensive and slower after release. What would you inspect? | Compare request volume, tokens per request, p95 latency, errors, and model usage. Use traces and sampled production requests to locate the expensive step, then verify quality against the same evaluation cases. |

After attempting the scenarios, use the official exam guide's sample questions to check your reasoning. Reopen the certification page before booking to confirm the active exam guide.
