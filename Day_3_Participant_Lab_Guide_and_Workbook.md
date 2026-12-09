# Azure Databricks GenAI — Day 3 Participant Lab Guide and Workbook

**Model evaluation, deployment, and inference**

Today you’ll take the Northstar ticket router from Day 2, compare its results with the frozen baseline, reload the packaged model, and test its inference interface. If your workspace supports custom Model Serving, you’ll also publish and query an endpoint. Keep today’s evidence for Day 4.

## Session plan

| Time | Lab | What you’ll produce |
| --- | --- | --- |
| 00:00–00:50 | 3.1 · Evaluate the candidate | Baseline and tuned metrics with a promotion decision |
| 00:50–01:47 | 3.2 · Validate and register | Model URI, signature, and registered version if available |
| 01:47–01:57 | Break | |
| 01:57–03:02 | 3.3 · Deploy and query | Three acceptance results and one rejected request |
| 03:02–03:50 | 3.4 · Monitor and plan rollback | Timing observations and a rollback plan |
| 03:50–04:00 | Handoff | Model details, test evidence, and any workspace blocker |

## Before you start

- Open your Day 2 fine-tuning notebook or experiment. Bring the **baseline run ID**, **tuned run ID**, and **logged model URI** printed by the FLAN-T5 Base packaging cell. If your earlier runs used Small, rerun Day 2 with Base and use the new IDs and URI together. The model URI normally starts with `models:/`. Copy the full value.
- Create a Python notebook named `D03_Evaluate_and_Serve` in the same workspace as your Day 2 work. Attach approved compute with the Day 2 libraries available. Run the Python cells in order.
- For registration, use the **Unity Catalog catalog and schema you used for Day 2**. Each participant is working in a separate workspace, so names can differ. If your Day 2 table was `my_workspace_catalog.day2.northstar_tickets`, your Day 3 registered model name can be `my_workspace_catalog.day2.northstar_router`.
- If you haven’t logged a Day 2 model, finish the Day 2 packaging cell or use an instructor-approved candidate that your workspace can access. Run IDs and logged model URIs from another workspace are usable only when your account has access to those artifacts.

**Two ways to complete the lab.** Use the endpoint path if registration and custom Model Serving are available. If either is blocked, run the same acceptance cases against the logged model in the notebook and follow the instructor’s live HTTP demo. This lab uses the Day 2 packaged router and does not depend on Playground or the built-in `system.ai` models.

### Install and verify notebook dependencies

Run the import and version check first. Prefer the environment you used on Day 2 so the packaged model's requirements match. Use the approved ML runtime when the imports already work. On approved CPU compute, run the CPU-only Torch install only if Torch is missing. On GPU compute, use the trainer-approved Torch build. Run the package install if imports fail, restart Python once, and rerun the version check. See [Databricks notebook-scoped libraries](https://learn.microsoft.com/en-us/azure/databricks/libraries/notebooks-python-libraries).

```python
%pip install torch --index-url https://download.pytorch.org/whl/cpu
```

```python
%pip install "mlflow>=3,<4" pandas "transformers>=4.57,<5" sentencepiece
```

```python
# Restart once after installing so imports use the updated environment.
dbutils.library.restartPython()
```

```python
# Verify the packages before loading the packaged FLAN-T5 Base model.
from importlib.metadata import version
import mlflow
import pandas
import sentencepiece
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
for package in ("torch", "transformers", "sentencepiece", "pandas", "mlflow"):
    print(package, version(package))
assert int(mlflow.__version__.split(".")[0]) >= 3, "Use MLflow 3."
```

**Expected:** All listed versions print. If MLflow reports a mismatch when loading the model, switch to the Day 2 environment or inspect the requirements saved with the model using the optional cell before reloading.

## Lab 3.1 — Compare the frozen baseline and the LoRA candidate

### Cell 1 — Read your Day 2 MLflow runs

Replace both values with your actual IDs. If you use instructor results, identify them as such in your notes.

```python
import mlflow
import pandas as pd
from mlflow import MlflowClient

RUN_IDS = {
    "Frozen baseline": "<paste your baseline run ID>",
    "LoRA candidate": "<paste your tuned run ID>",
}

# Fetch the tracked run metrics and checkpoint from MLflow.
client = MlflowClient(tracking_uri=mlflow.get_tracking_uri())
metric_keys = ("accuracy", "macro_f1", "valid_rate")
comparison = []

for label, run_id in RUN_IDS.items():
    assert not run_id.startswith("<"), "Replace both run-ID placeholders."
    run = client.get_run(run_id)
    metrics = run.data.metrics
    assert all(key in metrics and 0 <= metrics[key] <= 1 for key in metric_keys), metrics
    comparison.append({
        "model": label,
        "run_id": run_id,
        "base": run.data.params.get("base"),
        **{key: metrics.get(key) for key in metric_keys},
    })

assert len(comparison) == 2 and RUN_IDS["Frozen baseline"] != RUN_IDS["LoRA candidate"]
assert comparison[0]["base"] and comparison[0]["base"] == comparison[1]["base"], comparison
display(pd.DataFrame(comparison))
print("Validated two distinct runs with the same checkpoint and comparable metrics")
```

Use the same six development cases for both models. **Accuracy** measures exact matches with the expected routes. **Macro F1** gives each route equal weight. **Valid-label rate** measures how often the raw model output matches an allowed route. For example, `email` is a valid label but a wrong answer for an MFA ticket. If a metric check fails, open the run in **Experiments** and confirm the ID belongs to a completed Day 2 run with all three metrics.

**Record your decision.** Would you promote the tuned model, keep the baseline, or collect more evidence? Give a reason based on the metrics and one raw prediction. For the remaining labs, use the packaged Day 2 candidate so everyone can test the same interface.

### Choose how to deliver predictions

| Workload | Deployment choice |
| --- | --- |
| Route a ticket while the user waits | Online serving through a custom endpoint |
| Route a nightly backlog | Scheduled notebook or batch job |
| Prove the model works when serving is unavailable | Notebook inference with the packaged model |

## Lab 3.2 — Reload, validate, and register

A **logged model URI** locates the packaged MLflow artifact. A **registered model version** gives that artifact a numeric version under a Unity Catalog model name. The **model signature** describes the input and output.

### Optional — Check the model's packaged requirements

Run this if the library versions differ from Day 2. Use the output to match packages on the approved compute, then rerun the dependency check before loading the model. See [MLflow model dependencies](https://mlflow.org/docs/latest/api_reference/python_api/mlflow.pyfunc.html#mlflow.pyfunc.get_model_dependencies).

```python
# Read the exact package requirements saved by Day 2 if environment versions differ.
from pathlib import Path
import mlflow

model_uri = "<paste the Day 2 logged model URI>"
requirements_path = mlflow.pyfunc.get_model_dependencies(model_uri, format="pip")
print(Path(requirements_path).read_text(encoding="utf-8"))
```

### Cell 2 — Reload the logged artifact and check its interface

Replace `DAY2_MODEL_URI` with the exact URI printed on Day 2. The model accepts a Pandas DataFrame with a string column named `ticket_text` and returns one `route` per row.

```python
DAY2_MODEL_URI = "<paste the full logged model URI from Day 2>"

# Load the artifact that includes the trained router and its signature.
assert not DAY2_MODEL_URI.startswith('<'), 'Set the real logged model URI.'
router = mlflow.pyfunc.load_model(DAY2_MODEL_URI)
signature = router.metadata.signature
assert signature is not None
assert signature.inputs.input_names() == ["ticket_text"]
assert signature.outputs.input_names() == ["route"]
print("Signature:", signature)

sample = pd.DataFrame({"ticket_text": ["VPN will not accept MFA"]})
prediction = router.predict(sample)
assert list(prediction.columns) == ["route"]
assert len(prediction) == len(sample)
assert prediction.iloc[0]["route"] in {"access", "email", "hardware", "manual_review"}
display(prediction)
```

**Checkpoint.** Capture the signature and prediction. If you can reload and score here, you can complete the notebook path even if registration or serving is blocked.

### Cell 3 — Register one version in Unity Catalog

Use the same catalog and schema as Day 2 or another assigned writable schema. Registering a new model requires `USE CATALOG`, `USE SCHEMA`, and `CREATE MODEL` on the relevant parent objects. Creating a version of an existing model requires the appropriate rights on that model. Follow the [Unity Catalog model lifecycle guide](https://learn.microsoft.com/en-us/azure/databricks/machine-learning/manage-model-lifecycle/).

```python
CATALOG = "replace_with_your_catalog"
SCHEMA = "replace_with_your_schema"
REGISTERED_NAME = f"{CATALOG}.{SCHEMA}.northstar_router"

# Register one version in the Unity Catalog model registry.
mlflow.set_registry_uri("databricks-uc")
registered = mlflow.register_model(DAY2_MODEL_URI, REGISTERED_NAME)
REGISTERED_VERSION = registered.version
registry = MlflowClient(registry_uri="databricks-uc")
saved_version = registry.get_model_version(REGISTERED_NAME, REGISTERED_VERSION)
assert str(saved_version.version) == str(REGISTERED_VERSION)

print("Registered model:", REGISTERED_NAME)
print("Version:", REGISTERED_VERSION)
```

Run registration once for this artifact. Rerunning it can create another version. In **Catalog → your catalog → your schema → Models**, open the registered model and record its numeric version.

**Optional alias exercise.** If you own the model or have permission to manage its aliases, use this cell. An alias is a label that can move between versions. In the next lab, deploy the numeric version you recorded.

```python
# Point the owned candidate alias to the version just registered.
registry = MlflowClient(registry_uri="databricks-uc")
registry.set_registered_model_alias(
    REGISTERED_NAME, "candidate", REGISTERED_VERSION
)
resolved_version = registry.get_model_version_by_alias(REGISTERED_NAME, "candidate").version
assert str(resolved_version) == str(REGISTERED_VERSION)
print("Candidate alias resolves to:", resolved_version)
```

If registration fails, save the error and continue to the notebook acceptance test in Lab 3.3. Keep using the `router` loaded in Cell 2.

## Lab 3.3 — Deploy and test the inference interface

### Endpoint path — Create and query a custom endpoint

1. In Databricks, open **Serving → Create serving endpoint**.
2. Enter a name such as `northstar-router-s01`. Select **your Unity Catalog model** as the served entity and choose the **numeric version** printed in Cell 3.
3. Use the smallest approved CPU configuration. Send 100% of traffic to that version. Enable **Scale to zero** for the lab if your trainer approves and the option is available.
4. Create the endpoint and wait for **Ready**. If the build fails, inspect the build logs and switch to notebook inference so you can continue.
5. Open **Query endpoint**, paste this JSON, and send the request. For screenshots and detailed steps, see [Create and manage custom serving endpoints](https://learn.microsoft.com/en-us/azure/databricks/machine-learning/model-serving/create-manage-serving-endpoints) and [Query a custom serving endpoint](https://learn.microsoft.com/en-us/azure/databricks/machine-learning/model-serving/score-custom-model-endpoints).

```json
{
  "dataframe_split": {
    "columns": ["ticket_text"],
    "data": [
      ["My MFA enrollment link expired"],
      ["A mail delivery receipt never arrived"],
      ["The USB mouse cable is damaged"]
    ]
  }
}
```

Check the response for three predictions in request order. Compare them with `access`, `email`, and `hardware`. A successful HTTP response can still contain an incorrect route. For the rejection check, resend the same request with `"columns": ["message"]`. Capture the error, then restore `ticket_text`.

### Cell 4 — Run the same acceptance cases in the notebook

Run this even if you deployed an endpoint. If you used both paths, compare the result for each ticket. If serving is unavailable, this is your acceptance run.

```python
from time import perf_counter

acceptance = pd.DataFrame({
    "ticket_text": [
        "My MFA enrollment link expired",
        "A mail delivery receipt never arrived",
        "The USB mouse cable is damaged",
    ],
    "expected": ["access", "email", "hardware"],
})

# Send only the contract column and retain expected labels for evaluation.
request = acceptance[["ticket_text"]]
start = perf_counter()
result = router.predict(request)
elapsed_ms = (perf_counter() - start) * 1000

allowed_routes = {"access", "email", "hardware", "manual_review"}
assert list(result.columns) == ["route"]
assert len(result) == len(request)
assert set(result["route"]) <= allowed_routes

report = acceptance.assign(predicted=result["route"].tolist())
report["correct"] = report["expected"] == report["predicted"]
display(report)
print(f"Exact matches: {report['correct'].sum()}/{len(report)}")
print(f"Notebook batch time: {elapsed_ms:.1f} ms")
```

`manual_review` is a supported fallback produced by the Day 2 wrapper. Count it as contract-valid and compare it against the expected route for accuracy.

### Optional endpoint response validation

After Cell 4, use this only if you queried a custom serving endpoint. Paste the successful JSON response from the UI into the string below.

```python
# Paste the raw JSON response string from the successful Serving UI request.
import json

endpoint_response = json.loads('''<paste the raw endpoint response JSON>''')
served_predictions = pd.DataFrame(endpoint_response["predictions"])
assert list(served_predictions.columns) == ["route"]
assert len(served_predictions) == len(acceptance)
assert set(served_predictions["route"]) <= allowed_routes
display(acceptance.assign(predicted=served_predictions["route"].tolist()))
```

**Expected:** Three predictions in request order. A valid output label can still be incorrect for its ticket.

### Cell 5 — Try the wrong column in the notebook

```python
from mlflow.exceptions import MlflowException

# Rename the required column to verify that bad input is rejected.
invalid_request = request.rename(columns={"ticket_text": "message"})
try:
    router.predict(invalid_request)
except MlflowException as error:
    print(f"Rejected as expected: {error}")
else:
    raise AssertionError("The wrong-column input was accepted. Check the model signature.")
```

**Checkpoint.** Keep the three expected and actual routes, one valid request outcome, and one invalid request outcome. Label each result **endpoint** or **notebook**.

## Lab 3.4 — Observe latency and plan rollback

1. **Measure the same request repeatedly.** If you have an endpoint, send the same three-row payload five times after the first successful response. Record five warm request times in milliseconds using the same timing method. Keep the first response after confirmed scale-to-zero separate if you observed one. Record the median and maximum of the warm measurements.
2. **Notebook path.** If you couldn’t deploy, rerun the same notebook batch and record notebook timings. These are local inference measurements. Use the trainer’s example to discuss endpoint cold starts.
3. **Choose what to monitor.** Record requests per minute, latency, error rate, and `manual_review` rate. If the last rate rises, inspect approved anonymized examples to see whether ticket wording changed or the model started returning unexpected labels. Five requests are an exercise sample, so report the observed median and maximum.
4. **Plan rollback.** Write down the current deployed version, a known-good previous version if available, and the condition that would trigger rollback. For example, if the new version repeatedly routes MFA tickets to `email`, restore traffic to the approved previous version and rerun the acceptance payload. Change endpoint traffic only on your approved lab endpoint and only when a known-good version exists. An alias change alone leaves an endpoint pinned to its deployed numeric version.

### Cell 6 — Record a repeatable notebook timing sample

```python
# Warm up once, then time five identical notebook requests in milliseconds.
from statistics import median
from time import perf_counter

router.predict(request)
warm_ms = []
for _ in range(5):
    start = perf_counter()
    prediction = router.predict(request)
    warm_ms.append((perf_counter() - start) * 1000)
    assert len(prediction) == len(request)
assert len(warm_ms) == 5 and all(ms >= 0 for ms in warm_ms)
print(f"Notebook median: {median(warm_ms):.1f} ms | max: {max(warm_ms):.1f} ms")
```

**Expected:** The cell prints a median and maximum over five warm notebook calls. Record endpoint measurements separately if you have them.

| Symptom | First check |
| --- | --- |
| Logged model fails to load | Verify the exact URI, workspace access, and the Day 2 package versions on your notebook compute. |
| Permission error registering the model | Check the catalog/schema name and model creation or version permissions. |
| Permission error querying an endpoint | Check the active workspace identity and the endpoint’s **Can Query** permission. |
| Endpoint build fails | Open the build logs and inspect dependency or artifact errors. Continue with notebook inference while investigating. |
| Request rejected or routed incorrectly | Compare the JSON with the signature and check `ticket_text`. If the contract passes, compare the prediction with the expected route. |

## Day 4 handoff

Save these in your notebook or lab notes:

- [ ] Baseline and tuned MLflow run IDs and your promotion decision
- [ ] Day 2 logged model URI and registered model name/version, if available
- [ ] Endpoint name or notebook inference fallback
- [ ] Expected versus actual results for the three tickets and one rejected request
- [ ] Timing observations, a monitoring signal, and a rollback condition

Keep your training endpoint only if the instructor confirms you’ll use it for Day 4. After the capstone, delete your own lab endpoint from **Serving** if the instructor confirms it is no longer needed.

## References

- [Unity Catalog model lifecycle and model registration](https://learn.microsoft.com/en-us/azure/databricks/machine-learning/manage-model-lifecycle/)
- [Create and manage custom serving endpoints](https://learn.microsoft.com/en-us/azure/databricks/machine-learning/model-serving/create-manage-serving-endpoints)
- [Query a custom serving endpoint](https://learn.microsoft.com/en-us/azure/databricks/machine-learning/model-serving/score-custom-model-endpoints)
- [Monitor and diagnose serving endpoints](https://learn.microsoft.com/en-us/azure/databricks/machine-learning/model-serving/monitor-diagnose-endpoints)
