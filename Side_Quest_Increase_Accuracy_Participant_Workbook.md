# Side Quest Increase Accuracy

**Azure Databricks GenAI · Day 2 extension · Participant workbook**

Train a second Northstar ticket router with more labeled tickets stored in a Delta table. Compare it with a 15-ticket control using the **same FLAN-T5 Base checkpoint, prompt, LoRA settings, and evaluation tickets**.

Your earlier accuracy of about **0.67** corresponds to **4 of 6** correct if it came from the Day 2 development set. One more correct ticket would move that score to **5 of 6**, or about **0.83**. More labeled data can help when it covers mistakes the model makes. The test results will show whether it helped here.

## 1. Prepare the notebook

Create a Python notebook named `D02_Side_Quest_Increase_Accuracy`. Attach your **4-vCPU, 16 GB CPU compute**, and use your writable Unity Catalog schema from Day 2. This exercise uses FP32, a batch size of three, short ticket text, and only one model in memory at a time. The two training runs perform **15 and 45 optimizer steps**. Watch the epoch output and allow time for the first checkpoint download. A serving endpoint and GPU are unnecessary for this exercise.

Run each block in its own cell. If you already have a working CPU PyTorch installation, skip the Torch install. Use the pinned Transformers and PEFT versions below for the Day 2 T5 generation compatibility check.

```python
%pip install torch --index-url https://download.pytorch.org/whl/cpu
```

```python
%pip install "transformers==4.57.6" "peft==0.18.1" sentencepiece pandas scikit-learn "mlflow>=3,<4"
```

```python
# Run once after installing, before loading any model objects.
dbutils.library.restartPython()
```

```python
# Verify the exact T5/PEFT pair and limit Torch to the available CPU cores.
from importlib.metadata import version
import mlflow
import pandas as pd
import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, T5ForConditionalGeneration, set_seed

assert version("transformers") == "4.57.6"
assert version("peft") == "0.18.1"
assert int(mlflow.__version__.split(".")[0]) >= 3
assert hasattr(T5ForConditionalGeneration, "_prepare_encoder_decoder_kwargs_for_generation")
torch.set_num_threads(4)
print("Dependencies ready | Torch CPU threads:", torch.get_num_threads())
```

## 2. Build the labeled Delta table

Use one consistent label policy. **`access`** covers login, passwords, and MFA. **`email`** covers mailbox and message delivery problems after sign-in. **`hardware`** covers physical device problems. Route by the failure described. For example, an authenticator failure while opening webmail is `access`.

| Split | Rows | Purpose |
| --- | ---: | --- |
| `train` with `core15` | 15 | Recreate the small training set as a control |
| `train` with `extra30` | 30 | Add varied cases and boundary examples |
| `validation` | 6 | Compare with the original Day 2 development questions |
| `test` | 18 | Compare the two models once after finalizing this run |

### Cell 1 — Define the synthetic tickets

```python
LABELS = ["access", "email", "hardware"]

# Keep the original 15 training examples in the control cohort.
core15 = {
    "access": [
        "SSO keeps asking me to authenticate", "Lost my MFA device",
        "Login locked after failed attempts", "Reset my account password",
        "VPN says my credentials are invalid",
    ],
    "email": [
        "Messages stuck in outbox", "Shared mailbox is missing",
        "Mail bounces back to the sender", "Inbox stopped syncing",
        "Unable to open an attachment in webmail",
    ],
    "hardware": [
        "USB keyboard stopped responding", "Laptop fan rattles",
        "Docking station has no power", "Screen has vertical lines",
        "The laptop charger cable broke",
    ],
}

# Add 10 examples per route with varied wording and some ambiguous keywords.
extra30 = {
    "access": [
        "Webmail opens but the one-time sign-in code expires before I can use it",
        "I changed phones and cannot approve my company sign-in",
        "My employee portal rejects a newly reset password",
        "Single sign-on returns me to the login page as soon as I submit it",
        "The remote access gateway asks me to register a security key I do not have",
        "I can reach email in my browser but my login approval keeps timing out",
        "A new starter can open the sign-in screen but the account is disabled",
        "The reset link says it has already been used",
        "The VPN login reaches a recovery-code screen and I have no recovery codes",
        "My account is suspended after entering the wrong password several times",
    ],
    "email": [
        "I can sign in to webmail but external replies are being returned as undeliverable",
        "The message sits in drafts even after I click send",
        "Our finance shared mailbox stopped receiving supplier messages",
        "My team distribution list is missing some recipients",
        "An attachment is missing from a message I received",
        "Messages arrive in webmail but the desktop mail client shows an empty inbox",
        "I am logged in but the mailbox says it is over quota",
        "Replies from one partner keep landing in junk",
        "A scheduled email never left the sending queue",
        "While connected to VPN I can open my inbox but cannot send to a customer",
    ],
    "hardware": [
        "My laptop shuts off as soon as I unplug the power cable",
        "The camera image cuts out when I move the broken USB connector",
        "The display flickers when the monitor cable is moved",
        "The charger plug is bent and will not fit the laptop",
        "The underside of the laptop is unusually hot and the fan grinds",
        "The headset cannot produce sound on either of two computers",
        "A few keyboard keys are physically stuck after a spill",
        "The docking station power indicator stays dark with a working outlet",
        "The laptop hinge is cracked and the lid no longer closes",
        "The smart-card reader connector is loose and disconnects when touched",
    ],
}

# Reuse Day 2 development examples only for validation.
validation = {
    "access": ["Authenticator push never arrives", "Account locked after password changes"],
    "email": [
        "Sent mail never reaches my colleague",
        "Calendar invite fails to send from mailbox",
    ],
    "hardware": ["Touchpad clicks fail intermittently", "External monitor loses power"],
}

# Keep these tickets out of training and prompt examples.
test = {
    "access": [
        "I cannot enter the staff site because my security verification was denied",
        "The mailbox app asks for a password and says my credentials are invalid",
        "My emergency sign-in passcode has expired",
        "The portal rejects my login after my account was reactivated",
        "The login screen never receives my approval from the authenticator",
        "I need to enroll a replacement badge before I can sign in",
    ],
    "email": [
        "I can access my account but an invoice email is stuck in the send queue",
        "A colleague gets a delivery failure when writing to our group inbox",
        "Incoming messages are being held in quarantine instead of reaching my mailbox",
        "The mail client says my mailbox storage is full",
        "Only my web inbox shows the latest replies and the mobile inbox is stale",
        "Customers cannot receive attachments sent from our sales mailbox",
    ],
    "hardware": [
        "My screen has a dark patch after I dropped the laptop",
        "The USB plug on my mouse is cracked and the pointer stops moving",
        "The laptop battery is swollen and the case has started bulging",
        "The built-in camera cable is damaged near the screen hinge",
        "The charger makes intermittent contact at the power socket",
        "The keyboard repeats a letter even when I press its loose key once",
    ],
}
```

### Cell 2 — Save, reload, and validate the dataset

Replace the catalog and schema with the ones where you created the Day 2 ticket table. This cell writes a new side-quest table and checks its contents on reruns. If a conflicting table already exists, use a new table name after inspecting it.

```python
CATALOG = "replace_with_your_catalog"
SCHEMA = "replace_with_your_schema"
TABLE = f"`{CATALOG}`.`{SCHEMA}`.northstar_accuracy_sidequest_v1"

# Stable IDs, split, and source cohort make the training selection reproducible.
rows = []
for split, cohort, samples in [
    ("train", "core15", core15), ("train", "extra30", extra30),
    ("validation", "validation", validation), ("test", "test", test),
]:
    for label in LABELS:
        for number, ticket in enumerate(samples[label], 1):
            rows.append((f"{cohort}-{label}-{number:02d}", ticket, label, split, cohort))

columns = ["ticket_id", "ticket_text", "expected_route", "split", "cohort"]
spark.createDataFrame(rows, columns).write.format("delta").mode("ignore").saveAsTable(TABLE)
data = spark.table(TABLE).select(*columns).orderBy("ticket_id").toPandas()

# Recheck the persisted fixture and catch duplicate text or split leakage.
assert len(data) == data["ticket_id"].nunique() == 69
assert set(data.itertuples(index=False, name=None)) == set(rows)
normalized_text = data["ticket_text"].str.strip().str.lower()
assert normalized_text.is_unique
assert data.groupby("split").size().to_dict() == {"train": 45, "validation": 6, "test": 18}
assert (data.groupby(["cohort", "expected_route"]).size()
        .unstack(fill_value=0).loc["extra30", LABELS] == 10).all()
display(data.groupby(["split", "expected_route"]).size().unstack(fill_value=0).reset_index())
print("Validated labeled dataset:", TABLE)
```

**Expected:** 69 unique rows. The split table shows **15 training**, **2 validation**, and **6 test** tickets per route. Before training, review the extra tickets and confirm the labels. Exact duplicate checks cannot detect near-duplicate wording or incorrect labels.

## 3. Train two adapters from the same checkpoint

The control recreates training on the original 15 examples. The expanded model trains on all 45. Both use three epochs and the Day 2 LoRA settings. This compares two practical training recipes. The expanded model also receives more optimizer updates, so this experiment does not isolate the effect of data size alone.

### Cell 3 — Define scoring and the CPU training loop

```python
from gc import collect
from math import isfinite
from pathlib import Path
from tempfile import TemporaryDirectory
from sklearn.metrics import accuracy_score, f1_score

BASE = "google/flan-t5-base"  # Or the instructor's approved FLAN-T5 Base snapshot.
SEED, EPOCHS, BATCH_SIZE, LEARNING_RATE = 42, 3, 3, 5e-4
tok = AutoTokenizer.from_pretrained(BASE)
scratch = TemporaryDirectory(prefix="northstar-accuracy-")
work = Path(scratch.name)

def route_prompt(text):
    return ("Route to access, email, or hardware. Return one label only.\n"
            f"Ticket: {text}\nRoute:")

def encode(texts):
    prompts = [route_prompt(text) for text in texts]
    return tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=96)

def predict_routes(model, tickets):
    # Score small fixed-size batches and keep raw outputs for mistake review.
    model.eval()
    outputs = []
    with torch.inference_mode():
        for start in range(0, len(tickets), BATCH_SIZE):
            inputs = encode(tickets[start:start + BATCH_SIZE])
            generated = model.generate(**inputs, max_new_tokens=8, do_sample=False)
            outputs.extend(tok.batch_decode(generated, skip_special_tokens=True))
    return outputs

def score(gold, raw):
    labels = [text.strip().lower() for text in raw]
    return {
        "accuracy": accuracy_score(gold, labels),
        "macro_f1": f1_score(gold, labels, labels=LABELS, average="macro", zero_division=0),
        "valid_rate": sum(label in LABELS for label in labels) / len(labels),
    }

def train_one(name, training, validation_rows):
    # Start from fresh Base weights and update only the LoRA parameters.
    set_seed(SEED)
    base = AutoModelForSeq2SeqLM.from_pretrained(BASE)
    assert base.config.model_type == "t5" and base.config.d_model == 768
    model = get_peft_model(base, LoraConfig(
        task_type=TaskType.SEQ_2_SEQ_LM,
        r=8, lora_alpha=16, lora_dropout=0.05, target_modules=["q", "v"],
    ))
    trainable = [(name, value) for name, value in model.named_parameters() if value.requires_grad]
    assert trainable and all("lora_" in name for name, _ in trainable)
    optimizer = torch.optim.AdamW([value for _, value in trainable], lr=LEARNING_RATE)
    model.train()
    losses = []

    with mlflow.start_run(run_name=name) as run:
        mlflow.log_params({
            "base": BASE, "table": TABLE, "train_rows": len(training), "epochs": EPOCHS,
            "batch_size": BATCH_SIZE, "lr": LEARNING_RATE, "seed": SEED, "rank": 8,
        })
        for epoch in range(EPOCHS):
            for ids in torch.randperm(len(training)).split(BATCH_SIZE):
                batch = training.iloc[ids.tolist()]
                inputs = encode(batch["ticket_text"].tolist())
                target_ids = tok(batch["expected_route"].tolist(), padding=True,
                                 return_tensors="pt").input_ids
                target_ids[target_ids == tok.pad_token_id] = -100
                optimizer.zero_grad(set_to_none=True)
                loss = model(**inputs, labels=target_ids).loss
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
            mean_epoch_loss = sum(losses[-(len(training) // BATCH_SIZE):]) / (len(training) // BATCH_SIZE)
            mlflow.log_metric("train_epoch_loss", mean_epoch_loss, step=epoch + 1)
            print(f"{name} | epoch {epoch + 1}/{EPOCHS} | loss {mean_epoch_loss:.4f}", flush=True)

        expected_steps = EPOCHS * (len(training) // BATCH_SIZE)
        assert len(losses) == expected_steps and all(isfinite(value) for value in losses)
        predictions = predict_routes(model, validation_rows["ticket_text"].tolist())
        metrics = score(validation_rows["expected_route"].tolist(), predictions)
        mlflow.log_metrics({f"validation_{key}": value for key, value in metrics.items()})
        adapter_dir = work / name
        model.save_pretrained(adapter_dir)
        run_id = run.info.run_id
    return {"run_id": run_id, "adapter_dir": adapter_dir,
            "validation": metrics, "validation_raw": predictions}
```

### Cell 4 — Train sequentially and inspect validation errors

```python
training = data.loc[data["split"] == "train"].reset_index(drop=True)
dev = data.loc[data["split"] == "validation"].reset_index(drop=True)
control_data = training.loc[training["cohort"] == "core15"].reset_index(drop=True)
assert (len(control_data), len(training), len(dev)) == (15, 45, 6)

# Save only adapter weights between runs so both models need not stay in memory.
control = train_one("sidequest-control-15", control_data, dev)
collect()
expanded = train_one("sidequest-expanded-45", training, dev)
collect()

display(pd.DataFrame([control["validation"], expanded["validation"]],
                     index=["control-15", "expanded-45"]).reset_index(names="model"))
display(dev[["ticket_text", "expected_route"]].assign(
    control=control["validation_raw"], expanded=expanded["validation_raw"],
))
```

**Checkpoint:** Both runs print three epoch lines and log validation accuracy, macro F1, and valid-label rate. Inspect one valid-but-wrong prediction. If you change the labeling or training recipe, use validation for iteration and keep the test set sealed until you’ve chosen the recipe.

## 4. Compare once on the same held-out test tickets

Run this after both adapters finish and the training recipe is fixed. A one-label improvement is **1/18**, or about **5.6 percentage points**, on this test. Review errors by route as well as the overall score.

```python
from mlflow import MlflowClient
from sklearn.metrics import classification_report, confusion_matrix

held_out = data.loc[data["split"] == "test"].reset_index(drop=True)
gold = held_out["expected_route"].tolist()
assert len(held_out) == 18

def test_one(run):
    # Reload one adapter at a time on a fresh Base model.
    base = AutoModelForSeq2SeqLM.from_pretrained(BASE)
    candidate = PeftModel.from_pretrained(base, str(run["adapter_dir"]))
    raw = predict_routes(candidate, held_out["ticket_text"].tolist())
    assert len(raw) == len(gold)
    return raw

control_raw = test_one(control)
collect()
expanded_raw = test_one(expanded)
collect()

tracking = MlflowClient()
summary = []
for name, run, predictions in [
    ("control-15", control, control_raw), ("expanded-45", expanded, expanded_raw),
]:
    metrics = score(gold, predictions)
    for key, value in metrics.items():
        tracking.log_metric(run["run_id"], f"test_{key}", value)
    summary.append({"model": name, **metrics})
display(pd.DataFrame(summary))

# Keep invalid predictions visible in the confusion matrix and error review.
decoded = [value.strip().lower() for value in expanded_raw]
predicted = [value if value in LABELS else "invalid" for value in decoded]
matrix_labels = LABELS + ["invalid"]
matrix = confusion_matrix(gold, predicted, labels=matrix_labels)
display(pd.DataFrame(matrix, index=matrix_labels, columns=matrix_labels).reset_index(names="actual"))
print(classification_report(gold, predicted, labels=LABELS, zero_division=0))
display(held_out[["ticket_text", "expected_route"]].assign(
    control_raw=control_raw, expanded_raw=expanded_raw,
))
```

**Decision:** Report the observed improvement, tie, or regression. Prefer the expanded candidate if it improves test accuracy and macro F1 and the per-route errors are acceptable for the exercise. If it regresses, keep the original candidate and add diverse, correctly labeled examples for the routes it confuses. For another round, build a **new held-out test set** before evaluating changes informed by these test results.

**Stretch:** To isolate the effect of more unique examples more closely, run a fresh 15-example control with **nine epochs** instead of three so both models perform 45 steps. Keep the batches, learning rate, seed, and evaluation inputs fixed. Use validation and a fresh test set for the new comparison.

## 5. Carry the winner into Day 3

If the expanded adapter wins and you want to use it in the course, run the following optional cell. It logs a self-contained MLflow router with the same `ticket_text → route` contract. If you keep the original Day 2 model, continue using its existing model URI and run IDs.

```python
from importlib.metadata import version
from mlflow.models import infer_signature

class AccuracyRouter(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        # Load the merged model and tokenizer bundled inside the logged artifact.
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
        checkpoint = context.artifacts["checkpoint"]
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint).eval()

    def predict(self, context, model_input):
        import pandas as pd
        import torch
        prompts = [
            "Route to access, email, or hardware. Return one label only.\n"
            f"Ticket: {text}\nRoute:" for text in model_input["ticket_text"]
        ]
        inputs = self.tokenizer(prompts, return_tensors="pt", padding=True,
                                truncation=True, max_length=96)
        with torch.inference_mode():
            output = self.model.generate(**inputs, max_new_tokens=8, do_sample=False)
        labels = self.tokenizer.batch_decode(output, skip_special_tokens=True)
        clean = [label.strip().lower() for label in labels]
        allowed = {"access", "email", "hardware"}
        return pd.DataFrame({"route": [label if label in allowed else "manual_review"
                                       for label in clean]})

# Merge the selected adapter into Base and save the tokenizer next to the weights.
base = AutoModelForSeq2SeqLM.from_pretrained(BASE)
candidate = PeftModel.from_pretrained(base, str(expanded["adapter_dir"]))
merged = candidate.merge_and_unload().eval()
checkpoint = work / "merged-expanded"
merged.save_pretrained(checkpoint)
tok.save_pretrained(checkpoint)
del candidate, merged, base
collect()

example = pd.DataFrame({"ticket_text": ["The desktop screen hinge has cracked"]})
expected = pd.DataFrame({"route": ["hardware"]})
deps = [f"{package}=={version(package).split('+')[0]}"
        for package in ("torch", "transformers", "sentencepiece", "pandas", "mlflow")]

# Record the Day 3 metric names on both runs for the same six validation tickets.
for run in (control, expanded):
    for name, value in run["validation"].items():
        tracking.log_metric(run["run_id"], name, value)

with mlflow.start_run(run_id=expanded["run_id"]):
    logged = mlflow.pyfunc.log_model(
        name="northstar-router-sidequest",
        python_model=AccuracyRouter(),
        artifacts={"checkpoint": str(checkpoint)},
        signature=infer_signature(example, expected),
        input_example=example, pip_requirements=deps,
    )

loaded = mlflow.pyfunc.load_model(logged.model_uri)
result = loaded.predict(example)
assert list(result.columns) == ["route"] and len(result) == 1
assert result.iloc[0]["route"] in set(LABELS) | {"manual_review"}
display(result)
print("Day 3 model URI:", logged.model_uri)
print("Day 3 control run ID:", control["run_id"])
print("Day 3 candidate run ID:", expanded["run_id"])
```

For the Day 3 comparison, the **control run ID** is the supervised 15-ticket adapter. Rename the comparison label from “Frozen baseline” to “Control adapter (15 tickets)” and use the control and candidate IDs printed together above. They carry the same six-ticket validation metrics. The separate `test_*` metrics use 18 tickets.

## Participant evidence

- Delta table name and label counts by split
- Both MLflow run IDs and the two held-out test scores
- One mistake, its expected route, and one candidate improvement to the data
- Your model choice and the new model URI if you logged the expanded model

## References

- [Databricks notebook library installation and restart](https://learn.microsoft.com/en-us/azure/databricks/libraries/notebooks-python-libraries)
- [Create a Unity Catalog table](https://learn.microsoft.com/en-us/azure/databricks/getting-started/create-table)
- [FLAN-T5 Base model card](https://huggingface.co/google/flan-t5-base)
- [Scikit-learn classification report](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.classification_report.html)
