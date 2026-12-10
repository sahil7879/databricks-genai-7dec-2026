# Azure Databricks GenAI Participant workbook

*Day 1 catch-up and Day 2 hands-on labs*

Start in AI Playground, repeat the same tasks from a notebook, then train and log a small ticket router with LoRA and MLflow.

Open the training workspace and use the catalog, schema, and compute your trainer assigns. Run one cell at a time when the trainer signals. Use the synthetic tickets in this guide.

## Day 1.1 — Playground responses and sampling

### Send the practice prompt

Open AI Playground, choose the instructor-approved chat model, and paste this prompt into a new conversation.

```text
Write one short, friendly subject line for an internal IT notice about scheduled Wi-Fi maintenance on Friday evening. Use no more than eight words. Output the subject line only.
```

### Change one setting per comparison

Use the same model, prompt, system instructions, and output limit. Open a fresh conversation for every request. Reset other settings between experiments and try each value twice.

| Setting | Compare | Hold fixed |
| --- | --- | --- |
| Temperature | 0.2 and 1.0 | Top-p at 1.0. Top-k unset or fixed. |
| Top-p | 0.5 and 1.0 | Temperature at 1.0. Top-k unset or fixed. |
| Top-k | 1 and 40 | Temperature and top-p at 1.0. Use a broad available top-k value if 40 is unavailable. |

Temperature adjusts how strongly the model favors likely tokens. Top-p keeps the smallest group reaching a probability threshold. Top-k limits the group by token count. With token probabilities of 60%, 25%, 10%, and 5%, top-p 0.90 keeps three candidates and top-k 2 keeps two.

**Your checkpoint**  Compare two actual answers and check the eight-word limit. If a control is unavailable, follow the trainer’s alternate endpoint or probability example.

## Day 1.2 — Prompt engineering and grounding

If the first sampling prompt yields identical wording, reuse this prompt for both settings of a pair.

```text
Invent a playful two-word nickname for an internal IT help desk.
Return only one nickname. Keep it suitable for a company newsletter.
```

### Compare two ticket prompts

Use separate fresh conversations and keep temperature at 0.2 for both prompts. Keep the remaining settings fixed.

### Prompt A

```text
Classify this IT ticket.
T-104: I can open the VPN login page and my password is accepted. The authenticator approval never arrives, so I cannot finish signing in.
```

### Prompt B

```text
You are the Northstar IT help-desk router. Choose exactly one category: Identity, Network, Device, or Other.
Use Identity for password or MFA problems, Network for connectivity problems, and Device for hardware problems. If the password is accepted but MFA fails, choose Identity even if VPN is mentioned.
Return only a JSON object with exactly two string fields: "category" and "evidence". Copy a short phrase from the ticket into "evidence". Do not use Markdown or add commentary.
Ticket: T-104: I can open the VPN login page and my password is accepted. The authenticator approval never arrives, so I cannot finish signing in.
```

### Answer from a provided policy

```text
Use only the Northstar policy excerpt below.
Answer in one sentence and include the policy ID in brackets if the excerpt supports the answer.
If the excerpt does not contain the answer, reply exactly: Not stated in the provided policy.

Policy IT-12: Employees must report a lost company laptop to the IT help desk within one hour of discovering the loss.

Question: How soon must I report a lost company laptop?
```

Run again in a fresh conversation, replacing the last question with “Will the company reimburse a lost personal laptop?”

**Your checkpoint**  Check whether Prompt B returns valid JSON, routes to Identity, and quotes the ticket. Check whether the policy prompt cites IT-12 and abstains on the reimbursement question.

## Day 1.3 — Check Python and connect to the endpoint

Create a Python notebook named D01_Playground_to_Notebook. Attach your approved compute and run this first.

```python
print("Python is ready", flush=True)
```

If the print cell stays on Waiting, interrupt the queue and confirm compute is Running. Try the print cell alone in a fresh notebook.

Use the trainer-approved Serving endpoint name. The default is the built-in GPT OSS 20B Serving endpoint. A Unity Gateway service name needs a different API.

### Cell 1. Initialize the client and define the request

```python
from databricks.sdk import WorkspaceClient
from databricks.sdk.service.serving import ChatMessage, ChatMessageRole

ENDPOINT = "databricks-gpt-oss-20b"
MAX_TOKENS = 1024

workspace = WorkspaceClient()


def ask(prompt, *, temperature=0.2):
    response = workspace.serving_endpoints.query(
        name=ENDPOINT,
        messages=[ChatMessage(role=ChatMessageRole.USER, content=prompt)],
        temperature=temperature,
        max_tokens=MAX_TOKENS,
    )
    if not response.choices or response.choices[0].message is None:
        raise RuntimeError("No chat completion. Confirm this is a chat endpoint.")
    choice = response.choices[0]
    if not choice.message.content:
        raise RuntimeError(
            f"No visible answer (finish reason: {choice.finish_reason}). "
            "If the token budget was exhausted, raise MAX_TOKENS and retry the pair."
        )
    return choice.message.content.strip(), choice.finish_reason

print("SDK setup complete")
```

**Your checkpoint**  Wait for “SDK setup complete” before running the prompt cell.

### Cell 2. Send the same Playground prompt

```python
SUBJECT_PROMPT = (
    "Write one short, friendly subject line for an internal IT notice about "
    "scheduled Wi-Fi maintenance on Friday evening. Use no more than eight "
    "words. Output the subject line only."
)
answer, finish_reason = ask(SUBJECT_PROMPT)
print(answer)
print("Finish reason:", finish_reason)
```

## Day 1.4 — Compare prompts and check the ticket output

Run Cell 3 after the SDK setup completes and Cell 2 returns a response.

### Cell 3. Compare prompts and validate the JSON

```python
import json

TICKET = (
    "T-104: I can open the VPN login page and my password is accepted. The "
    "authenticator approval never arrives, so I cannot finish signing in."
)
BASIC_PROMPT = f"Classify this IT ticket.\n{TICKET}"
STRUCTURED_PROMPT = (
    "You are the Northstar IT help-desk router. Choose exactly one category: "
    "Identity, Network, Device, or Other.\n"
    "Use Identity for password or MFA problems, Network for connectivity "
    "problems, and Device for hardware problems. If the password is accepted "
    "but MFA fails, choose Identity even if VPN is mentioned.\n"
    "Return only a JSON object with exactly two string fields: \"category\" and "
    "\"evidence\". Copy a short phrase from the ticket into \"evidence\". Do not "
    "use Markdown or add commentary.\n"
    f"Ticket: {TICKET}"
)


def check_output(answer):
    try:
        result = json.loads(answer)
    except json.JSONDecodeError:
        return "Invalid JSON"
    if not isinstance(result, dict) or set(result) != {"category", "evidence"}:
        return "Unexpected output fields"
    category = result["category"]
    evidence = result["evidence"]
    allowed = ("Identity", "Network", "Device", "Other")
    if not isinstance(category, str) or category not in allowed:
        return "Invalid category"
    if not isinstance(evidence, str) or not evidence.strip() or evidence not in TICKET:
        return "Evidence is not a verbatim quote from the ticket"
    if category != "Identity":
        return "Valid format and quoted evidence, but wrong category for T-104"
    return "Pass for this ticket"


for label, prompt in (("Basic", BASIC_PROMPT), ("Structured", STRUCTURED_PROMPT)):
    answer, finish_reason = ask(prompt, temperature=0.2)
    print(f"\n{label} | temperature 0.2 | finish reason {finish_reason}\n{answer}")
    print("Contract check:", check_output(answer))
```

**Your checkpoint**  Compare which prompt meets the output contract and uses evidence copied from T-104.

## Day 1.5 — Compare temperatures from Python

### Cell 4. Run two requests per temperature

```python
for temperature in (0.2, 1.0):
    outputs = []
    for run in (1, 2):
        answer, finish_reason = ask(SUBJECT_PROMPT, temperature=temperature)
        outputs.append(answer)
        print(f"Temperature {temperature:g}, run {run} | {len(answer.split())} words")
        print(f"  {answer} (finish reason: {finish_reason})")
    distinct = {text.casefold() for text in outputs}
    print(f"Distinct responses at {temperature:g}: {len(distinct)} of {len(outputs)}\n")
```

Ask a partner to predict which setting will produce more wording variation. Count the distinct outputs and check the word limit. Two identical answers still count as an observation.

### Change the use case

Edit SUBJECT_PROMPT to ask for a notice about a planned VPN outage. Run both temperatures with the revised prompt. Use the same endpoint and token limit.

**Your checkpoint**  Write one sentence explaining which temperature you would use to generate several draft subject lines. Save one Playground result and one notebook result.

## Day 1.6 — Prompt engineering practice

Work in Playground. Keep the model and settings fixed, using temperature 0.2 if supported. Start a fresh chat for every run. Save the exact text the model returns.

### 1. Specify the task and output

Run Prompt A, then Prompt B. Compare the label and whether the response contains only one label.

Prompt A

```text
Route this ticket: I can open webmail, but my authenticator approval never arrives.
```

Prompt B

```text
Choose one route: access, email, or hardware. Return exactly one label with no explanation.
Use access for sign-in and MFA, email for mailbox or message delivery, and hardware for physical devices.
Ticket: I can open webmail, but my authenticator approval never arrives.
Route:
```

### 2. Add examples and test a new case

Replace the final ticket in Prompt B with “The USB headset has no sound on two laptops.” Run it once. Then run Prompt B again with that same ticket and the three examples inserted before its final Ticket line.

```text
Ticket: My sign-in code expired before I could approve it.
Route: access
Ticket: Messages sent from a shared mailbox stay in the outbox.
Route: email
Ticket: The laptop charging port is loose.
Route: hardware
```

### 3. Check format and correctness separately

Try both versions on one more ticket: “I am signed in, but a message I sent to my colleague bounced.” Before running it, write the expected label. Record the raw response, whether it is exactly one allowed label, and whether it matches your expected label.

Bring one raw response and your two checks to the Day 2 baseline exercise. If the prompts tie, record the tie.

## Day 2 setup — Prepare the six-ticket dataset

Day 2 uses FLAN-T5 Small on your notebook compute, then adds a LoRA adapter. The dataset uses the routes access, email, and hardware. Use separate notebooks named D02_Prompt_Baseline and D02_LoRA so you can release baseline notebook memory before training if needed.

Ask your trainer for the assigned catalog and schema, an approved ML runtime or class environment, and a local model snapshot path if downloads are restricted.

### Create the Day 1 ticket table only if you skipped it

In D02_Prompt_Baseline, replace CATALOG and SCHEMA with values assigned by your trainer. This cell keeps an existing table. If you have no write access, use the trainer’s shared six-ticket table and skip this cell.

```python
CATALOG = "replace_with_assigned_catalog"
SCHEMA = "replace_with_assigned_schema"
TICKETS = f"{CATALOG}.{SCHEMA}.northstar_tickets"
rows = [
    ("T01", "VPN rejects my login after MFA", "access"),
    ("T02", "My password expired this morning", "access"),
    ("T03", "Corporate mailbox cannot send messages", "email"),
    ("T04", "New messages are missing from my inbox", "email"),
    ("T05", "Laptop battery drains while unplugged", "hardware"),
    ("T06", "My monitor shows a black screen", "hardware"),
]
columns = ["ticket_id", "ticket_text", "expected_route"]
df = spark.createDataFrame(rows, columns)
df.write.format("delta").mode("ignore").saveAsTable(TICKETS)
spark.table(TICKETS).orderBy("ticket_id").show(truncate=False)
assert spark.table(TICKETS).count() == 6
print("Day 2 input:", TICKETS)
```

**Your checkpoint**  Copy the printed catalog.schema.table name. You need it in Lab 2.1.

## Lab 2.1 — Load FLAN-T5 and inspect tokens

Work in D02_Prompt_Baseline. Replace TICKETS with the table name you recorded. If Hugging Face downloads are restricted, replace BASE with the instructor’s snapshot folder. The first model download can take time.

### Cell 1. Load the model and the ticket table

```python
import time
import pandas as pd
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

TICKETS = "replace_catalog.replace_schema.northstar_tickets"
BASE = "google/flan-t5-small"  # Or the instructor snapshot path
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tok = AutoTokenizer.from_pretrained(BASE)
llm = AutoModelForSeq2SeqLM.from_pretrained(BASE).to(device).eval()
tickets = spark.table(TICKETS).orderBy("ticket_id").toPandas()
assert len(tickets) == 6
```

### Cell 2. Show token IDs and define inference

```python
msg = tickets.iloc[0]["ticket_text"]
tokens = tok.tokenize(msg)
print(tokens, tok.convert_tokens_to_ids(tokens))

def generate(prompts, max_new_tokens=8):
    batch = tok(prompts, return_tensors="pt", padding=True,
                truncation=True, max_length=256).to(device)
    with torch.inference_mode():
        outputs = llm.generate(**batch, max_new_tokens=max_new_tokens,
                               do_sample=False)
    return tok.batch_decode(outputs, skip_special_tokens=True)

print(generate(["Which team should handle this? " + msg]))
```

**Your checkpoint**  Find a word or acronym that becomes several tokens. Save the token output and one raw prediction.

## Lab 2.1 — Compare two prompts on the same tickets

### Cell 3. Run the prompt trial

```python
LABELS = {"access", "email", "hardware"}

def prompts_for(text):
    return {
        "v1": f"Which team should handle this ticket? {text}",
        "v2": (
            "Route to access, email, or hardware. "
            "Return one label only.\n"
            "Ticket: External display is flickering\n"
            "Route: hardware\n"
            f"Ticket: {text}\nRoute:"
        ),
    }

results = []
for row in tickets.itertuples(index=False):
    for version, prompt in prompts_for(row.ticket_text).items():
        start = time.perf_counter()
        raw = generate([prompt])[0]
        label = raw.strip().lower()
        results.append({
            "ticket_id": row.ticket_id, "prompt": version, "raw": raw,
            "valid": label in LABELS,
            "correct": label == row.expected_route,
            "ms": (time.perf_counter() - start) * 1000,
        })
trial = pd.DataFrame(results)
display(trial)
display(trial.groupby("prompt")[["valid", "correct", "ms"]].mean())
assert len(trial) == 12
```

The trial should have 12 rows. Valid means a prediction used an allowed label. Correct means it matched the expected route. A valid answer can still be wrong.

**Your checkpoint**  Record valid-output rate, accuracy, and one example where the raw output differs between prompts. If the results match, record that.

## Lab 2.2 — Set up the LoRA experiment

In D02_LoRA, run these two cells only if PEFT is missing. Restarting Python clears variables.

```python
%pip install peft==0.18.1
```

```python
dbutils.library.restartPython()
```

### Cell 1. Define training examples, development examples, and metrics

```python
import mlflow
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, set_seed

BASE = "google/flan-t5-small"  # Same snapshot if needed
LABELS = ["access", "email", "hardware"]
train_by_label = {
    "access": ["SSO keeps asking me to authenticate", "Lost my MFA device",
               "Login locked after failed attempts", "Reset my account password",
               "VPN says my credentials are invalid"],
    "email": ["Messages stuck in outbox", "Shared mailbox is missing",
              "Mail bounces back to the sender", "Inbox stopped syncing",
              "Unable to open an attachment in webmail"],
    "hardware": ["USB keyboard stopped responding", "Laptop fan rattles",
                 "Docking station has no power", "Screen has vertical lines",
                 "The laptop charger cable broke"],
}
train = [(text, label) for label, texts in train_by_label.items()
         for text in texts]
dev = [("Authenticator push never arrives", "access"),
       ("Account locked after password changes", "access"),
       ("Sent mail never reaches my colleague", "email"),
       ("Calendar invite fails to send from mailbox", "email"),
       ("Touchpad clicks fail intermittently", "hardware"),
       ("External monitor loses power", "hardware")]
assert not {x for x, _ in train} & {x for x, _ in dev}

def route_prompt(text):
    return ("Route to access, email, or hardware. Return one label only.\n"
            f"Ticket: {text}\nRoute:")

def score(predictions):
    gold = [label for _, label in dev]
    clean = [value.strip().lower() for value in predictions]
    return {
        "accuracy": accuracy_score(gold, clean),
        "macro_f1": f1_score(gold, clean, labels=LABELS,
                             average="macro", zero_division=0),
        "valid_rate": sum(p in LABELS for p in clean) / len(clean),
    }
```

**Your checkpoint**  Count 15 training and six development examples.

## Lab 2.2 — Run the frozen baseline

### Cell 2. Evaluate FLAN-T5 before training

```python
set_seed(42)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
tok = AutoTokenizer.from_pretrained(BASE)
base_model = AutoModelForSeq2SeqLM.from_pretrained(BASE).to(device)

def encode(texts):
    return tok(texts, return_tensors="pt", padding=True,
               truncation=True, max_length=256).to(device)

def predict_routes(model, texts):
    model.eval()
    with torch.inference_mode():
        output = model.generate(**encode([route_prompt(t) for t in texts]),
                                max_new_tokens=8, do_sample=False)
    return tok.batch_decode(output, skip_special_tokens=True)

dev_texts = [text for text, _ in dev]
baseline = predict_routes(base_model, dev_texts)
with mlflow.start_run(run_name="northstar-frozen") as run:
    mlflow.log_params({"base": BASE, "seed": 42, "split": "northstar-v1"})
    mlflow.log_metrics(score(baseline))
    BASELINE_ID = run.info.run_id
print(score(baseline))
```

Open the notebook’s MLflow experiment. Find northstar-frozen and look for accuracy, macro F1, and valid-label rate.

**Your checkpoint**  Save the frozen baseline run ID and its metrics. These are your before-training measurements.

| Option | What it changes | When I’d use it |
|---|---|---|
| **Hugging Face PEFT with IA³** | Learns small scaling vectors while keeping the base model weights frozen. | The closest experiment for your current lab. Keep FLAN-T5 Base, the training data, and the evaluation set fixed, then compare IA³ with LoRA. ([Hugging Face][1]) |
| **Hugging Face SetFit** | Fine-tunes a sentence encoder and trains a classification head that predicts labels directly. | My first model alternative for your `access`, `email`, and `hardware` labels, especially with a small labeled dataset. ([Hugging Face][2]) |
| **Hugging Face Transformers Trainer** | Can update every weight in FLAN-T5 Base through full fine-tuning. | Useful if adapter experiments plateau and you have GPU compute. It would be a lower priority for your 16 GB, 4-core training setup. ([Hugging Face][3]) |

[1]: https://huggingface.co/docs/peft/package_reference/ia3?utm_source=chatgpt.com "IA3"

[2]: https://huggingface.co/docs/setfit/index?utm_source=chatgpt.com "SetFit"

[3]: https://huggingface.co/docs/transformers/main_classes/trainer?utm_source=chatgpt.com "Trainer"

## Lab 2.3 — Train the LoRA adapter

### Cell 3. Train on the 15 labeled examples

```python
from peft import LoraConfig, TaskType, get_peft_model

adapted = get_peft_model(base_model, LoraConfig(
    task_type=TaskType.SEQ_2_SEQ_LM, r=8, lora_alpha=16,
    target_modules=["q", "v"], lora_dropout=0.05,
))
adapted.print_trainable_parameters()
adapted.train()
optimizer = torch.optim.AdamW(
    (p for p in adapted.parameters() if p.requires_grad), lr=5e-4
)
losses = []
for epoch in range(3):
    print(f"Epoch {epoch + 1}/3", flush=True)
    for part in torch.randperm(len(train)).split(3):
        samples = [train[i] for i in part.tolist()]
        x = encode([route_prompt(text) for text, _ in samples])
        y = tok([label for _, label in samples], padding=True,
                return_tensors="pt").input_ids.to(device)
        y[y == tok.pad_token_id] = -100
        optimizer.zero_grad(set_to_none=True)
        loss = adapted(**x, labels=y).loss
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
assert len(losses) == 15
```

Training runs three epochs with five batches per epoch. The cell prints the trainable parameter count and epoch progress. If the class run stalls, follow the trainer’s completed run and capture its observations.

**Your checkpoint**  Confirm the cell collected 15 loss values. Record the trainable parameter count and one observation about the loss.

## Lab 2.4 — Define the packaged router

### Cell 4. Define the MLflow model contract

```python
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from mlflow.models import infer_signature

class RouteModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

        checkpoint = context.artifacts["checkpoint"]
        self.tokenizer = AutoTokenizer.from_pretrained(checkpoint)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(checkpoint).eval()

    def predict(self, context, model_input):
        import pandas as pd
        import torch

        allowed = {"access", "email", "hardware"}
        prompts = [
            "Route to access, email, or hardware. Return one label only.\n"
            f"Ticket: {text}\nRoute:" for text in model_input["ticket_text"]
        ]
        x = self.tokenizer(prompts, return_tensors="pt", padding=True,
                           truncation=True, max_length=256)
        with torch.inference_mode():
            y = self.model.generate(**x, max_new_tokens=8, do_sample=False)
        labels = self.tokenizer.batch_decode(y, skip_special_tokens=True)
        normalized = [value.strip().lower() for value in labels]
        return pd.DataFrame({
            "route": [v if v in allowed else "manual_review"
                      for v in normalized]
        })
```

The wrapper accepts a ticket_text column and returns a route column. It sends unexpected model outputs to manual_review. The saved package carries the tokenizer and merged model checkpoint.

**Your checkpoint**  Identify the input column, output column, and fallback route before continuing.

## Lab 2.4 — Compare, log, reload, and hand off

### Cell 5. Log the candidate and test a reloaded prediction

```python
tuned = predict_routes(adapted, dev_texts)
metrics = score(tuned)
display(pd.DataFrame({
    "ticket": dev_texts, "gold": [y for _, y in dev],
    "frozen": baseline, "lora": tuned,
}))
merged = adapted.merge_and_unload().cpu().eval()
example = pd.DataFrame({"ticket_text": ["The laptop display is cracked"]})
expected = pd.DataFrame({"route": ["hardware"]})
packages = ["torch", "transformers", "sentencepiece", "pandas"]
requirements = [f"{pkg}=={version(pkg).split('+')[0]}" for pkg in packages]
requirements.append(f"mlflow=={mlflow.__version__}")

with mlflow.start_run(run_name="northstar-lora") as run:
    mlflow.log_params({"base": BASE, "seed": 42, "split": "northstar-v1",
                       "rank": 8, "epochs": 3, "lr": 5e-4, "batch": 3})
    mlflow.log_metrics(metrics)
    for step, loss in enumerate(losses):
        mlflow.log_metric("train_loss", loss, step=step)
    with TemporaryDirectory() as folder:
        checkpoint = Path(folder) / "checkpoint"
        merged.save_pretrained(checkpoint)
        tok.save_pretrained(checkpoint)
        logged = mlflow.pyfunc.log_model(
            name="northstar-router", python_model=RouteModel(),
            artifacts={"checkpoint": str(checkpoint)},
            signature=infer_signature(example, expected),
            input_example=example, pip_requirements=requirements,
        )
    TUNED_ID = run.info.run_id

model = mlflow.pyfunc.load_model(logged.model_uri)
result = model.predict(example)
assert list(result.columns) == ["route"] and len(result) == 1
print("Model URI:", logged.model_uri)
print("Baseline and tuned run IDs:", BASELINE_ID, TUNED_ID)
display(result)
```

**Your checkpoint**  Save both run IDs, the logged model URI, one frozen-versus-tuned prediction, and the reloaded output. Bring these to Day 3.
