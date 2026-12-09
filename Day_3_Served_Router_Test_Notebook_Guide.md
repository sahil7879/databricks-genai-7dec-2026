# Day 3 — Test the Served Northstar Router

Use this participant guide to query the **existing Azure Databricks Model Serving endpoint** from a Python notebook. You’ll test one ticket, score six labeled examples, and check how the endpoint handles an invalid request. The endpoint accepts a `ticket_text` field and returns one `route` per input row.

## Before you begin

1. Open **Serving** in the workspace where the router was deployed. Copy the **endpoint name** exactly and confirm it shows **Ready**. Use the served endpoint’s name in this lab.
2. Create a **Python notebook** named `D03_Test_Served_Router` in the same workspace and attach approved compute. You’ll use the notebook’s Databricks authentication. Your workspace identity needs **Can Query** access to the endpoint.
3. Run each Python block in its own cell, in order. If importing `databricks.sdk` fails in Cell 1, run the install and restart cells below, then rerun Cell 1. Use synthetic ticket text.

```python
%pip install databricks-sdk
```

```python
# Run after installing the SDK, before creating the client.
dbutils.library.restartPython()
```

[Databricks SDK and notebook authentication](https://learn.microsoft.com/en-us/azure/databricks/dev-tools/sdk-python) · [Query a custom serving endpoint](https://learn.microsoft.com/en-us/azure/databricks/machine-learning/model-serving/score-custom-model-endpoints)

## Cell 1 — Connect to the workspace

```python
from importlib.metadata import version
from time import perf_counter
from databricks.sdk import WorkspaceClient

ENDPOINT = "replace_with_your_serving_endpoint_name"
if ENDPOINT == "replace_with_your_serving_endpoint_name":
    raise ValueError("Copy your endpoint name from the Databricks Serving page.")

# Use the Databricks notebook's workspace authentication.
client = WorkspaceClient()
VALID_ROUTES = {"access", "email", "hardware", "manual_review"}

print("SDK version:", version("databricks-sdk"))
print("Endpoint selected:", ENDPOINT)
```

**Expected:** The notebook prints the SDK version and your endpoint name. The next cell verifies that the endpoint can be called.

## Cell 2 — Send one ticket and validate the response

```python
def query_router(ticket_texts):
    # Send one record per ticket. Keep expected labels out of the request.
    records = [{"ticket_text": text} for text in ticket_texts]

    start = perf_counter()
    response = client.serving_endpoints.query(
        name=ENDPOINT,
        dataframe_records=records,
    )
    elapsed_ms = (perf_counter() - start) * 1000

    # Check the output shape and allowed values before using any routes.
    predictions = response.predictions
    assert isinstance(predictions, list), f"Expected a predictions list, got {predictions!r}"
    assert len(predictions) == len(records), predictions
    assert all(isinstance(item, dict) and "route" in item for item in predictions), predictions
    routes = [item["route"] for item in predictions]
    assert all(isinstance(route, str) and route in VALID_ROUTES for route in routes), routes
    return routes, elapsed_ms

routes, elapsed_ms = query_router(["My MFA enrollment link expired"])
print(f"Predicted: {routes[0]} | Expected: access | Request time: {elapsed_ms:.1f} ms")
```

**Expected:** Exactly one allowed route. The expected label is `access`. If the endpoint returns another allowed label, the request passed the interface check and the prediction missed the expected route. If the first request is slow, check whether the endpoint had scaled to zero. [Endpoint scale-to-zero behavior](https://learn.microsoft.com/en-us/azure/databricks/machine-learning/model-serving/create-manage-serving-endpoints)

## Cell 3 — Score a six-ticket batch

```python
# Use two synthetic test tickets per route.
cases = [
    ("My MFA enrollment link expired", "access"),
    ("My login is blocked after several failed password attempts", "access"),
    ("A mail delivery receipt never arrived", "email"),
    ("I can sign in, but outgoing emails are stuck in the outbox", "email"),
    ("The USB mouse cable is damaged", "hardware"),
    ("My laptop screen started flickering after the hinge cracked", "hardware"),
]

routes, elapsed_ms = query_router([ticket for ticket, _ in cases])
correct = 0

for (ticket, expected), predicted in zip(cases, routes):
    matched = expected == predicted
    correct += int(matched)
    print(f"{'MATCH' if matched else 'MISS ':5} | "
          f"expected={expected:<8} predicted={predicted:<13} | {ticket}")

review_count = routes.count("manual_review")
print(f"\nBatch accuracy: {correct}/{len(cases)} ({correct / len(cases):.1%})")
print(f"Manual-review responses: {review_count}/{len(cases)}")
print(f"Batch request time: {elapsed_ms:.1f} ms")
```

**Expected:** Six predictions in request order. The accuracy depends on the deployed version. `manual_review` is a valid fallback and counts as a miss when the ticket has a known route. This batch is a smoke test. Use the held-out evaluation from Day 2 to compare model quality.

## Cell 4 — Optional invalid-input test

Run this after a valid request succeeds. Change the required field name to check whether the endpoint rejects it.

```python
from databricks.sdk.errors import BadRequest

try:
    # Deliberately omit the required ticket_text column.
    client.serving_endpoints.query(
        name=ENDPOINT,
        dataframe_records=[{"wrong_column": "My laptop charger is broken"}],
    )
except BadRequest as exc:
    print("Request rejected. Confirm the error mentions ticket_text or the model signature.")
    print(exc)
else:
    raise AssertionError("Invalid request was accepted. Inspect the deployed model signature.")
```

**Expected:** The invalid request is rejected with an input schema or signature error. A permission, timeout, or availability error is a separate failure. After checking the rejection, rerun Cell 2 with the valid column.

## Troubleshooting and handoff

| What you see | What to check |
| --- | --- |
| Permission denied | Confirm you’re in the serving workspace and your identity has **Can Query** on the endpoint. |
| Endpoint not found | Compare `ENDPOINT` to the exact name on the Serving page. |
| Endpoint not ready or first request is slow | Check endpoint status. If using scale to zero, wait for the endpoint to warm and try the valid smoke test again. |
| Response shape differs | Check which model version is deployed and whether its output is a DataFrame with a `route` column. |
| Valid route but incorrect class | Save the input, predicted route, and expected route for review. |

**Save for the lab handoff:** Endpoint name, numeric deployed model version from **Serving**, single-ticket output, batch accuracy, manual-review count, and the invalid-input result if you ran it.
