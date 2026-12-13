# Can an open model label the student's training decisions?

[Nebius Token Factory](https://docs.tokenfactory.nebius.com/ai-models-inference/json) generated synthetic preferences on the same public training distribution used for the Halo adapter. The question is whether agreement under a label swap is enough to substitute for the specialist. The frozen [responses](nebius_votes.csv) let anyone audit that filter without calling an API. No vote trained the released adapter, changed its scores or selected an evaluation game.

## Selection

Use the [public train file](https://huggingface.co/datasets/axel-darmouni/ascension-ironclad-180k/resolve/cbd1ae235b0f56dfcec80571cea4e71c7d8b8b5d/train_kl_distill.jsonl) in file order. Keep combat rows whose final user message begins with `IRONCLAD Combat`. Require at least two actions. Sort by decreasing teacher probability, preserving the original index order in a tie. Exclude ties for first. The shortlist is the top two action IDs.

Take the first 16 eligible rows in each of four groups, allowing at most one row per game across groups. Mark a game used only after accepting a row. Short menus have 2–8 legal actions and wide menus have nine or more. A close choice has probability gap below 0.20 between the first two actions. Label the rest clear. The split is deliberate, so the aggregate describes this balanced sample. It cannot estimate accuracy across all combat states.

## Generation

We compared `Qwen/Qwen3-30B-A3B-Instruct-2507` at temperature zero and `thinkingmachines/Inkling-2-Small` with reasoning effort set to `none`. These are the provider's model identifiers on 2026-12-13. The service did not supply immutable weight revisions. We used the Token Factory chat completions endpoint with a 256-token completion limit, a strict JSON object with one required string field `choice` restricted to A or B and no other fields. All other generation options used provider defaults.

The system message was `Choose which candidate action better advances survival and progress. Return JSON with one field "choice", either "A" or "B".` The user message contained the original final user content with two newline-separated lines appended, `A = action <action_a>` and `B = action <action_b>`. No probabilities, preferred answer or game ID went into the request. We presented each pair in both orders. The underlying action menu stayed fixed. The CSV's order column identifies positions in the shuffled request list, independent of concurrent completion order. Prompt and completion counts come from the API. Request digests use SHA-256 over Python's default JSON serialization of the body with sorted keys.

## Offline audit

Run the following from the repository root with Python 3.12. The two rows for each model and item put the teacher's choice first and second. If both answers have the same letter, the model picked different actions. A pair with a missing or malformed response is invalid. Stable pairs count as correct or wrong according to AlphaDefect. The final count keeps only pairs where all four responses refer to the same action. This last analysis is exploratory.


```python
import csv
from collections import Counter, defaultdict

with open("competition/ascension/nebius_votes.csv") as f:
    rows = list(csv.DictReader(f))

groups = defaultdict(dict)
for r in rows:
    group = groups[r["model"], r["item"]]
    assert r["teacher"] not in group
    group[r["teacher"]] = r

assert len(rows) == 256 and len(groups) == 128
stats = defaultdict(Counter)
choices = defaultdict(dict)
for (model, item), pair in groups.items():
    a, b = pair["A"], pair["B"]
    assert a["action_a"] == b["action_b"] and a["action_b"] == b["action_a"]
    x, y = a["response"], b["response"]
    if "-" in (x, y):
        outcome = "invalid"
    elif x == y:
        outcome = "flipped"
    else:
        outcome = "correct" if x == "A" else "wrong"
        choices[item][model] = (a["action_a"] if x == "A" else a["action_b"], outcome)
    stats[model][outcome] += 1
    stats[model, a["band"]][outcome] += 1

for model in ("qwen", "inkling"):
    subset = [r for r in rows if r["model"] == model]
    assert len(subset) == 128
    print(model, stats[model], sum(r["response"] == r["teacher"] for r in subset))
    print("tokens", *(sum(int(r[k]) for r in subset) for k in ("prompt_tokens", "completion_tokens")))

shared = [v["qwen"][1] for v in choices.values() if len(v) == 2 and v["qwen"] == v["inkling"]]
print("Both models stable and agree", Counter(shared))
```

## Results

Nebius Token Factory returned 256 synthetic preferences from Qwen and Inkling on 64 training menus in both orders (268 attempts, 114,652 input and 2,890 completion tokens in scored responses). Qwen matched the teacher on 65 of 128 presentations. It kept the same action on 39 of 64 menus, including 20 teacher matches. Inkling matched the teacher on 60 of 128 presentations. It kept the same action on 38 of 64 menus, including 17 teacher matches. Requiring both models to agree across both orders retained 21 menus. Of these, 8 matched AlphaDefect.

The lower action ID baseline matched 29 of 64. Always picking A changes the underlying choice on all 64 menus. The labels can reveal ambiguity and possible presentation effects. Stability does not guarantee correctness. Neither agreement nor coverage on this teacher-selected panel measures performance in the game.

## Accounting

The two pilot responses count in the panel. We retried four timeouts and eight busy-endpoint responses (HTTP 529), without re-sampling returned votes. 12 attempts produced no scored response. At the listed uncached rates, returned usage corresponds to $0.025661 before any discounts or charges for unsuccessful attempts. This is a token-based estimate. The provider invoice is authoritative.

| Model | Input tokens | Completion tokens | USD per million input / output |
|---|---:|---:|---:|
| Qwen | 53832 | 1226 | 0.10 / 0.30 |
| Inkling | 60820 | 1664 | 0.30 / 1.00 |

## Reconstruct the API inputs

Save this optional check outside the checkout and run it with Python 3.12 from the repository root, passing the path to the pinned training JSONL as its sole argument. It reconstructs the exact JSON request bodies and verifies each teacher label locally. It makes no network requests. Request hashes establish the inputs associated with each recorded vote. They do not authenticate the provider or guarantee the same answers on another day.

```python
"""Rebuild two request hashes per item and verify their teacher labels offline."""
import csv
import hashlib
import json
import sys
from pathlib import Path

source = Path(sys.argv[1])
with source.open("rb") as stream:
    assert hashlib.file_digest(stream, "sha256").hexdigest() == "7c46abf208c7959a3f2f42c10aad5529d229f3e74bb54138dc581edb395470d6"
with open("competition/ascension/nebius_votes.csv") as f:
    votes = list(csv.DictReader(f))

wanted = {r["item"] for r in votes}
with source.open() as stream:
    items = {x["id"]: x for x in map(json.loads, stream) if x["id"] in wanted}
assert len(items) == 64 and len(votes) == 256
names = {"qwen": "Qwen/Qwen3-30B-A3B-Instruct-2507", "inkling": "thinkingmachines/Inkling-2-Small"}
message = 'Choose which candidate action better advances survival and progress. Return JSON with one field "choice", either "A" or "B".'
schema = {
    "type": "object",
    "properties": {"choice": {"type": "string", "enum": ["A", "B"]}},
    "required": ["choice"],
    "additionalProperties": False,
}
for vote in votes:
    item = items[vote["item"]]
    a, b = int(vote["action_a"]), int(vote["action_b"])
    rewards = item["rewards"]
    top = sorted(range(len(rewards)), key=lambda i: -rewards[i])[:2]
    assert set(top) == {a, b}
    assert rewards[a] != rewards[b] and vote["teacher"] == ("A" if rewards[a] > rewards[b] else "B")
    content = item["prompt"][-1]["content"] + f"\nA = action {a}\nB = action {b}"
    body = {
        "model": names[vote["model"]],
        "messages": [{"role": "system", "content": message}, {"role": "user", "content": content}],
        "max_tokens": 256,
        "response_format": {"type": "json_schema", "json_schema": {"name": "vote", "strict": True, "schema": schema}},
    }
    if vote["model"] == "qwen":
        body["temperature"] = 0
    else:
        body["reasoning_effort"] = "none"
    assert hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest() == vote["request_sha256"]
print("Verified teacher labels and request digests for all 256 votes.")
```
