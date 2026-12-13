# Which last turns could Gemma have survived?

In three cases the specialist’s favorite potion led nowhere within our search, yet a different choice let the player survive. GPT-OSS identified two of these in both menu orders. AlphaDefect’s second-ranked potion covered all three. This makes the runner-up a cheap control for any proposed second opinion.

## Cases and outcome

We replayed 128 verified Ironclad Ascension 10 Act 1 training episodes from the 180k Gemma policy. Of 97 defeats, 77 ended in combat with End turn, enough visible incoming damage after block to exhaust health, no playable card and a potion available. AlphaDefect preferred a potion in all 77. These cases were selected on the observed failure. They cannot estimate the frequency of preventable deaths in new games.

We checked the original prompts and terminal result before restoring each last decision. We tried all 154 legal potion and target combinations on the original random stream. Separate IDs can have identical effects. In 23 cases there was only one potion action, in 39 there were two and in 15 there were more. End turn remained available to the models and always lost at the initial decision.

Success required reaching another combat turn or round alive, leaving combat for a reward or map screen, or clearing the act. Of 39 successful starting actions, 34 advanced combat and five exited it. We observed no act clear on these short paths.

* **Immediate** uses the chosen potion and ends the turn when possible. The engine executes forced moves automatically.
* **Search** also tries up to two further decisions without another manual potion, followed by End turn if available. It tries End turn first and otherwise follows menu order. We replayed successful paths from the snapshot and repeated the full action sweep in reverse order.
* **Direct** lets the same model choose from the remaining permitted actions at each decision in the original order. A single legal option runs automatically. The model sees only the current screen. An incomplete response or unresolved decision at the limit counts as a failure. We repeated these paths with the saved choices.

## Results across 77 decisions

| First choice | Immediate | Search | Gains vs teacher | Losses vs teacher | Direct |
|---|---:|---:|---:|---:|---:|
| AlphaDefect | 17 | 27 | 0 | 0 | — |
| Qwen3 | 10 | 15 | 0 | 12 | 15 |
| GPT-OSS | 17 | 24 | 2 | 5 | 21 |
| Qwen3 reversed | 8 | 13 | 0 | 14 | — |
| GPT-OSS reversed | 19 | 26 | 2 | 3 | — |

The primary comparison uses search in original order. Gains and losses compare those search outcomes case by case. Direct play was a follow-up analysis. The teacher supplied only a logged first choice. Qwen3 converted all 15 available paths into direct successes. GPT-OSS converted 21 of 24. Reversing the full starting menu preserved the same valid action in 60 cases for Qwen3 and 46 for GPT-OSS. Repeated inference can also vary.

Always choosing the first potion allowed 18 successes with search. Uniformly choosing a potion action gave an expectation of 18⅙. Trying every potion reached 30. Giving the teacher a second probe reached 30 with its runner-up and an expected 29.5 with a uniformly random remaining action. Both models in either order also reached 30 as second proposals when we fell back to the runner-up on a duplicate, End turn or invalid reply. Cases 15, 64 and 73 explain the entire gain over the teacher’s first choice. GPT-OSS found the alternatives on 15 and 64 and survived both in direct play. The fallback matters on 73.

This is retrospective coverage on one engine stream per case. Search can use outcomes the policy cannot see. A failed search leaves longer paths unexplored. Nothing here changes the Gemma weights, the official evaluation or the full-game win count.

## Nebius Token Factory

On 13 December 2026 we used Qwen/Qwen3-30B-A3B-Instruct-2507 (temperature zero, 64 output tokens) and openai/gpt-oss-120b (medium reasoning effort, 2,048 output tokens). We asked for one legal action to maximize survival to the next turn. Each request contained the visible compact state and a lettered menu with a strict JSON choice schema. We withheld teacher scores, replay outcomes and run identifiers.

We sent 308 first decisions across two orders, then 40 and 26 follow-ups in original order. All 374 requests returned responses. Eight GPT-OSS replies hit the output limit, five original, one reversed and two follow-ups. Qwen3 used 61,232 input and 1,890 completion tokens in 189 responses. GPT-OSS used 68,710 and 177,046 in 185. At the observed per-million input and completion prices ($0.10 and $0.30 for Qwen3, $0.15 and $0.60 for GPT-OSS), the estimated total was $0.1232243 before credits. The provider invoice may differ.

## Offline recount

[Panel](rescue_panel.csv) uses case numbers and zero-based action indices. The outcome string gives one character per potion action. I means immediate success, F means success only after further search, D means immediate death without a successful continuation and P means pending without a successful continuation. End turn has index equal to the potion count. A missing choice or runner-up uses -1. Reversed answers map back to original indices.

[Request ledger](rescue_requests.csv) records menu, model, order, returned letter, action, token counts, finish reason, request SHA-256 and step. Step zero is the first choice. Later action indices refer to the filtered menu on that step. Hashes identify serialized requests without exposing the underlying trajectories. The code below recounts the tables from the repository root with Python 3. Replaying the engine itself requires the licensed game and original training snapshots, which are outside this release.

```python
import csv
from statistics import mean

with open("competition/ascension/rescue_panel.csv") as f:
    rows = list(csv.DictReader(f))

assert len(rows) == 77 and sum(int(r["potions"]) for r in rows) == 154


def hit(r, action, codes="IF"):
    i = int(r[action])
    return 0 <= i < len(r["outcomes"]) and r["outcomes"][i] in codes


def second(r, policy):
    if int(r["runner_up"]) < 0:
        return False
    i = int(r[policy])
    if i == int(r["teacher"]) or not 0 <= i < int(r["potions"]):
        return hit(r, "runner_up")
    return hit(r, policy)


for policy in ("teacher", "qwen", "qwen_rev", "oss", "oss_rev"):
    immediate = sum(hit(r, policy, "I") for r in rows)
    extended = sum(hit(r, policy) for r in rows)
    added = sum(hit(r, policy) and not hit(r, "teacher") for r in rows)
    lost = sum(hit(r, "teacher") and not hit(r, policy) for r in rows)
    two = sum(hit(r, "teacher") or second(r, policy) for r in rows)
    print(policy, immediate, extended, added, lost, two)

for name in ("qwen", "oss"):
    print(name, "same valid index", sum(
        r[name] == r[name + "_rev"] != "-1" for r in rows
    ))

uniform = uniform_second = 0
for r in rows:
    outcomes = [c in "IF" for c in r["outcomes"]]
    uniform += mean(outcomes)
    outcomes.pop(int(r["teacher"]))
    uniform_second += 1 if hit(r, "teacher") else mean(outcomes or [0])

print("first potion", sum(r["outcomes"][0] in "IF" for r in rows))
print("uniform", uniform, "teacher then uniform", uniform_second)
print("any potion", sum(any(c in "IF" for c in r["outcomes"]) for r in rows))

for name in ("qwen", "oss"):
    direct = [r for r in rows if r[name + "_direct"] in ("advanced", "clear", "exit")]
    assert all(hit(r, name) for r in direct)
    print(name, "direct", len(direct), "invalid", sum(
        r[name + "_direct"] == "invalid" for r in rows
    ))
```
