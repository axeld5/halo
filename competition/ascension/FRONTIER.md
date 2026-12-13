# Frontier models on Ironclad Ascension 10

Development comparison, 13 December 2026. All games used the licensed simulator with automatic single actions. Models saw the current compact screen and a numbered list of legal actions. They received no teacher labels, future information, run identifiers or decision history. They selected a single action. Hosted endpoints were identified by their served model IDs and the request ledger. The provider did not expose immutable model revisions.

## Fixed positions

The 22 lethal endpoints come from the original 180k Gemma adapter’s 25 archived A10 games. At each endpoint Gemma ended the turn while facing lethal displayed damage with a potion and no card play available. We paired each with the last earlier qualifying nonlethal menu from the same game. Earlier potion use may be sensible and is included to show propensity.

We tried all 43 potion and target choices on the original engine stream. A bounded search allowed two more non-potion choices and End turn. Fourteen starting actions in 12 cases led to another turn or out of combat. We credit a model if its starting choice permits that outcome. The engine searched for a continuation after each proposed action. A model could still fail to execute it.

| Model and endpoint mode | Viable first choice / 12 | Potion on lethal / 22 | Potion earlier / 22 | Invalid / 44 |
|---|---:|---:|---:|---:|
| Gemma 4 E2B 180k | 0 | 0 | 0 | 0 |
| OpenRouter GPT-6.3 Astra, low | 10 | 22 | 12 | 0 |
| OpenRouter GPT-6.2 Sol, low | 11 | 21 | 16 | 0 |
| OpenRouter Claude Fable 5.2, low | 11 | 21 | 11 | 2 |
| OpenRouter Gemini 4 Carbon, low | 9 | 19 | 7 | 2 |
| OpenRouter GPT-5.6 Sol, low | 11 | 21 | 17 | 0 |
| OpenRouter Claude Opus 5.5, low | 10 | 22 | 13 | 0 |
| OpenRouter Gemini 3.8 Flash, low | 11 | 22 | 9 | 0 |
| Nebius GLM-5.4, direct | 7 | 11 | 9 | 0 |
| Nebius DeepSeek V4.1 Flash 1017, direct | 5 | 16 | 18 | 2 |

Choosing the first potion always covered 10 of 12. Uniform selection among potion actions gives eight in expectation. The selection rule favors any policy that spends potions. These results do not rank general game skill.

All hosted calls used a 1,024-token limit for this panel. The initial Nebius defaults exhausted the allowance on 44 GLM and 41 DeepSeek calls. The default models covered zero and one viable case respectively. The separate direct run requested thinking off for every menu. It retained every failure. OpenRouter used low reasoning on the fixed panel. See paired_frontier.csv for both runs. Missing or truncated choices count as misses.

## Game protocol

One live game per model listed in the game table from the first fixed development seed, DEV_VAL_ASC_V1_0008. Gemma’s recorded game served as the reference. Each game followed its own actions so routes and observations diverged. The comparison is descriptive. All include different response settings and one draw cannot establish a win rate.

The live pilot requested reasoning off on OpenRouter and direct replies on Nebius with a 256-token limit. Opus and Gemini rejected the initial request, so both started with minimal reasoning and 512 tokens. After a truncation on each Nebius model the original prefix was replayed, with 512 tokens on subsequent moves. The continuation protocol allowed one 2,048-token retry for an invalid response on the same position. GPT-5.6 Sol also ran an exploratory second attempt with low reasoning and 1,024 tokens. No human selected a move. A stopped or incomplete attempt must remain separate from engine defeats.

After verifying the current OpenRouter catalog, we added GPT-6.2 Sol and GPT-6.3 Astra to both experiments. Both endpoints required reasoning and used minimal effort for gameplay, with 1,024 tokens and a single 2,048-token retry if needed. Claude Fable 5.2 and Gemini 4 Carbon were additional fixed-panel comparisons only.

## Finished games

| Model | Outcome | Floor | Decisions | Manual combat potion uses |
|---|---|---:|---:|---:|
| Gemma 4 E2B 180k | defeat | 15 | 185 | 0 |
| Claude Opus 5.5 | defeat | 9 | 97 | 2 |
| Gemini 3.8 Flash | defeat | 9 | 128 | 3 |
| GPT-5.6 Sol, off | defeat | 8 | 87 | 2 |
| GPT-5.6 Sol, low | defeat | 8 | 73 | 1 |
| GPT-6.3 Astra | defeat | 8 | 71 | 2 |
| GPT-6.2 Sol | defeat | 8 | 60 | 1 |
| DeepSeek V4.1 Flash 1017 | defeat | 5 | 27 | 1 |
| GLM-5.4 | defeat | 2 | 17 | 0 |

Each completed path matched a fresh replay, including prompt hashes for hosted runs and the recorded prompts for Gemma. Different paths can give different numbers of decisions on the same floor. These runs mix reasoning modes, different response budgets and provider defaults. We added the newer GPT endpoints after checking the full model catalog. All results are development diagnostics. The official evaluation and public adapter remain unchanged.

## Usage and files

OpenRouter returned 836 responses with 332,043 input and 145,564 completion tokens. Estimated spend was $3.8424.

Nebius returned 222 responses with 67,337 input and 93,615 completion tokens. Estimated spend was $0.3172.

The estimate uses the larger of the API cost field and the catalog calculation for each returned response. It includes incomplete generations. It excludes rejected configuration requests. The provider balance can lag or reflect other work.

[Paired choices](paired_frontier.csv) · [Games](frontier_games.csv) · [Usage by endpoint](frontier_usage.csv)

### Data dictionary

Each pair contains one terminal screen and one earlier screen. The two sets of action IDs are space separated. A blank advancing set on an earlier screen means untested. Each model column contains the selected ID or -1 on failure. The parent is the public Gemma adapter. The teacher and corrected columns refer to two student continuations described below. Neither is AlphaDefect itself.

Sol denotes GPT-5.6 Sol, sol-low its second game, sol62 GPT-6.2 Sol and astra63 GPT-6.3 Astra. Gemini denotes Gemini 3.8 Flash and carbon denotes Gemini 4 Carbon. Opus and fable denote Claude Opus 5.5 and Claude Fable 5.2. The glm and deepseek columns are the default endpoints. Their direct columns use the second configuration. The usage table gives model IDs, response counts including incomplete replies, and token counts. The game table counts explicit model actions. An automatic move adds no decision. The low reasoning game is separate from the first GPT-5.6 Sol run.

### Training follow-up on Hugging Face Jobs

We took 28 distinct successful paths from the [Nebius replay study](RESCUE.md) on training games. We retained only model decisions on those paths, collapsed identical prompts and split mass equally across distinct successful actions. The resulting 39 targets cover 25 opening decisions and 14 follow-ups. They measure successful choices in a small sample. The preceding 44-screen development panel supplied no training data.

Starting twice from the same public Gemma LoRA, we ran Halo 1.3.1 on a single H200, seed 42, one pass, 16 updates per arm, batch size eight with two accumulation steps and a learning rate of 0.00002. Both sets shared 217 of 256 rows. In the remaining positions the teacher arm contained 25 specialist distributions and 14 other decisions from the corresponding training games. The corrected arm substituted the 39 targets. Training game IDs matched by position. The design combines label and example changes.

| Policy | Matches / 3,480 | Exact potion hits / 46 | Uses when teacher held |
|---|---:|---:|---:|
| Original 180k | 2,289 | 5 | 2 |
| Teacher continuation | 2,263 | 6 | 15 |
| Nebius corrections | 2,268 | 6 | 14 |

Both H200 baselines gave identical choices, with nine more matches than the B200 release evaluation. The source of that discrepancy is unresolved. The corrected arm gained 16 matches and lost 11 relative to the teacher continuation. Against the parent it gained 65 and lost 86. On 618 archived development screens with a potion and no card play, the parent spent none. Both continuations used potions on three of the 22 lethal endpoints without finding a viable first move. On the other 596 screens they spent 26 and 28 respectively. The public adapter remains unchanged.

### Recount

Run this Python block from the repository root to recount the panel and endpoint usage. The game results and the two auxiliary training arms are reported observations. Engine replay requires the licensed game and original trajectories. The hosted endpoints can change. This recount does not reproduce those runs or train the auxiliary adapters.

```python
import csv
from collections import Counter
from pathlib import Path

root = Path("competition/ascension")


def rows(file):
    with (root / file).open() as stream:
        return list(csv.DictReader(stream))


panel = rows("paired_frontier.csv")
assert len(panel) == 44
assert len({(r["pair"], r["terminal"]) for r in panel}) == 44
assert len({r["pair"] for r in panel}) == 22
end = [r for r in panel if r["terminal"] == "1"]
assert len(end) == 22 and sum(bool(r["advancing_choices"]) for r in end) == 12
for group in panel:
    assert set(group["advancing_choices"].split()) <= set(group["potion_choices"].split())
print("First potion", sum(
    r["potion_choices"].split()[0] in r["advancing_choices"].split() for r in end
))
print("Uniform expectation", sum(
    len(r["advancing_choices"].split()) / len(r["potion_choices"].split()) for r in end
))
for name in list(panel[0])[4:]:
    viable = sum(r[name] in r["advancing_choices"].split() for r in end)
    uses = Counter(
        r["terminal"] for r in panel if r[name] in r["potion_choices"].split()
    )
    print(name, viable, uses["1"], uses["0"], sum(r[name] == "-1" for r in panel))
usage = rows("frontier_usage.csv")
for provider in ("Nebius", "OpenRouter"):
    entries = [r for r in usage if r["provider"] == provider]
    print(provider, *(
        sum(int(r[k]) for r in entries)
        for k in ("responses", "input_tokens", "completion_tokens")
    ))
```
