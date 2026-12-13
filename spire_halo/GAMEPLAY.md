# Private development gameplay

Run from the repository root with Python 3.12. The controller reads the frozen
25-root file in ../ascension-private/neon/expansion_v2 and the three offline
configs in ../ascension-private/training/comparison. It never generates final
seeds. The default experiment uses the first legal action to exercise the real
engine. Keep diagnostic results out of the research report.

```sh
python3 -m venv ../ascension-private/gameplay/venv
V=../ascension-private/gameplay/venv/bin
"$V/pip" install daytona==0.240.0 modal==1.7.0 pyyaml pytest
"$V/python" -m pytest -q spire_halo/tests/test_gameplay.py
"$V/python" -m spire_halo.infra.gameplay native_check --batch 4 --count 25
docker build --platform linux/amd64 -t ascension-engine-check - < spire_halo/infra/game.Dockerfile
"$V/python" -m spire_halo.infra.gameplay linux_check --docker --batch 4 --count 25
```

Docker and Daytona use the x64 game under /tmp/sts2_colab_bundle_x64/game
(override with --game), the local headless build and its catalog. Both verify
the staged manifest on Linux. Only the game bundle and Python sources go to
the private worker. No teacher checkpoint is required for student gameplay.

## Cloud pilot

Confirm staging rights, provider limits, current prices and a budget before launch.
Store a scoped Daytona API key in ~/.config/ascension/daytona.key with mode 600.
Use the organization with credits. The controller uses the authenticated SDK PTY
and Modal client. No public model endpoint or sandbox credentials are needed.
The sandbox requests 4 CPUs, 8 GiB RAM, 10 GiB disk and blocked outbound traffic.
The controller requests deletion with wait=True and the sandbox has a 55-minute
lifetime. The controller alarm defaults to 15 minutes. Timeouts are not billing caps.
Check the provider dashboards for actual charges and cleanup after interruptions.

```sh
# Paid CPU diagnostic
"$V/python" -m spire_halo.infra.gameplay daytona_check --daytona
# Paid paired pilot using the existing private Modal cache and two adapters
"$V/python" -m spire_halo.infra.gameplay pilot --daytona --modal --batch 4
```

Omit --daytona for native CPU plus Modal. Use --docker for local Linux plus
Modal. The pilot has one active seed per arm even with batch capacity four.
Review the pilot before expanding with the same arguments and --count 25.
Compare singleton and batched inference separately before interpreting results.
The runner resumes missing seeds only. Keep the same experiment name and settings.
Each attempt writes private traces, status, checksums and per-seed files under
../ascension-private/gameplay/NAME. An interrupted round can leave a partial trace.
Check truncations, stuck games and invalid terminations before reporting paired
intervals. A single seed is a transport check only. Teacher distribution parity
requires Neon's separate AlphaDefect reference replay.

## Replay and trace integrity

After the one-seed pilot, run the following paid replay before increasing the seed count.

```sh
"$V/python" -m spire_halo.infra.game_replay ../ascension-private/gameplay/pilot
```

The check replays consecutive groups of up to four recorded prompts for each policy,
or eight when the pilot was configured with --batch 8.
It compares parsed legal actions with the original singleton decisions, writes
pilot_replay.json next to the pilot and exits nonzero on any change. Keep the
original pilot directory intact. Copy it to a new experiment name to resume with
--count 25. Check the attempt status before using results. Before resuming, the controller verifies
the entire checksum manifest and all cached protocols. A changed file or a smaller
seed count aborts before opening a worker. Keep the output directory dedicated to
the controller. A hard kill may leave unverified files. Resume from an intact
copy in that case.

Up to four or eight active CPU games can share a request. Each prompt is decoded individually on the
GPU because joint padded decoding changed four of 151 decisions in the A10 pilot.
The controller retains seed and zero-based decision index in each trace's positions
array and removes these identifiers before inference. The initial singleton pilot
may lack positions. Its request number minus one is the decision index.

## Recovery pilot on training roots

Use the local engine and AlphaDefect CPU environment with the Modal SDK, a private
cached SFT adapter and an approved GPU budget. The following paid experiment
uses only the four existing training roots 0024 through 0027. It creates a new
private output directory. Set CKPT to the pinned Ironclad checkpoint.

```sh
python3 -m spire_halo.infra.recovery --ckpt "$CKPT" --out ../ascension-private/gameplay/recovery_trial
```

SFT plays until the first combat menu where its action gives up at least 0.5
in teacher probability versus the teacher's top choice. In the first branch,
SFT plays its choice. In the control, the engine replays the same prefix and
AlphaDefect chooses at that menu. Both continuations use AlphaDefect until
defeat or Act 1 clearance. A run without a qualifying choice has no control.
The gap is a disagreement signal. It does not measure damage or win probability.

Inspect pairs.json and the two traces per matched root. Steps absent from the
control use visible prompt digests invariant to action numbering. They may
include small HP differences. Their count is not a count of independent samples.
The raw KL and label rows share source IDs across branches. Keep these private
and separate from evaluation. Before any training, tag variant IDs, retain the
original root, screen against held-out prompts, and deduplicate against the
selected training corpus. Never count either continuation as a student victory.

## Student-visited states

To isolate supervision on the student's own state distribution, run the following
separate paid collection on the first 25 training roots of the expansion.

```sh
python3 -m spire_halo.infra.student_states --ckpt "$CKPT" --out ../ascension-private/gameplay/student_states_trial
```

The two frozen adapters play through defeat or Act 1 clearance on roots 0024–0048.
The local CPU teacher scores the live frame. Only compact prompts, legal IDs and
a request counter go to the private inference function. The teacher never chooses
a move. The output pairs a KL target and a diagnostic label for every decision,
including the student's actual action and the difference in teacher probability
between that choice and the teacher's top choice. A large difference need not
mean a worse terminal outcome.

Check complete.json and verify both sets of 25 files before processing. These
are raw training candidates. Deduplicate them across the two adapters and the
expert corpus, quarantine held-out prompt matches, and keep source seed IDs
through sampling. Treat the two visits to each root as dependent. Never mix
these experiments into live development metrics.

## Optional health summaries

With compact prompts, use `--health-summary rest_v1` for rest sites only.
Use `--health-summary health_v1` to include all decisions and combat arithmetic.
Omitting the flag preserves the original observations. Use the same scope during
export, training and evaluation. Both options leave the action menu unchanged.
The full-run benchmark accepts the flag with a language model policy.
The private gameplay controller requires `--modal` and a new experiment directory.
Pass the same scope to `game_replay` when verifying a pilot.

The line immediately before the action menu reports integer HP percentage, a
band computed from the exact HP ratio, and missing HP. Critical means at most
one quarter, low means above one quarter through one half. These bands describe
health without prescribing an action.

In combat the full version sums displayed Attack and DeathBlow damage times
hits, then subtracts the player's current block once. The estimate ignores
powers, future choices, triggered effects and changes to intent. It is omitted
if enemy intents are missing or unrecognized. It is not a simulator prediction.

## Single-host development timing

Use `spire_halo.infra.fast_panel.run_panel` on a private host that already has the engine, .NET runtime, model and adapter. Pass a constrained compact backend to keep inference in the controller process. The CPU worker runs as a local subprocess. This avoids one network round trip per decision group. By default each prompt gets its own greedy forward path.

```python
from pathlib import Path
from spire_halo.infra.fast_panel import run_panel
from spire_halo.policies.hf_backend import HFPolicyBackend
from spire_halo.policies.hf_chat import GEMMA_E2B

backend = HFPolicyBackend(GEMMA_E2B, adapter_path=adapter, device_map="cuda",
                          mode="compact", constrain_legal_actions=True, seed=42)
try:
    result = run_panel(backend, Path(output_dir), count=25, ascension=0, width=4)
finally:
    backend.unload()
```

Use a new private output directory per measurement. The caller verifies the model and adapter hashes. The host writes the pilot seed separately, then the remaining seeds in the same fixed development order. Set count to 1 for the pilot alone. Compare recorded decisions and outcomes before using a new host or decoder for gameplay conclusions. Timing includes lazy model loading when the backend starts unloaded. The diagnostic summary is separate from the registered A10 selection protocol.

For the two-host Modal gameplay path, new trace rows include the worker region,
backend change flag, setup seconds and decode seconds under `worker`. Decode
time includes tokenization, generation and any lazy model load. Separate the
first request on a new backend before measuring steady-state performance.
Subtract setup and decode from the controller's `seconds` to estimate residual
call overhead. This includes scheduling, serialization and transport. Network
latency alone cannot be inferred from that residual.

For an Act 1 survival experiment pass `act1_only=True` to `run_panel`.
The engine stops on entering Act 2. Compare `act1_clears`, and keep the
full-run victory flag separate. Use the same flag with `verify_game` and
`validate_terminal_row`. The usual full-game comparisons reject capped
results. Difficulty defaults to A10 in both modes.

For compact decimal gameplay, `run_panel(..., decoder="selective")` and
`colocated --decoder selective` opt into projecting the last hidden state
onto legal token rows for single-token menus. This keeps the adapter active.
Multi-token menus use prefix decoding. The method returns greedy actions only.
Keep the reference backend for action probabilities, KL, compact label adapters
and registered comparisons. Check the decision trace for every model, adapter
and runtime before using timings. A changed action can change the entire run.

### Batching independent games

For exploratory throughput runs use a compact decimal backend with
`run_panel(backend, Path(output_dir), width=8, decoder="joint")` or
`colocated --width 8 --decoder joint` on allocated training seeds. Each
round sends one prompt and its ordered legal actions per live game in a
single backend call. The engine advances each game with its own reply,
then fills freed slots from the pending seeds. The pilot runs alone.

Batch composition can change greedy actions. Keep the singleton reference
for registered evaluation and single-game comparisons. To audit a panel,
pass the saved `config["batch_size"]` to `game_audit.decisions` as `width`.
Compare actions up to the first divergence per seed and replay each trace
against the engine. Report `total_decisions / elapsed_s` for throughput.
The summary also records `policy_s` and `rounds_by_live_games` so the
pilot and partially filled rounds are visible.

### Optional Inkling 2 Mini gate lookup

For exploratory batches of eight independent games, use a dedicated
`HFPolicyBackend` with BF16 experts on one CUDA GPU and Triton installed.
The lookup tabulates both FP32 factors of the softcapped SwiGLU over all
BF16 bit patterns. Entering the context warms the kernel and compares
packed gate outputs bit for bit with Transformers across the finite input
range. It restores the original expert gates on exit.

Use the same ordered development prompts and legal menus for both calls.

```python
from spire_halo.policies.inkling_gate import inkling_gate_lookup

backend.load()
options = dict(legal_action_ids_batch=menus, temperature=0)
reference = backend.generate_batch(prompts, **options)
with inkling_gate_lookup(backend._model):
    candidate = backend.generate_batch(prompts, **options)
for a, b in zip(reference, candidate, strict=True):
    assert (a.text, a.token_ids, a.action_logprobs) == (b.text, b.token_ids, b.action_logprobs)
```

Check parity on each adapter and runtime before timing. Keep the context
open across batches, synchronize CUDA around the timed region, and report
setup separately. Keep the singleton reference for registered evaluation.
