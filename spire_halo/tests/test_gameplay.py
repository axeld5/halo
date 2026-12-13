"""Private gameplay protocol checks without cloud resources."""

import io
import json
from argparse import Namespace

import pytest

from spire_halo.evaluation.paired_runs import compare
from spire_halo.infra import gameplay
from spire_halo.infra.game_transport import events
from spire_halo.infra.game_worker import SEEDS
from spire_halo.infra.gameplay import diagnostic, exchange, seeds


def test_frozen_list(tmp_path):
    path = tmp_path / "roots"
    path.write_text("\n".join(SEEDS) + "\n")
    assert seeds(path) == SEEDS
    for wrong in [SEEDS[::-1], SEEDS[:-1], ["TRAIN", *SEEDS[1:]], ["EVAL_FINAL_ASC_V1_0001", *SEEDS[1:]]]:
        path.write_text("\n".join(wrong) + "\n")
        with pytest.raises(ValueError):
            seeds(path)


def test_pty():
    stream = events([b"shell prompt\r\nGA", b'ME {"request":1}\r\nGAME {"done":true}\n'])
    assert next(stream) == {"request": 1}
    assert next(stream) == {"done": True}
    with pytest.raises(RuntimeError, match="disconnected"):
        next(stream)


def test_bridge():
    request = {"request": 1, "legal": [[4, 5]], "prompts": [[]]}
    result = {"seed": SEEDS[0]}
    stream = iter([request, {"result": result}, {"done": True}])
    sent = []
    saved = []
    exchange((stream, sent.append), diagnostic, SEEDS[:1], 1, io.StringIO(), saved.append)
    assert saved == [result]
    assert json.loads(sent[1]) == diagnostic(request)


@pytest.mark.parametrize(
    "reply", [{"request": 0, "texts": ["4"]}, {"request": 1, "texts": ["99"]}, {"request": 1, "texts": []}]
)
def test_bad_reply(reply):
    sent = []
    stream = iter([{"request": 1, "legal": [[4, 5]], "prompts": [[]]}])
    with pytest.raises(ValueError):
        exchange((stream, sent.append), lambda _: reply, SEEDS[:1], 1, io.StringIO(), sent.append)
    assert len(sent) == 1


def test_act1_is_binary():
    def summary(acts):
        return {
            "config": {
                "seed": 42,
                "seeds": SEEDS[:2],
                "temperature": 0,
                "prompt_mode": "compact",
                "batch_size": 1,
                "character": "IRONCLAD",
                "ascension": 10,
                "stop_after_act": None,
            },
            "per_run": [
                {"seed": s, "acts_cleared": a, "floor": 20, "run_won": False}
                for s, a in zip(SEEDS[:2], acts, strict=True)
            ],
        }

    result = compare(summary([0, 2]), summary([1, 1]))
    assert result["act1_clear"]["gains"] == 1
    assert result["act1_clear"]["delta"] == 0.5
    assert result["acts_cleared"]["delta"] == 0


def test_daytona_cleanup_on_upload_failure(tmp_path, monkeypatch):
    sdk = pytest.importorskip("daytona")
    from spire_halo.infra import game_transport  # noqa: PLC0415

    key = tmp_path / "test.key"
    key.write_text("test")
    key.chmod(0o600)
    deleted = []

    class Sandbox:
        id = "private-test"

        @property
        def fs(self):
            return self

        def upload_file(self, *args, **kwargs):
            raise TimeoutError("upload")

    class Client:
        def create(self, params, timeout):
            assert params.network_block_all and params.ephemeral and not params.public
            assert params.ttl_minutes == 55
            return Sandbox()

        def delete(self, box, wait):
            assert wait
            deleted.append(box.id)

    monkeypatch.setattr(sdk, "Daytona", lambda cfg: Client())
    monkeypatch.setattr(game_transport, "stage", lambda *args: key)
    status = {}
    with pytest.raises(TimeoutError, match="upload"), game_transport.daytona(status, None, key):
        pytest.fail("unexpected worker")
    assert deleted == ["private-test"] and status["deleted"]


def test_worker_frames_first_event_after_shell_control_sequence(capsys):
    from spire_halo.infra.game_worker import emit  # noqa: PLC0415

    emit(replay=True, choices=3)
    chunks = [b"\x1b[?2004l\r", capsys.readouterr().out.encode()]
    assert next(events(chunks)) == {"replay": True, "choices": 3}


def test_replay_detects_drift_and_handles_partial_batch():
    from spire_halo.infra.game_replay import replay  # noqa: PLC0415

    rows = []
    for i in range(1, 6):
        event = {"request": i, "prompts": [[]], "legal": [[0, 1]]}
        rows.append({"event": event, "reply": diagnostic(event)})
    rows[2]["reply"] = diagnostic({"request": 3, "legal": [[1]]})
    assert replay(rows, diagnostic) == {"decisions": 5, "differences": [{"request": 3, "singleton": 1, "batch": 0}]}


def test_positions_stay_on_controller():
    request = {"request": 1, "prompts": [[], []], "legal": [[0], [1]], "positions": [[SEEDS[0], 0], [SEEDS[1], 0]]}

    def choose(event):
        assert "positions" not in event
        return diagnostic(event)

    trace = io.StringIO()
    stream = iter([request, *[{"result": {"seed": s, "decisions": 1}} for s in SEEDS[:2]], {"done": True}])
    exchange((stream, lambda _: None), choose, SEEDS[:2], 4, trace, lambda _: None)
    assert json.loads(trace.getvalue())["positions"] == [[SEEDS[0], 0], [SEEDS[1], 0]]


@pytest.fixture
def cached_pilot(tmp_path):
    seeds_path = tmp_path / "neon/expansion_v2/dev_val_25_seeds.txt"
    seeds_path.parent.mkdir(parents=True)
    seeds_path.write_text("\n".join(SEEDS) + "\n")
    args = Namespace(private=tmp_path, count=1, batch=4, modal=False, docker=False, daytona=False, minutes=1)
    out = tmp_path / "games"
    out.mkdir()
    _, _, protocols = gameplay.prepare(args, out)
    folder = out / "diagnostic"
    folder.mkdir()
    gameplay.write(folder / "protocol.json", protocols["diagnostic"])
    gameplay.write(
        folder / (SEEDS[0] + ".json"),
        {
            "seed": SEEDS[0],
            **gameplay.RULES,
            "floor": 7,
            "act": 1,
            "victory": False,
            "act_cleared": False,
            "invalid_actions": 0,
            "acts_cleared": 0,
            "truncated": False,
            "stuck": False,
            "decisions": 45,
            "invalid_terminated": False,
            "run_won": False,
            "defeat": True,
        },
    )
    for path in [folder / "runs.json", out / "paired.json"]:
        gameplay.write(path, {"runs": 1})
    (out / "SHA256SUMS").write_text(gameplay.manifest(out))
    return args, out


@pytest.mark.parametrize("change", ["overwrite", "add", "delete", "manifest", "batch"])
def test_resume_rejects_drift_without_resealing(cached_pilot, change):
    args, out = cached_pilot
    path = out / "diagnostic" / (SEEDS[0] + ".json")
    if change == "batch":
        args.batch = 1
    elif change == "delete":
        path.unlink()
    elif change == "add":
        (out / "extra").touch()
    elif change == "manifest":
        (out / "SHA256SUMS").unlink()
    else:
        path.write_text("{}")
    before = {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}
    with pytest.raises(ValueError, match="protocol|checksum"):
        gameplay.attempt(args, out)
    assert before == {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}


def test_interrupted_expansion_removes_pilot_summaries_and_retains_seed(cached_pilot, monkeypatch):
    args, out = cached_pilot
    args.count = 25

    def disconnect():
        raise ConnectionError

    monkeypatch.setattr(gameplay, "local", disconnect)
    with pytest.raises(ConnectionError):
        gameplay.attempt(args, out)
    assert not (out / "paired.json").exists()
    assert not (out / "diagnostic" / "runs.json").exists()
    assert (out / "diagnostic" / (SEEDS[0] + ".json")).is_file()
    assert gameplay.prepare(args, out)[0] == SEEDS
    args.count = 1
    with pytest.raises(ValueError, match="shrink"):
        gameplay.attempt(args, out)


def test_eight_slot_replay_preserves_partial_tail():
    from spire_halo.infra.game_replay import replay  # noqa: PLC0415

    sizes = []

    def choose(event):
        sizes.append(len(event["legal"]))
        return diagnostic(event)

    rows = []
    for i in range(1, 11):
        event = {"request": i, "prompts": [[]], "legal": [[0, 1]]}
        rows.append({"event": event, "reply": diagnostic(event)})
    assert replay(rows, choose, width=8) == {"decisions": 10, "differences": []}
    assert sizes == [8, 2]
    with pytest.raises(ValueError, match="width"):
        replay(rows, choose, width=16)


@pytest.mark.parametrize("flag", ["truncated", "stuck", "infrastructure_failure"])
def test_resealed_incomplete_pilot_never_counts(cached_pilot, flag):
    args, out = cached_pilot
    path = out / "diagnostic" / (SEEDS[0] + ".json")
    gameplay.write(path, json.loads(path.read_text()) | {flag: True, "acts_cleared": 1})
    (out / "SHA256SUMS").write_text(gameplay.manifest(out))
    with pytest.raises(ValueError, match="incomplete run|infrastructure_failure"):
        gameplay.prepare(args, out)


def test_decoder_protocol_is_opt_in(monkeypatch):
    original = {"base": ({"policy": "hf"}, {})}
    monkeypatch.setattr(gameplay, "configs", lambda training: original)
    args = Namespace(scale_plan=None, calls=None, natural_call=None, prefix_decoding=True)
    assert gameplay.policies(args, None)["base"][0]["decoder"] == "prefix"
    args.prefix_decoding = False
    assert "decoder" not in gameplay.policies(args, None)["base"][0]


def test_warm_worker_checks_adapter_before_decoding(monkeypatch):
    pytest.importorskip("modal")
    from spire_halo.infra import game_inference  # noqa: PLC0415
    from spire_halo.policies import hf_backend  # noqa: PLC0415

    monkeypatch.setattr(game_inference, "hashes", lambda root: {"file": "original"})
    monkeypatch.setattr(hf_backend, "HFPolicyBackend", lambda *args, **kwargs: object())
    choose = game_inference.Inference().choose.local
    event = {"prompts": [], "legal": [], "request": 1}
    monkeypatch.setenv("MODAL_REGION", "us-south")
    cold = choose("kl", {"file": "original"}, event, profile=True)
    assert cold["worker"]["new_backend"] and cold["worker"]["region"] == "us-south"
    assert cold["worker"]["decode_s"] >= 0 and cold["worker"]["setup_s"] >= 0
    assert not choose("kl", {"file": "original"}, event, profile=True)["worker"]["new_backend"]
    assert choose("kl", {"file": "original"}, event) == {"request": 1, "texts": []}
    with pytest.raises(ValueError, match="adapter mismatch"):
        choose("kl", {"file": "different"}, event, decoder="prefix")
    with pytest.raises(ValueError, match="unsupported gameplay decoder"):
        choose("kl", {"file": "original"}, event, decoder="unknown")


@pytest.mark.parametrize("level", [0, 5, 10])
def test_difficulty_job(level):
    sent = []
    seed = SEEDS[0]
    stream = iter([{"result": {"seed": seed}}, {"done": True}])
    exchange((stream, sent.append), diagnostic, [seed], 1, io.StringIO(), lambda row: None, ascension=level)
    assert json.loads(sent[0]).get("ascension", 10) == level
    assert gameplay.RULES["ascension"] == 10
