"""Measure both Halo checkouts in one GPU allocation. No package installation or source edits."""

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

SOURCE = Path(__file__).with_name("measure.py").read_text()
TRAINER = Path("halo/trainers/distillation/teacher_distillation.py")
# f46dfdbb0bd1217101ed308fd449485d0602d01e
BASE_DIGEST = "2b58651ed15061b7bad06db64752af5fe7db69665efa0520f491e08ffe7a78f3"
ENV = {"CUBLAS_WORKSPACE_CONFIG": ":4096:8", "PYTHONHASHSEED": "42", "TOKENIZERS_PARALLELISM": "false"}
ORDER = ("base", "head", "head", "base", "base", "head")


def fingerprints(root):
    return {p.relative_to(root): hashlib.sha256(p.read_bytes()).hexdigest() for p in (root / "halo").rglob("*.py")}


def check_trees(roots):
    base, head = (fingerprints(roots[key]) for key in ("base", "head"))
    if base.get(TRAINER) != BASE_DIGEST:
        raise ValueError("Expected the original teacher trainer from f46dfdbb")
    if set(base) != set(head) or {k for k in base if base[k] != head[k]} != {TRAINER}:
        raise ValueError("The only Halo Python source change must be the teacher trainer")
    return {"base": base[TRAINER], "head": head[TRAINER]}


def launch(root):
    env = {**os.environ, **ENV}
    env.setdefault("HF_HUB_CACHE", "/scratch/hub")
    start = time.monotonic()
    process = subprocess.run(
        [sys.executable, "-B", "-u", "-"], cwd=root, env=env, input=SOURCE, text=True, stdout=subprocess.PIPE
    )
    sys.stdout.write(process.stdout)
    process.check_returncode()
    (line,) = [line for line in process.stdout.splitlines() if line.startswith("POLICY_RESULT ")]
    return {**json.loads(line.split(" ", 1)[1]), "launch_seconds": time.monotonic() - start}


def parity(run):
    measures = [run["warmup"], *run["steps"]]
    return {
        **{
            key: run[key]
            for key in ("gpu", "uuid", "student", "teacher", "seed", "length", "batch", "rows", "initial", "final")
        },
        "updates": [[step[k] for k in ("loss", "grad_norm", "gradients")] for step in measures],
    }


def compare(roots, output):
    sources = check_trees(roots)
    runs = []
    result = {"measure_sha256": hashlib.sha256(SOURCE.encode()).hexdigest(), "runs": runs}
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        for index, side in enumerate(ORDER, start=1):
            sys.stderr.write(f"Measurement {index}/{len(ORDER)} on {side}\n")
            run = {"side": side, **launch(roots[side])}
            runs.append(run)
            stream.seek(0)
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.truncate()
            stream.flush()
            if run["source"] != sources[side] or parity(run) != parity(runs[0]):
                raise ValueError(f"Source or training parity failed on launch {index}, see {output}")
        result["medians"] = {
            side: {
                key: statistics.median(r[key] for r in runs if r["side"] == side) for key in ("seconds", "peak_bytes")
            }
            for side in roots
        }
        stream.seek(0)
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.truncate()
    sys.stdout.write(json.dumps(result["medians"]) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--print-command", action="store_true", help="Print a one-side command valid in either checkout"
    )
    args = parser.parse_args()
    if args.print_command:
        env = " ".join(f"{key}={value}" for key, value in ENV.items())
        sys.stdout.write(f"{env} python -B -u - <<'PY'\n{SOURCE}PY\n")
    elif not args.base or not args.output:
        parser.error("--base and --output are required for comparison")
    else:
        compare({"base": args.base.resolve(), "head": Path.cwd()}, args.output)


if __name__ == "__main__":
    main()
