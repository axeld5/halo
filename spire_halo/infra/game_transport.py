"""Private, controller-initiated stdio channels for the same engine worker."""

import hashlib
import json
import subprocess
import sys
import tarfile
import tempfile
from contextlib import contextmanager
from pathlib import Path

from spire_halo.infra.bundle import remote_sts2_env, stage_linux_bundle

WORKER = "python -u -m spire_halo.infra.game_worker"
ROOT = "/tmp/ascension"
MOUNT = ROOT + "/runtime"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def stage(directory, game):
    root = directory / "payload"
    manifest = stage_linux_bundle(game_dir=game, out_dir=root / "runtime", mount_root=MOUNT, target_arch="x64")
    if (
        manifest["game_version"] != "v0.114.0"
        or digest(root / "runtime/game/sts2.dll") != "4ddce0785ee4486140b4689e1232fdb2dfa410ce24b400946dc6e947c8eadfab"
        or digest(root / "runtime/headless/Sts2Headless.dll")
        != "297e9c78ae00db118f244f862830e474b31347eb4bc5e6471a538432502aa887"
    ):
        raise ValueError("unexpected engine build")
    archive = directory / "worker.tar.gz"
    package = Path(__file__).resolve().parents[1]
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(root / "runtime", "runtime")
        for path in package.rglob("*.py"):
            if not path.is_symlink():
                tar.add(path, path.relative_to(package.parent))
    return archive


def events(chunks):
    buffer = b""
    for chunk in chunks:
        buffer += chunk
        while b"\n" in buffer:
            line, buffer = buffer.split(b"\n", 1)
            if line.startswith(b"GAME "):
                yield json.loads(line[5:])
    raise RuntimeError("game worker disconnected")


@contextmanager
def docker(game):
    with tempfile.TemporaryDirectory() as tmp:
        archive = stage(Path(tmp), game)
        env = remote_sts2_env(MOUNT, dotnet_bin="/opt/dotnet/dotnet")
        flags = [f"--env={k}={v}" for k, v in env.items()]
        cmd = [
            "docker",
            "run",
            "--rm",
            "-i",
            "--network=none",
            "--platform=linux/amd64",
            *flags,
            "-v",
            f"{archive}:/game.tgz:ro",
            "ascension-engine-check",
            "sh",
            "-ec",
            f"mkdir {ROOT} && cd {ROOT} && tar xzf /game.tgz && exec {WORKER} {MOUNT}",
        ]
        with local(cmd) as channel:
            yield channel


@contextmanager
def local(cmd=None):
    with subprocess.Popen(
        cmd or [sys.executable, "-u", "-m", "spire_halo.infra.game_worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    ) as proc:

        def send(data):
            proc.stdin.write(data.encode())
            proc.stdin.flush()

        try:
            yield events(proc.stdout), send
            send("{}\n")
            if proc.wait(timeout=10):
                raise RuntimeError("local worker failed")
        finally:
            if proc.poll() is None:
                proc.kill()


@contextmanager
def daytona(status, game, key):
    from daytona import CreateSandboxFromImageParams, Daytona, DaytonaConfig, Image, Resources  # noqa: PLC0415

    if key.stat().st_mode & 0o077:
        raise PermissionError("use chmod 600 on the private key file")
    client = Daytona(DaytonaConfig(api_key=key.read_text().strip()))
    image = Image.from_dockerfile(Path(__file__).with_name("game.Dockerfile"), strict_context=True)
    params = CreateSandboxFromImageParams(
        image=image,
        resources=Resources(cpu=4, memory=8, disk=10),
        public=False,
        ephemeral=True,
        network_block_all=True,
        ttl_minutes=55,
        auto_stop_interval=5,
    )
    with tempfile.TemporaryDirectory() as tmp:
        archive = stage(Path(tmp), game)
        status["payload_sha256"] = digest(archive)
        box = client.create(params, timeout=300)
        try:
            status.update(sandbox=box.id, deleted=False)
            box.fs.upload_file(str(archive), "/tmp/game.tgz", timeout=120)
            check = box.process.exec(
                f'test "$(uname -m)" = x86_64 && echo "{digest(archive)}  /tmp/game.tgz" | sha256sum -c - && mkdir {ROOT} && tar xzf /tmp/game.tgz -C {ROOT} && rm /tmp/game.tgz',
                timeout=60,
            )
            if check.exit_code:
                raise RuntimeError("worker staging failed")
            pty = box.process.create_pty_session(
                id="game", cwd=ROOT, envs=remote_sts2_env(MOUNT, dotnet_bin="/opt/dotnet/dotnet")
            )
            try:
                pty.wait_for_connection()
                pty.send_input(f"stty raw -echo && exec {WORKER} {MOUNT}\n")
                yield events(pty), pty.send_input
            finally:
                pty.disconnect()
        finally:
            client.delete(box, wait=True)
            status["deleted"] = True
