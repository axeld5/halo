"""Run the tiny Halo adapter round trip on one H100 with no game, model downloads or persistent volumes.

From the checkout root run `modal run -m spire_halo.infra.verify_halo::verify`.
"""

import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import modal

from spire_halo.infra.jobs import HALO_HOPPER_IMAGE, PACKAGE_IGNORE, REMOTE_PACKAGE_DIR, REMOTE_WORKSPACE

app = modal.App("spire-halo-verify")
image = (
    modal.Image.from_registry(HALO_HOPPER_IMAGE)
    .entrypoint([])
    .env({"PYTHONPATH": str(REMOTE_WORKSPACE), "HF_HUB_OFFLINE": "1", "WANDB_MODE": "disabled"})
    .add_local_dir(
        Path(__file__).resolve().parents[1], remote_path=str(REMOTE_PACKAGE_DIR), ignore=list(PACKAGE_IGNORE)
    )
)
TEST = "spire_halo/tests/test_colab_canary.py::test_halo_adapter_round_trip"


def require_pass(report: Path) -> None:
    """A skipped or uncollected test must never certify the adapter."""
    cases = ET.parse(report).findall(".//testcase")
    if (
        len(cases) != 1
        or cases[0].get("name") != TEST.split("::")[-1]
        or any(item.tag in {"failure", "error", "skipped"} for item in cases[0])
    ):
        raise RuntimeError(f"Expected one passing {TEST}. See the pytest output above.")


@app.function(image=image, gpu="H100", cpu=2, memory=8192, timeout=180, retries=0, max_containers=1)
def verify() -> str:
    """Require CUDA and a successful training, save, reload and inference cycle."""
    with tempfile.TemporaryDirectory() as temp:
        report = Path(temp) / "results.xml"
        subprocess.run(
            [sys.executable, "-c", "import torch; print(torch.cuda.get_device_name(0)); import halo"],
            cwd=REMOTE_WORKSPACE,
            check=True,
        )
        subprocess.run(
            [sys.executable, "-m", "pytest", "-q", "-rs", "-s", TEST, f"--junitxml={report}"],
            cwd=REMOTE_WORKSPACE,
            check=True,
        )
        require_pass(report)
    return f"Passed {TEST} on {HALO_HOPPER_IMAGE}"
