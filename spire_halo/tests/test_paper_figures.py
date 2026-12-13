"""Contract checks for the paper figure exports using temporary synthetic data."""

import json
import tempfile
import unittest
from pathlib import Path

from spire_halo.evaluation.paper_figures import architecture, interval, load, render


class PaperFigures(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.index = self.root / "index.json"
        records = []
        for i in range(2):
            config = {
                "model": "toy",
                "adapter": str(i),
                "seed": 42,
                "temperature": 0,
                "policy": "hf",
                "prompt_mode": "compact",
                "character": "IRONCLAD",
                "ascension": 10,
                "seeds": ["a", "b"],
                "stop_after_act": None,
                "constrain_legal_actions": True,
                "eval_data": "test",
            }
            off = {"config": config, "decisions": 4, "top1_teacher_agreement": 0.5}
            game = {
                "config": config,
                "invalid_terminations": 0,
                "stuck_runs": 0,
                "truncations": 0,
                "per_run": [
                    {"seed": "b", "floor": 20, "acts_cleared": 1},
                    {"seed": "a", "floor": 4 + i, "acts_cleared": i},
                ],
            }
            rec = {"label": str(i), "family": "toy", "method": "sft", "examples": 4, "steps": 1, "tokens": 20}
            for k, data in (("offline", off), ("game", game)):
                rec[k] = f"{k}{i}.json"
                (self.root / rec[k]).write_text(json.dumps(data))
            records.append(rec)
        self.index.write_text(json.dumps(records))

    def test_figures(self):
        rows, digests = load(self.index)
        self.assertEqual(len(digests), 5)
        self.assertEqual(rows[0]["floor"].tolist(), [4, 20])
        self.assertEqual(interval(rows[1]["clear"] - rows[0]["clear"]).tolist(), [0, 1])
        self.assertEqual(render(rows, "survival").axes[0].lines[0].get_ydata()[5], 0.5)
        self.assertEqual(
            render(rows, "gap").axes[0].collections[0].get_offsets()[0].tolist(),
            [0.5, 0.5],
        )
        self.assertEqual(render(rows, "ablation").axes[0].collections[-1].get_offsets()[0, 0], 0.5)
        rows[1]["examples"] = 8
        with self.assertRaises(ValueError):
            render(rows, "ablation")
        for fig in (
            architecture(),
            *(render(rows, k) for k in ("scaling", "gap", "survival")),
        ):
            fig.savefig(self.root / "test.svg")
            self.assertIn("<svg", (self.root / "test.svg").read_text())

    def test_incomplete_or_unpaired(self):
        path = self.root / "game1.json"
        data = json.loads(path.read_text())
        for patch in (
            {"truncations": 1},
            {"config": data["config"] | {"ascension": 0}},
            {"per_run": data["per_run"][:1]},
            {"per_run": data["per_run"][:1] * 2},
        ):
            path.write_text(json.dumps(data | patch))
            with self.assertRaises(ValueError):
                load(self.index)
