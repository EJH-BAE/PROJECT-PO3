import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "PyTorch is installed in the WSL training environment")
class TorchTrainingTests(unittest.TestCase):
    def test_cpu_training_saves_and_resumes_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory(prefix="po3-torch-test-") as temporary:
            work = Path(temporary)
            corpus = work / "corpus"
            corpus.mkdir()
            (corpus / "one.py").write_text(
                "def add(a, b): return a + b\n" * 40, encoding="utf-8"
            )
            (corpus / "two.py").write_text(
                "def sub(a, b): return a - b\n" * 40, encoding="utf-8"
            )
            output = work / "model"
            command = [
                sys.executable,
                str(ROOT / "train_po3_torch.py"),
                "--data-dir",
                str(corpus),
                "--output-dir",
                str(output),
                "--batch-size",
                "1",
                "--context-length",
                "8",
                "--d-model",
                "16",
                "--layers",
                "1",
                "--heads",
                "4",
                "--vocab-size",
                "258",
                "--validation-ratio",
                "0.2",
                "--eval-interval",
                "2",
                "--eval-iters",
                "1",
                "--log-interval",
                "1",
                "--max-corpus-mib",
                "1",
                "--device",
                "cpu",
                "--precision",
                "fp32",
                "--iterations",
                "1",
            ]
            first = subprocess.run(
                command,
                cwd=ROOT,
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn("validation loss", first.stdout)
            continued = subprocess.run(
                command + ["--resume"],
                cwd=ROOT,
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn("step       2/2", continued.stdout)
            values = json.loads((output / "config.json").read_text(encoding="utf-8"))
            self.assertEqual(values["torch_step"], 2)
            self.assertTrue((output / "model.safetensors").is_file())


if __name__ == "__main__":
    unittest.main()
