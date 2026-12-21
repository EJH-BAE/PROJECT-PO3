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
class CodeAdapterTests(unittest.TestCase):
    def test_adapter_freezes_chat_base_and_trains_new_layers(self) -> None:
        import torch

        from po3_code_adapter import Po3CodeAdapter
        from po3_torch_model import ModelConfig, Po3LanguageModel

        torch.manual_seed(7)
        base = Po3LanguageModel(
            ModelConfig(
                vocab_size=32,
                context_length=8,
                d_model=16,
                n_layers=1,
                n_heads=4,
            )
        )
        original = {
            name: value.detach().clone()
            for name, value in base.state_dict().items()
        }
        adapter = Po3CodeAdapter(base, adapter_layers=1)
        self.assertTrue(all(not parameter.requires_grad for parameter in base.parameters()))
        self.assertTrue(all(parameter.requires_grad for parameter in adapter.adapter_layers.parameters()))

        logits = adapter(torch.tensor([[1, 2, 3, 4]]))
        logits.sum().backward()

        self.assertEqual(tuple(logits.shape), (1, 4, 32))
        self.assertTrue(
            all(parameter.grad is None for parameter in base.parameters())
        )
        self.assertTrue(
            any(parameter.grad is not None for parameter in adapter.adapter_layers.parameters())
        )
        self.assertTrue(
            all(
                torch.equal(original[name], value)
                for name, value in base.state_dict().items()
            )
        )

    def test_cpu_training_saves_resumes_and_preserves_chat_checkpoint(self) -> None:
        from safetensors.torch import save_file
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

        from po3_chat_data import CHAT_SPECIAL_TOKENS
        from po3_torch_model import ModelConfig, Po3LanguageModel

        with tempfile.TemporaryDirectory(prefix="po3-code-adapter-test-") as temporary:
            work = Path(temporary)
            base_dir = work / "chat"
            base_dir.mkdir()
            tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
            tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
            tokenizer.decoder = decoders.ByteLevel()
            tokenizer.train_from_iterator(
                [
                    "def add(a, b): return a + b\n" * 20,
                    "def subtract(a, b): return a - b\n" * 20,
                ],
                trainers.BpeTrainer(
                    vocab_size=300,
                    min_frequency=1,
                    special_tokens=CHAT_SPECIAL_TOKENS,
                    initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                ),
            )
            tokenizer.save(str(base_dir / "tokenizer.json"))
            config = ModelConfig(
                vocab_size=tokenizer.get_vocab_size(),
                context_length=8,
                d_model=16,
                n_layers=1,
                n_heads=4,
            )
            model = Po3LanguageModel(config)
            save_file(model.state_dict(), str(base_dir / "model.safetensors"))
            (base_dir / "config.json").write_text(
                json.dumps({**config.to_dict(), "training_stage": "chat"}),
                encoding="utf-8",
            )
            base_before = (base_dir / "model.safetensors").read_bytes()

            corpus = work / "corpus"
            corpus.mkdir()
            (corpus / "one.py").write_text(
                "def add(a, b): return a + b\n" * 30, encoding="utf-8"
            )
            (corpus / "two.py").write_text(
                "def subtract(a, b): return a - b\n" * 30, encoding="utf-8"
            )
            output = work / "adapter"
            command = [
                sys.executable,
                str(ROOT / "train_po3_code_adapter.py"),
                "--base-model-dir",
                str(base_dir),
                "--data-dir",
                str(corpus),
                "--output-dir",
                str(output),
                "--iterations",
                "1",
                "--batch-size",
                "1",
                "--context-length",
                "8",
                "--adapter-layers",
                "1",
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
            ]
            subprocess.run(command, cwd=ROOT, check=True, capture_output=True, text=True)
            subprocess.run(
                command + ["--resume"],
                cwd=ROOT,
                check=True,
                capture_output=True,
                text=True,
            )

            saved = json.loads((output / "adapter_config.json").read_text(encoding="utf-8"))
            self.assertEqual(saved["torch_step"], 2)
            self.assertTrue((output / "code_adapter.safetensors").is_file())
            self.assertEqual((base_dir / "model.safetensors").read_bytes(), base_before)
            generated = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "generate_po3_code.py"),
                    "--base-model-dir",
                    str(base_dir),
                    "--adapter-dir",
                    str(output),
                    "--device",
                    "cpu",
                    "--max-new-tokens",
                    "2",
                    "--temperature",
                    "0",
                    "--prompt",
                    "def add(a, b):",
                ],
                cwd=ROOT,
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIsInstance(generated.stdout, str)


if __name__ == "__main__":
    unittest.main()
