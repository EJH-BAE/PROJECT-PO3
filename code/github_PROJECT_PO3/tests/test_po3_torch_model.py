import importlib.util
import json
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
HAS_TORCH = importlib.util.find_spec("torch") is not None


@unittest.skipUnless(HAS_TORCH, "PyTorch is installed in the WSL training environment")
class TorchModelTests(unittest.TestCase):
    def test_forward_shape_and_causal_mask(self) -> None:
        import torch

        from po3_torch_model import ModelConfig, Po3LanguageModel

        torch.manual_seed(0)
        model = Po3LanguageModel(
            ModelConfig(
                vocab_size=32,
                context_length=8,
                d_model=16,
                n_layers=1,
                n_heads=4,
            )
        ).eval()
        with torch.inference_mode():
            first = model(torch.tensor([[1, 2, 3]]))[:, :2, :]
            changed_future = model(torch.tensor([[1, 2, 9]]))[:, :2, :]
        self.assertEqual(tuple(first.shape), (1, 2, 32))
        self.assertTrue(torch.allclose(first, changed_future))

    def test_existing_mlx_checkpoint_loads_strictly_when_present(self) -> None:
        import torch
        from safetensors.torch import load_file

        from po3_torch_model import ModelConfig, Po3LanguageModel

        model_dir = ROOT / "runs" / "po3-84m"
        checkpoint = model_dir / "model.safetensors"
        config_path = model_dir / "config.json"
        if not checkpoint.is_file() or not config_path.is_file():
            self.skipTest("The 84M checkpoint is not present in this workspace")
        values = json.loads(config_path.read_text(encoding="utf-8"))
        config = ModelConfig(
            **{
                key: values[key]
                for key in ("vocab_size", "context_length", "d_model", "n_layers", "n_heads")
            }
        )
        model = Po3LanguageModel(config)
        model.load_state_dict(load_file(str(checkpoint), device="cpu"), strict=True)
        self.assertGreater(sum(parameter.numel() for parameter in model.parameters()), 80_000_000)


if __name__ == "__main__":
    unittest.main()
