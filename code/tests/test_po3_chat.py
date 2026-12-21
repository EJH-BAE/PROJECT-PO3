import importlib.util
import json
import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from po3_chat_data import canonical_language, validate_messages


ROOT = Path(__file__).resolve().parents[1]
HAS_TORCH = importlib.util.find_spec("torch") is not None


class ChatDataTests(unittest.TestCase):
    def test_language_aliases_and_message_validation(self) -> None:
        self.assertEqual(canonical_language("Korean"), "ko")
        self.assertEqual(canonical_language("eng"), "en")
        self.assertIsNone(canonical_language("Japanese"))
        with self.assertRaisesRegex(ValueError, "alternate"):
            validate_messages(
                [
                    {"role": "user", "content": "Hello"},
                    {"role": "user", "content": "Again"},
                    {"role": "assistant", "content": "Done"},
                ]
            )

    def test_oasst_review_flags_exclude_sensitive_messages(self) -> None:
        from prepare_po3_chat_data import _has_safety_review_flag

        self.assertTrue(
            _has_safety_review_flag(
                {"labels": {"name": ["pii", "quality"], "value": [1.0, 0.8]}}
            )
        )
        self.assertTrue(
            _has_safety_review_flag(
                {"labels": {"hate_speech": {"value": 0.25, "count": 3}}}
            )
        )
        self.assertFalse(
            _has_safety_review_flag(
                {"labels": {"quality": {"value": 0.9, "count": 3}}}
            )
        )

    @unittest.skipUnless(HAS_TORCH, "PyTorch is installed in the WSL training environment")
    def test_only_assistant_answer_tokens_receive_training_targets(self) -> None:
        from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

        from po3_chat_data import (
            CHAT_SPECIAL_TOKENS,
            END_OF_TURN,
            ROLE_TOKENS,
        )
        from train_po3_chat import serialize_training_windows

        tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
        tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tokenizer.decoder = decoders.ByteLevel()
        tokenizer.train_from_iterator(
            ["Please answer clearly.", "A helpful answer."],
            trainers.BpeTrainer(
                vocab_size=300,
                min_frequency=1,
                special_tokens=CHAT_SPECIAL_TOKENS,
                initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            ),
        )
        record = {
            "language": "en",
            "messages": [
                {"role": "user", "content": "Please answer clearly."},
                {"role": "assistant", "content": "A helpful answer."},
            ],
        }
        windows = serialize_training_windows(record, tokenizer, 128)
        self.assertEqual(len(windows), 1)
        window = windows[0]
        user_id = tokenizer.token_to_id(ROLE_TOKENS["user"])
        assistant_id = tokenizer.token_to_id(ROLE_TOKENS["assistant"])
        end_turn_id = tokenizer.token_to_id(END_OF_TURN)
        user_position = int(np.where(window.inputs == user_id)[0][0])
        assistant_position = int(np.where(window.inputs == assistant_id)[0][0])
        self.assertTrue(np.all(window.targets[user_position:assistant_position] == -100))
        self.assertNotEqual(int(window.targets[assistant_position]), -100)
        self.assertIn(end_turn_id, window.targets)

    @unittest.skipUnless(HAS_TORCH, "PyTorch is installed in the WSL training environment")
    def test_epoch_sampling_has_equal_korean_and_english_windows(self) -> None:
        from train_po3_chat import TrainingWindow, make_balanced_epoch_indices

        windows = [
            TrainingWindow(
                inputs=np.asarray([index], dtype=np.int32),
                targets=np.asarray([index], dtype=np.int32),
                language="ko" if index < 3 else "en",
            )
            for index in range(8)
        ]
        indices = make_balanced_epoch_indices(windows, random.Random(0))
        languages = [windows[index].language for index in indices]
        self.assertEqual(len(indices), 6)
        self.assertEqual(languages.count("ko"), 3)
        self.assertEqual(languages.count("en"), 3)

    def test_preparation_keeps_language_variants_in_the_same_split(self) -> None:
        from argparse import Namespace

        from prepare_po3_chat_data import SOURCE_ITERATORS, prepare

        oasst = [
            {
                "language": language,
                "messages": [
                    {"role": "user", "content": f"prompt {split} {language}"},
                    {"role": "assistant", "content": f"answer {split} {language}"},
                ],
                "source_split": split,
                "group_id": f"{split}-{language}",
            }
            for split in ("train", "validation")
            for language in ("ko", "en")
        ]
        smol = [
            {
                "language": language,
                "messages": [
                    {"role": "user", "content": f"ask {language}"},
                    {"role": "assistant", "content": f"reply {language}"},
                ],
                "source_split": "train",
                "group_id": "shared-row-id",
            }
            for language in ("ko", "en")
        ]
        original_oasst = SOURCE_ITERATORS["oasst1"]
        original_smol = SOURCE_ITERATORS["smol_koreantalk"]
        SOURCE_ITERATORS["oasst1"] = lambda: iter(oasst)

        def interrupted_smol():
            yield from smol
            raise RuntimeError("simulated stream timeout")

        SOURCE_ITERATORS["smol_koreantalk"] = interrupted_smol
        try:
            with tempfile.TemporaryDirectory(prefix="po3-chat-data-test-") as directory:
                output = Path(directory) / "corpus"
                summary = prepare(
                    Namespace(
                        max_corpus_mib=1,
                        max_samples_per_source=20,
                        min_datasets=2,
                        seed=42,
                        output_dir=output,
                    ),
                    ["oasst1", "smol_koreantalk"],
                )
                self.assertGreater(summary["train_languages"]["ko"], 0)
                self.assertGreater(summary["train_languages"]["en"], 0)
                self.assertGreater(summary["validation_languages"]["ko"], 0)
                self.assertGreater(summary["validation_languages"]["en"], 0)
                self.assertEqual(
                    summary["datasets"]["smol_koreantalk"]["status"],
                    "incomplete",
                )
                self.assertEqual(
                    summary["datasets"]["smol_koreantalk"]["samples"],
                    2,
                )
                train_ids = {
                    item["source_group_id"]
                    for item in (
                        json.loads(line)
                        for line in (output / "train.jsonl").read_text(
                            encoding="utf-8"
                        ).splitlines()
                    )
                }
                validation_ids = {
                    item["source_group_id"]
                    for item in (
                        json.loads(line)
                        for line in (output / "validation.jsonl").read_text(
                            encoding="utf-8"
                        ).splitlines()
                    )
                }
                self.assertFalse(train_ids & validation_ids)
        finally:
            SOURCE_ITERATORS["oasst1"] = original_oasst
            SOURCE_ITERATORS["smol_koreantalk"] = original_smol


@unittest.skipUnless(HAS_TORCH, "PyTorch is installed in the WSL training environment")
class ChatTrainingTests(unittest.TestCase):
    @staticmethod
    def _record(language: str, prompt: str, answer: str) -> dict[str, object]:
        return {
            "messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": answer},
            ],
            "language": language,
            "source": "test/source",
            "license": "Apache-2.0",
            "source_split": "train",
        }

    def test_cpu_chat_training_saves_resumes_and_generates(self) -> None:
        with tempfile.TemporaryDirectory(prefix="po3-chat-test-") as temporary:
            root = Path(temporary)
            corpus = root / "corpus"
            corpus.mkdir()
            training = [
                self._record("ko", "안녕, 오늘 어때?", "안녕하세요. 잘 지내요."),
                self._record("en", "Hello, how are you?", "I am doing well."),
                self._record("ko", "좋아하는 음식은?", "저는 비빔밥을 좋아해요."),
                self._record("en", "What food do you like?", "I enjoy bibimbap."),
            ]
            validation = [
                self._record("ko", "고마워.", "천만에요."),
                self._record("en", "Thank you.", "You're welcome."),
            ]
            (corpus / "train.jsonl").write_text(
                "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in training),
                encoding="utf-8",
            )
            (corpus / "validation.jsonl").write_text(
                "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in validation),
                encoding="utf-8",
            )
            (corpus / "dataset_summary.json").write_text(
                json.dumps(
                    {
                        "datasets": {
                            "test": {"id": "test/source", "samples": 6}
                        }
                    }
                ),
                encoding="utf-8",
            )
            output = root / "model"
            command = [
                sys.executable,
                str(ROOT / "train_po3_chat.py"),
                "--data-dir",
                str(corpus),
                "--output-dir",
                str(output),
                "--epochs",
                "1",
                "--batch-size",
                "1",
                "--context-length",
                "16",
                "--d-model",
                "16",
                "--layers",
                "1",
                "--heads",
                "4",
                "--vocab-size",
                "300",
                "--eval-iters",
                "2",
                "--log-interval",
                "100",
                "--device",
                "cpu",
                "--precision",
                "fp32",
            ]
            first = subprocess.run(
                command,
                cwd=ROOT,
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn("Epoch 1 / 1 - ", first.stdout)
            self.assertIn("val ko ", first.stdout)
            self.assertIn("val en ", first.stdout)
            self.assertTrue((output / "model.safetensors").is_file())
            resumed = subprocess.run(
                command + ["--resume"],
                cwd=ROOT,
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIn("Epoch 2 / 2 - ", resumed.stdout)
            # A split epoch must reproduce the uninterrupted AdamW updates.
            from safetensors.torch import load_file
            import torch

            split = root / "split"
            partial = [str(split) if arg == str(output) else arg for arg in command]
            subprocess.run(partial + ["--max-steps", "3"], check=True, capture_output=True)
            subprocess.run(partial + ["--resume", "--epochs", "2"], check=True, capture_output=True)
            expected = load_file(str(output / "model.safetensors"))
            actual = load_file(str(split / "model.safetensors"))
            for name in expected:
                torch.testing.assert_close(expected[name], actual[name], atol=0, rtol=0)

            from unittest.mock import patch

            import train_po3_chat

            infinite_args = train_po3_chat.build_parser().parse_args(
                [
                    "--data-dir",
                    str(corpus),
                    "--output-dir",
                    str(output),
                    "--infinite",
                    "--batch-size",
                    "1",
                    "--context-length",
                    "16",
                    "--d-model",
                    "16",
                    "--layers",
                    "1",
                    "--heads",
                    "4",
                    "--vocab-size",
                    "300",
                    "--eval-iters",
                    "2",
                    "--log-interval",
                    "100",
                    "--device",
                    "cpu",
                    "--precision",
                    "fp32",
                    "--resume",
                ]
            )
            with patch(
                "train_po3_chat.batch_from_windows",
                side_effect=KeyboardInterrupt,
            ):
                self.assertEqual(train_po3_chat.run(infinite_args), 130)
            saved_config = json.loads(
                (output / "config.json").read_text(encoding="utf-8")
            )
            self.assertEqual(saved_config["chat_epoch"], 2)
            generated = subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "generate_po3_chat.py"),
                    "--model-dir",
                    str(output),
                    "--device",
                    "cpu",
                    "--prompt",
                    "Hello",
                    "--max-new-tokens",
                    "2",
                    "--temperature",
                    "0",
                ],
                cwd=ROOT,
                check=True,
                capture_output=True,
                text=True,
            )
            self.assertIsInstance(generated.stdout, str)


if __name__ == "__main__":
    unittest.main()
