import json
import io
import random
import platform
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np
import httpx

from generate_po3 import generate
from po3_model import ModelConfig, Po3LanguageModel
from train_po3 import collect_documents, run, sample_batch, split_documents
from prepare_hf_corpus import (
    code_contest_solution_rows,
    iter_source_rows,
    load_github_code_stream,
    prepare as prepare_corpus,
    run_interactive_workflow,
    search_huggingface_code_datasets,
)
from prepare_hf_code import (
    load_stream,
    prepare,
    row_has_allowed_license,
    safe_extension,
)


class ScratchTrainingTests(unittest.TestCase):
    def test_split_is_deterministic_and_keeps_both_sets(self) -> None:
        docs = [(None, str(index)) for index in range(10)]
        train_a, valid_a = split_documents(docs, 0.2, 42)
        train_b, valid_b = split_documents(docs, 0.2, 42)
        self.assertEqual(train_a, train_b)
        self.assertEqual(valid_a, valid_b)
        self.assertEqual(len(train_a), 8)
        self.assertEqual(len(valid_a), 2)
        self.assertFalse(set(train_a) & set(valid_a))

    def test_batch_targets_are_next_token_shift(self) -> None:
        tokens = np.asarray([4, 5, 6], dtype=np.uint16)
        inputs, targets = sample_batch(tokens, 1, 2, random.Random(0))
        self.assertEqual(inputs.tolist(), [[4, 5]])
        self.assertEqual(targets.tolist(), [[5, 6]])

    def test_model_forward_and_gradient_from_random_weights(self) -> None:
        mx.random.seed(0)
        config = ModelConfig(
            vocab_size=32,
            context_length=8,
            d_model=16,
            n_layers=1,
            n_heads=4,
        )
        model = Po3LanguageModel(config)
        tokens = mx.array([[1, 2, 3, 4]], dtype=mx.int32)
        targets = mx.array([[2, 3, 4, 5]], dtype=mx.int32)

        def loss_fn(current_model, inputs, labels):
            logits = current_model(inputs)
            return mx.mean(
                mx.logsumexp(logits, axis=-1)
                - mx.take_along_axis(logits, labels[..., None], axis=-1).squeeze(-1)
            )

        value_and_grad = nn.value_and_grad(model, loss_fn)
        loss, gradients = value_and_grad(model, tokens, targets)
        mx.eval(loss, gradients)
        self.assertEqual(model(tokens).shape, (1, 4, 32))
        self.assertTrue(np.isfinite(loss.item()))
        self.assertTrue(gradients)

    def test_future_tokens_do_not_change_earlier_logits(self) -> None:
        config = ModelConfig(
            vocab_size=32,
            context_length=8,
            d_model=16,
            n_layers=1,
            n_heads=4,
        )
        model = Po3LanguageModel(config)
        first = model(mx.array([[1, 2, 3]], dtype=mx.int32))[:, :2, :]
        changed_future = model(mx.array([[1, 2, 9]], dtype=mx.int32))[:, :2, :]
        mx.eval(first, changed_future)
        self.assertTrue(mx.allclose(first, changed_future).item())

    @unittest.skipUnless(
        sys.platform == "darwin" and platform.machine() == "arm64",
        "MLX scratch-training smoke test requires Apple Silicon",
    )
    def test_training_logs_each_step_and_saves_a_generatable_model(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            corpus = root / "corpus"
            corpus.mkdir()
            (corpus / "one.py").write_text(
                "def add(a, b):\n    return a + b\n" * 20, encoding="utf-8"
            )
            (corpus / "two.py").write_text(
                "def subtract(a, b):\n    return a - b\n" * 20, encoding="utf-8"
            )
            output = root / "model"
            args = type(
                "Args",
                (),
                {
                    "data_dir": corpus,
                    "output_dir": output,
                    "iterations": 81,
                    "batch_size": 1,
                    "context_length": 8,
                    "d_model": 16,
                    "layers": 1,
                    "heads": 4,
                    "vocab_size": 258,
                    "learning_rate": 3e-4,
                    "validation_ratio": 0.2,
                    "eval_interval": 100,
                    "eval_iters": 1,
                    "log_interval": 1,
                    "max_corpus_mib": 1,
                    "seed": 1,
                    "infinite": False,
                    "resume": False,
                    "epoch_logs": True,
                },
            )()
            output_log = io.StringIO()
            with redirect_stdout(output_log):
                self.assertEqual(run(args), 0)
            step_two_logs = [
                line for line in output_log.getvalue().splitlines()
                if "step       2/81" in line
            ]
            self.assertEqual(len(step_two_logs), 1)
            self.assertIn("| train loss ", step_two_logs[0])
            self.assertNotIn("| validation loss ", step_two_logs[0])
            epoch_logs = [
                line for line in output_log.getvalue().splitlines()
                if line.startswith("Epoch 1 / 1 - ")
            ]
            self.assertEqual(len(epoch_logs), 1)
            self.assertIn("| val loss ", epoch_logs[0])
            self.assertIn("| dataset : corpus | ETA : ", epoch_logs[0])
            self.assertTrue((output / "model.safetensors").is_file())
            self.assertTrue((output / "tokenizer.json").is_file())
            args.resume = True
            args.iterations = 1
            self.assertEqual(run(args), 0)
            continuation = generate(
                type(
                    "Args",
                    (),
                    {
                        "model_dir": output,
                        "prompt": "def add",
                        "max_new_tokens": 2,
                        "temperature": 0,
                        "top_k": 0,
                        "seed": 1,
                    },
                )()
            )
            self.assertIsInstance(continuation, str)
            args.infinite = True
            batch = (
                mx.array([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=mx.int32),
                mx.array([[2, 3, 4, 5, 6, 7, 8, 9]], dtype=mx.int32),
            )
            infinite_log = io.StringIO()
            with redirect_stdout(infinite_log), patch(
                "train_po3.sample_batch",
                side_effect=[batch, batch, KeyboardInterrupt],
            ), patch("train_po3.math.ceil", return_value=2), patch(
                "train_po3.estimate_loss", return_value=1.5
            ):
                self.assertEqual(run(args), 130)
            self.assertIn("Epoch 1 / (inf) - ", infinite_log.getvalue())


class HuggingFacePreparationTests(unittest.TestCase):
    def test_huggingface_search_uses_supported_download_sort(self) -> None:
        api = Mock()
        api.list_datasets.side_effect = lambda search, **_: [
            types.SimpleNamespace(id=f"example/{search.replace(' ', '-')}")
        ]
        with patch("huggingface_hub.HfApi", return_value=api):
            results = search_huggingface_code_datasets()
        self.assertEqual(
            list(results),
            ["code instruction", "python code", "code completion", "code generation"],
        )
        self.assertEqual(api.list_datasets.call_count, 4)
        for call, query in zip(api.list_datasets.call_args_list, results):
            self.assertEqual(
                call.kwargs,
                {"search": query, "sort": "downloads", "limit": 6},
            )

    def test_interactive_flow_requires_four_approved_sources(self) -> None:
        from argparse import Namespace

        args = Namespace(min_datasets=4, max_corpus_mib=1024, max_samples=100000)
        with patch(
            "prepare_hf_corpus.search_huggingface_code_datasets",
            return_value={"code": ["example/code-dataset"]},
        ), patch("builtins.input", side_effect=["y", "y", "n", "n", "n", "n", "n"]), patch(
            "prepare_hf_corpus.prepare"
        ) as prepare:
            with self.assertRaisesRegex(ValueError, "At least 4 datasets"):
                run_interactive_workflow(args)
        prepare.assert_not_called()

    def test_interactive_flow_forwards_exactly_the_approved_sources(self) -> None:
        from argparse import Namespace

        args = Namespace(min_datasets=4, max_corpus_mib=1024, max_samples=100000)
        with patch(
            "prepare_hf_corpus.search_huggingface_code_datasets",
            return_value={"code": ["example/code-dataset"]},
        ), patch("builtins.input", side_effect=["y", "y", "y", "y", "n", "n", "n"]), patch(
            "prepare_hf_corpus.prepare", return_value=(4, 1024)
        ) as prepare, redirect_stdout(io.StringIO()):
            self.assertEqual(run_interactive_workflow(args), (4, 1024))
        self.assertTrue(args.include_github_code)
        self.assertTrue(args.include_stack_smol)
        self.assertTrue(args.include_commitpackft)
        self.assertTrue(args.include_code_contests)
        self.assertFalse(args.include_codesearchnet)
        self.assertFalse(args.include_codefeedback)
        self.assertFalse(args.include_flytech_python)
        self.assertTrue(args.acknowledge_source_licenses)
        prepare.assert_called_once_with(args)

    def test_closed_hub_client_is_recorded_but_unexpected_runtime_errors_escape(self) -> None:
        errors = []
        failed_sources = set()

        def closed_client_stream():
            yield "partial row"
            raise RuntimeError("Cannot send a request, as the client has been closed.")

        self.assertEqual(
            list(
                iter_source_rows(
                    "example/dataset",
                    closed_client_stream,
                    errors,
                    failed_sources,
                )
            ),
            ["partial row"],
        )
        self.assertEqual(failed_sources, {"example/dataset"})
        self.assertIn("RuntimeError:", errors[0]["error"])

        def unexpected_stream_error():
            yield "partial row"
            raise RuntimeError("invalid dataset schema")

        with self.assertRaisesRegex(RuntimeError, "invalid dataset schema"):
            list(
                iter_source_rows(
                    "example/dataset",
                    unexpected_stream_error,
                    [],
                    set(),
                )
            )

    def test_httpx_timeout_is_recorded_and_partial_rows_are_retained(self) -> None:
        errors = []
        failed_sources = set()

        def timed_out_stream():
            yield "sample before timeout"
            raise httpx.ReadTimeout("The read operation timed out")

        rows = list(
            iter_source_rows(
                "example/dataset",
                timed_out_stream,
                errors,
                failed_sources,
            )
        )
        self.assertEqual(rows, ["sample before timeout"])
        self.assertEqual(failed_sources, {"example/dataset"})
        self.assertIn("ReadTimeout", errors[0]["error"])
        self.assertIn("The read operation timed out", errors[0]["error"])

    def test_code_contests_adapter_keeps_correct_solutions_not_test_payloads(self) -> None:
        rows = list(
            code_contest_solution_rows(
                {
                    "name": "Add numbers",
                    "description": "Read two integers and print their sum.",
                    "cf_contest_id": 42,
                    "solutions": {
                        "language": [1, 2, 99],
                        "solution": [
                            "a, b = map(int, input().split())\\nprint(a + b)",
                            "int main() { return 0; }",
                            "unsupported",
                        ],
                    },
                    "public_tests": "do not include these tests",
                }
            )
        )
        self.assertEqual([language for _, language in rows], ["python", "cpp"])
        self.assertTrue(all("do not include" not in row["content"] for row, _ in rows))
        self.assertTrue(all(row["license"] == "cc-by-4.0" for row, _ in rows))

    def test_code_contests_corpus_preserves_cc_by_attribution(self) -> None:
        from argparse import Namespace

        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory) / "corpus"
            args = Namespace(
                include_github_code=False,
                include_code_contests=True,
                acknowledge_source_licenses=True,
                acknowledge_code_contests=True,
                min_datasets=1,
                max_corpus_mib=1,
                max_file_mib=1,
                max_samples=10,
                max_scan_rows_per_language=10,
                shuffle_buffer=10,
                seed=1,
                licenses="mit",
                output_dir=output_dir,
            )
            row = {
                "name": "Add numbers",
                "description": "Read two integers.",
                "cf_contest_id": 7,
                "solutions": {"language": [1], "solution": ["print(sum(map(int, input().split())))"]},
                "public_tests": "must not enter corpus",
            }
            with patch(
                "prepare_hf_corpus.load_code_contests_stream",
                return_value=iter([row]),
            ):
                accepted, _ = prepare_corpus(args)
            self.assertEqual(accepted, 1)
            manifest = output_dir / ".metadata" / "manifest.jsonl"
            record = json.loads(manifest.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(record["license"], "cc-by-4.0")
            self.assertEqual(record["attribution"], "DeepMind, Code Contests")
            self.assertIn("creativecommons.org/licenses/by/4.0", record["license_url"])
            code_file = output_dir / record["file"]
            self.assertNotIn("must not enter corpus", code_file.read_text(encoding="utf-8"))

    def test_expanded_corpus_adapts_verified_code_datasets_and_card_licenses(self) -> None:
        from argparse import Namespace

        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory) / "corpus"
            args = Namespace(
                include_github_code=False,
                include_codesearchnet=True,
                include_codefeedback=True,
                include_flytech_python=True,
                acknowledge_codesearchnet=True,
                acknowledge_codefeedback=True,
                acknowledge_flytech_python=True,
                min_datasets=3,
                max_corpus_mib=1,
                max_file_mib=1,
                max_samples=30,
                max_scan_rows_per_language=10,
                shuffle_buffer=10,
                seed=1,
                licenses="mit",
                output_dir=output_dir,
            )
            with patch(
                "prepare_hf_corpus.load_codesearchnet_stream",
                return_value=iter(
                    [
                        {
                            "original_string": "def add(a, b): return a + b",
                            "summary": "Add two values.",
                            "path": "src/add.py",
                            "repo": "example/repo",
                        }
                    ]
                ),
            ), patch(
                "prepare_hf_corpus.load_codefeedback_stream",
                return_value=iter(
                    [{"query": "Write an add function.", "answer": "def add(a,b): return a+b", "lang": "python"}]
                ),
            ), patch(
                "prepare_hf_corpus.load_flytech_python_stream",
                return_value=iter(
                    [
                        {
                            "instruction": "Return the sum.",
                            "input": "2 and 3",
                            "output": "print(2 + 3)",
                            "text": "Return the sum. print(2 + 3)",
                        }
                    ]
                ),
            ):
                accepted, _ = prepare_corpus(args)
            self.assertEqual(accepted, 3)
            records = [
                json.loads(line)
                for line in (output_dir / ".metadata" / "manifest.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]
            licenses = {record["dataset"]: record["license"] for record in records}
            self.assertEqual(
                licenses,
                {
                    "Nan-Do/code-search-net-python": "apache-2.0",
                    "m-a-p/CodeFeedback-Filtered-Instruction": "apache-2.0",
                    "flytech/python-codes-25k": "mit",
                },
            )
            sample_texts = [
                (output_dir / record["file"]).read_text(encoding="utf-8")
                for record in records
            ]
            self.assertTrue(any("Function summary" in text for text in sample_texts))
            self.assertTrue(any("Coding task" in text for text in sample_texts))
            self.assertTrue(any("Return the sum." in text for text in sample_texts))

    def test_codeparrot_stream_requests_one_language_and_allowed_licenses(self) -> None:
        stream = Mock()
        stream.shuffle.return_value = stream
        load_dataset = Mock(return_value=stream)
        fake_datasets = types.ModuleType("datasets")
        fake_datasets.load_dataset = load_dataset
        with patch.dict("sys.modules", {"datasets": fake_datasets}):
            result = load_github_code_stream("Rust", {"mit", "isc"}, 42, 1000)
        self.assertIs(result, stream)
        load_dataset.assert_called_once_with(
            "codeparrot/github-code",
            split="train",
            streaming=True,
            languages=["Rust"],
            licenses=["isc", "mit"],
        )
        stream.shuffle.assert_called_once_with(seed=42, buffer_size=1000)

    def test_multisource_corpus_records_dataset_and_license_provenance(self) -> None:
        github_rows = [
            {
                "code": "print('python')\n",
                "license": "mit",
                "language": "Python",
                "repo_name": "example/python",
                "path": "main.py",
            },
            {
                "code": "fn main() {}\n",
                "license": "apache-2.0",
                "language": "Rust",
                "repo_name": "example/rust",
                "path": "src/main.rs",
            },
        ]
        stack_rows = [
            {
                "content": "def stack_sample():\n    return True\n",
                "licenses": ["bsd-3-clause"],
                "repository_name": "example/stack",
                "path": "sample.py",
            }
        ]
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory) / "corpus"
            args = type(
                "Args",
                (),
                {
                    "acknowledge_source_licenses": True,
                    "acknowledge_stack_terms": True,
                    "include_stack_smol": True,
                    "licenses": "mit,apache-2.0,bsd-3-clause",
                    "max_corpus_mib": 1,
                    "max_file_mib": 1,
                    "max_samples": 10,
                    "max_scan_rows_per_language": 100,
                    "shuffle_buffer": 10,
                    "seed": 42,
                    "output_dir": output_dir,
                },
            )()
            with patch("prepare_hf_corpus.LANGUAGES", ("Python", "Rust")):
                with patch(
                    "prepare_hf_corpus.load_github_code_stream",
                    side_effect=[iter([github_rows[0]]), iter([github_rows[1]])],
                ):
                    with patch(
                        "prepare_hf_corpus.load_stack_smoll_stream",
                        return_value=iter(stack_rows),
                    ):
                        accepted, _ = prepare_corpus(args)
            self.assertEqual(accepted, 3)
            manifest = output_dir / ".metadata" / "manifest.jsonl"
            records = [
                json.loads(line)
                for line in manifest.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(
                {record["dataset"] for record in records},
                {"codeparrot/github-code", "bigcode/the-stack-smol"},
            )
            self.assertEqual(
                {record["license"] for record in records if isinstance(record["license"], str)},
                {"mit", "apache-2.0"},
            )
            stack_record = next(
                record for record in records if record["dataset"] == "bigcode/the-stack-smol"
            )
            self.assertEqual(stack_record["license"], ["bsd-3-clause"])
            self.assertEqual(len(collect_documents(output_dir, 1024 * 1024)), 3)

    def test_partial_source_io_error_keeps_samples_and_continues_other_sources(self) -> None:
        from argparse import Namespace

        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory) / "corpus"
            args = Namespace(
                include_github_code=True,
                include_stack_smol=True,
                include_commitpackft=True,
                include_code_contests=False,
                acknowledge_source_licenses=True,
                acknowledge_stack_terms=True,
                acknowledge_commitpackft=True,
                min_datasets=3,
                licenses="mit",
                max_corpus_mib=1,
                max_file_mib=1,
                max_samples=10,
                max_scan_rows_per_language=10,
                shuffle_buffer=10,
                seed=1,
                output_dir=output_dir,
            )

            def failing_github_stream():
                yield {
                    "code": "github example\\n",
                    "license": "mit",
                    "path": "main.py",
                    "repo_name": "example/github",
                }
                raise FileNotFoundError("missing parquet shard")

            with patch("prepare_hf_corpus.LANGUAGES", ("Python",)), patch(
                "prepare_hf_corpus.COMMITPACKFT_LANGUAGES", ("python",)
            ), patch(
                "prepare_hf_corpus.load_github_code_stream",
                return_value=failing_github_stream(),
            ), patch(
                "prepare_hf_corpus.load_stack_smoll_stream",
                return_value=iter(
                    [{"content": "stack example\\n", "licenses": ["mit"], "path": "x.py"}]
                ),
            ), patch(
                "prepare_hf_corpus.load_commitpackft_stream",
                return_value=iter(
                    [
                        {
                            "new_contents": "commit example\\n",
                            "license": "mit",
                            "new_file": "x.py",
                        }
                    ]
                ),
            ):
                accepted, _ = prepare_corpus(args)

            self.assertEqual(accepted, 3)
            summary = (output_dir / ".metadata" / "datasets.txt").read_text(
                encoding="utf-8"
            )
            self.assertIn("Warnings: incomplete source streams", summary)
            self.assertIn("FileNotFoundError: missing parquet shard", summary)
            self.assertEqual(
                len(list(output_dir.glob("sample-*.py"))),
                3,
            )

    def test_loads_python_data_as_an_authenticated_stream(self) -> None:
        stream = Mock()
        stream.shuffle.return_value = stream
        load_dataset = Mock(return_value=stream)
        fake_datasets = types.ModuleType("datasets")
        fake_datasets.load_dataset = load_dataset
        with patch.dict("sys.modules", {"datasets": fake_datasets}):
            result = load_stream("python", 42, 1000)
        self.assertIs(result, stream)
        load_dataset.assert_called_once_with(
            "bigcode/the-stack-smol",
            data_dir="data/python",
            split="train",
            streaming=True,
            token=True,
        )
        stream.shuffle.assert_called_once_with(seed=42, buffer_size=1000)

    def test_license_filter_and_safe_extension(self) -> None:
        allowed = {"mit", "apache-2.0"}
        self.assertTrue(row_has_allowed_license({"licenses": ["MIT"]}, allowed))
        self.assertTrue(row_has_allowed_license({"license": "MIT"}, allowed))
        self.assertFalse(row_has_allowed_license({"licenses": ["GPL-3.0"]}, allowed))
        self.assertFalse(row_has_allowed_license({"licenses": None}, allowed))
        self.assertEqual(safe_extension(".PY"), ".py")
        self.assertEqual(safe_extension("../../escape.py"), ".txt")

    def test_prepares_only_allowed_deduplicated_rows_and_keeps_provenance(self) -> None:
        rows = [
            {
                "content": "print('licensed')\n",
                "licenses": ["mit"],
                "repository_name": "example/project",
                "path": "src/main.py",
            },
            {
                "content": "print('licensed')\n",
                "licenses": ["apache-2.0"],
                "repository_name": "example/copy",
                "path": "copy.py",
            },
            {
                "content": "print('also licensed')\n",
                "licenses": ["mit"],
                "repository_name": "example/another",
                "path": "another.py",
            },
            {
                "content": "print('unlicensed')\n",
                "licenses": ["gpl-3.0"],
                "repository_name": "example/gpl",
                "path": "gpl.py",
            },
        ]
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory) / "prepared"
            args = type(
                "Args",
                (),
                {
                    "acknowledge_stack_terms": True,
                    "max_samples": 10,
                    "max_corpus_mib": 1,
                    "max_file_mib": 1,
                    "shuffle_buffer": 10,
                    "output_dir": output_dir,
                    "licenses": "mit,apache-2.0",
                    "language": "python",
                    "seed": 42,
                },
            )()
            with patch(
                "prepare_hf_code.load_stream", return_value=iter(rows)
            ):
                accepted, _ = prepare(args)

            self.assertEqual(accepted, 2)
            self.assertEqual(
                (output_dir / "sample-000001.py").read_text(encoding="utf-8"),
                "print('licensed')\n",
            )
            self.assertEqual(len(collect_documents(output_dir, 1024)), 2)
            manifest = output_dir / ".metadata" / "manifest.jsonl"
            manifest_rows = manifest.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(manifest_rows), 2)
            record = json.loads(manifest_rows[0])
            self.assertEqual(record["repository_name"], "example/project")


if __name__ == "__main__":
    unittest.main()
