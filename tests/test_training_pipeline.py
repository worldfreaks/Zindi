"""Unit tests for dynamic <=3B model registry, parameter verifier, zero-leakage SFT prep, and eval scoring."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from genie_solver.agent import EvidenceItem
from genie_solver.training.config import MAX_PARAMETER_LIMIT, ExperimentConfig, ModelConfig
from genie_solver.training.data_prep import assert_train_only_path, prepare_datasets
from genie_solver.training.evaluator import _score_gold_train_row, _score_val_generation
from genie_solver.training.model_registry import (
    ParameterLimitError,
    count_model_parameters,
    verify_model_config,
)
from genie_solver.training.pipeline_cli import main as pipeline_cli_main


class TrainingPipelineTests(unittest.TestCase):
    def test_strict_3b_parameter_limit_rejects_qwen3b(self) -> None:
        with mock.patch(
            "genie_solver.training.model_registry.inspect_actual_parameter_count",
            return_value=(3_085_938_688, "huggingface_safetensors_metadata"),
        ):
            bad_cfg = ModelConfig(model_id="Qwen/Qwen2.5-3B-Instruct", max_parameter_limit=MAX_PARAMETER_LIMIT)
            with self.assertRaises(ParameterLimitError):
                verify_model_config(bad_cfg)

    def test_strict_3b_parameter_limit_accepts_sub3b(self) -> None:
        with mock.patch(
            "genie_solver.training.model_registry.inspect_actual_parameter_count",
            return_value=(1_543_714_304, "huggingface_safetensors_metadata"),
        ):
            good_cfg = ModelConfig(model_id="Qwen/Qwen2.5-1.5B-Instruct", max_parameter_limit=MAX_PARAMETER_LIMIT)
            verified, rep = verify_model_config(good_cfg)
            self.assertTrue(rep.compliant)
            self.assertEqual(verified.model_parameter_count, 1_543_714_304)

    def test_dynamic_env_and_config_override(self) -> None:
        with mock.patch.dict(os.environ, {"MODEL_ID": "HuggingFaceTB/SmolLM2-1.7B-Instruct"}):
            cfg = ExperimentConfig.load("configs/qwen25_1_5b.json")
            self.assertEqual(cfg.model.model_id, "HuggingFaceTB/SmolLM2-1.7B-Instruct")
            self.assertIsNone(cfg.model.model_parameter_count)

    def test_logical_parameter_counting_separates_frozen_and_lora(self) -> None:
        m = torch.nn.Sequential(
            torch.nn.Linear(64, 64, bias=False),
            torch.nn.Linear(64, 8, bias=False),
        )
        m[0].weight.requires_grad_(False)
        m[1].weight.requires_grad_(True)
        rep = count_model_parameters(m, model_id="toy/sub3b", max_parameter_limit=100_000)
        self.assertEqual(rep.frozen_parameters, 64 * 64)
        self.assertEqual(rep.trainable_parameters, 64 * 8)
        self.assertEqual(rep.total_logical_parameters, 64 * 64)
        self.assertTrue(rep.compliant)

    def test_zero_leakage_dataset_prep(self) -> None:
        with self.assertRaises(ValueError):
            assert_train_only_path(Path("by_domain/test/transport/test.csv"))
        with self.assertRaises(ValueError):
            assert_train_only_path(Path("by_domain/test/transport/sources"))

        with tempfile.TemporaryDirectory() as tmp:
            res = prepare_datasets(
                train_csv=Path("by_domain/train/transport/train.csv"),
                train_sources_dir=Path("by_domain/train/transport/sources"),
                output_dir=Path(tmp),
                seed=42,
            )
            self.assertGreater(res.num_train, 50)
            self.assertGreater(res.num_val, 10)
            self.assertEqual(res.num_gold, 3)

            tr_rows = [json.loads(ln) for ln in res.train_jsonl.read_text(encoding="utf-8").splitlines()]
            va_rows = [json.loads(ln) for ln in res.val_jsonl.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(set(), {r["id"] for r in tr_rows} & {r["id"] for r in va_rows})
            # Verify held-out gold Q1/Q2/Q3 exact combinations never appear in train
            for r in tr_rows:
                self.assertIn("prompt", r)
                self.assertIn("completion", r)
                self.assertFalse(r["source_id"] == "SRC_8512b6d57ce4" and r["sheet"] == "BUS04aii" and "2022" in r["id"])

    def test_deterministic_eval_scorers(self) -> None:
        rec = {
            "id": "x1",
            "task_type": "ratio_percentage",
            "source_id": "SRC_abc",
            "sheet": "BUS02a_km",
            "meta": {"expected_answer": "85.00%", "expected_numbers": ["85.00"]},
        }
        good_out = '```answer\n{"answer": "It was 85.00% of 2019.", "evidence": [{"source_id": "SRC_abc", "locator": "BUS02a_km", "claim": "ok"}]}\n```'
        s = _score_val_generation(rec, good_out)
        self.assertEqual(s["score"], 1.0)
        g = _score_gold_train_row(
            "2e0fb2b9-99d3-4f21-bf7a-a56489ce351a",
            "London was 82.85% and England outside London was 87.60%.",
            [EvidenceItem("SRC_f9068c4ee468", "BUS01a, H23:T29", "Verified")],
        )
        self.assertEqual(g["score"], 1.0)
        self.assertTrue(callable(pipeline_cli_main))


if __name__ == "__main__":
    unittest.main()
