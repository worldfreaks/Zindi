"""Model-agnostic 4-bit NF4 QLoRA fine-tuning, HP search, and checkpoint selector."""

from __future__ import annotations

import gc
import json
import logging
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

from genie_solver.training.config import ExperimentConfig, ModelConfig, TrainConfig
from genie_solver.training.model_registry import (
    ParameterReport,
    count_model_parameters,
    verify_model_config,
)

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class TrainingResult:
    """Recorded metrics, hardware stats, and artifact paths from one QLoRA training run."""

    experiment_name: str
    model_id: str
    best_checkpoint_dir: Path
    final_adapter_dir: Path
    metrics_path: Path
    param_report: dict[str, Any]
    train_loss: float
    eval_loss: float
    eval_perplexity: float
    best_eval_loss: float
    training_time_s: float
    peak_vram_mib: float
    global_steps: int
    train_examples: int
    val_examples: int
    log_history: list[dict[str, Any]]


def _resolve_dtype(dtype_name: str) -> torch.dtype:
    low = dtype_name.lower()
    if low in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if low in {"fp16", "float16"}:
        return torch.float16
    return torch.float32


def build_bnb_config(model_cfg: ModelConfig) -> BitsAndBytesConfig | None:
    """Create 4-bit NF4 quantization configuration (quantizes frozen base weights to reduce VRAM)."""
    q = model_cfg.quantization
    if not q.load_in_4bit:
        return None
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=q.bnb_4bit_quant_type,
        bnb_4bit_compute_dtype=_resolve_dtype(q.bnb_4bit_compute_dtype),
        bnb_4bit_use_double_quant=q.bnb_4bit_use_double_quant,
    )


def load_sft_jsonl(jsonl_path: Path, tokenizer: Any | None = None) -> tuple[Dataset, dict[str, Any]]:
    """Load prompt-completion JSONL dataset, normalizing system messages if required by tokenizer."""
    rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    supports_system = True
    if tokenizer is not None and rows:
        try:
            tokenizer.apply_chat_template(rows[0]["prompt"], tokenize=False, add_generation_prompt=True)
        except Exception:
            supports_system = False

    clean_rows: list[dict[str, Any]] = []
    token_lengths: list[int] = []
    for r in rows:
        prompt_msgs = [dict(m) for m in r["prompt"]]
        if not supports_system:
            sys_txt = "\n\n".join(m["content"] for m in prompt_msgs if m["role"] == "system")
            prompt_msgs = [m for m in prompt_msgs if m["role"] != "system"]
            if sys_txt and prompt_msgs and prompt_msgs[0]["role"] == "user":
                prompt_msgs[0]["content"] = sys_txt + "\n\n" + prompt_msgs[0]["content"]
        comp_msgs = [dict(m) for m in r["completion"]]
        clean_rows.append({"prompt": prompt_msgs, "completion": comp_msgs})
        if tokenizer is not None:
            full_txt = tokenizer.apply_chat_template(prompt_msgs + comp_msgs, tokenize=False)
            token_lengths.append(len(tokenizer.encode(full_txt)))

    stats: dict[str, Any] = {"count": len(clean_rows)}
    if token_lengths:
        s_lens = sorted(token_lengths)
        stats.update({
            "min_tokens": s_lens[0],
            "median_tokens": s_lens[len(s_lens) // 2],
            "p95_tokens": s_lens[min(len(s_lens) - 1, int(0.95 * len(s_lens)))],
            "max_tokens": s_lens[-1],
        })
    return Dataset.from_list(clean_rows), stats


def load_verified_base_model_and_tokenizer(
    model_cfg: ModelConfig,
    *,
    local_files_only: bool = False,
    force_bf16_no_bnb: bool = False,
) -> tuple[Any, Any, ModelConfig, ParameterReport]:
    """Verify <=3B parameter limit BEFORE downloading, then load base model + tokenizer."""
    verified_cfg, pre_report = verify_model_config(model_cfg, local_files_only=local_files_only)
    tokenizer = AutoTokenizer.from_pretrained(
        verified_cfg.effective_tokenizer_id(),
        local_files_only=local_files_only,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    bnb_cfg = None if force_bf16_no_bnb else build_bnb_config(verified_cfg)
    model = AutoModelForCausalLM.from_pretrained(
        verified_cfg.model_id,
        quantization_config=bnb_cfg,
        dtype=_resolve_dtype(verified_cfg.model_dtype),
        device_map="auto" if torch.cuda.is_available() else None,
        local_files_only=local_files_only,
        use_kernels=False,
    )
    model.config.use_cache = False
    return model, tokenizer, verified_cfg, pre_report


def train_qlora(
    exp_cfg: ExperimentConfig,
    *,
    train_jsonl: Path | None = None,
    val_jsonl: Path | None = None,
    local_files_only: bool = False,
) -> TrainingResult:
    """Execute one 4-bit NF4 QLoRA SFT experiment with checkpointing, VRAM profiling, and best-checkpoint selection."""
    t_path = train_jsonl or (exp_cfg.data_dir / "sft_train.jsonl")
    v_path = val_jsonl or (exp_cfg.data_dir / "sft_val.jsonl")
    if not t_path.exists() or not v_path.exists():
        raise FileNotFoundError(f"Prepared SFT datasets missing: {t_path}, {v_path}. Run prepare-data first.")

    exp_dir = exp_cfg.experiment_path()
    ckpt_dir = exp_dir / "checkpoints"
    best_dir = exp_dir / "best_adapter"
    exp_dir.mkdir(parents=True, exist_ok=True)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    model, tokenizer, verified_cfg, pre_report = load_verified_base_model_and_tokenizer(
        exp_cfg.model,
        local_files_only=local_files_only,
    )
    exp_cfg.model = verified_cfg
    exp_cfg.save(exp_dir / "resolved_config.json")

    if verified_cfg.quantization.load_in_4bit:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=exp_cfg.training.gradient_checkpointing,
        )

    lora_cfg = LoraConfig(
        r=verified_cfg.lora.r,
        lora_alpha=verified_cfg.lora.lora_alpha,
        lora_dropout=verified_cfg.lora.lora_dropout,
        target_modules=list(verified_cfg.lora.target_modules),
        bias="none",
        task_type="CAUSAL_LM",
    )

    train_ds, train_tok_stats = load_sft_jsonl(t_path, tokenizer=tokenizer)
    val_ds, val_tok_stats = load_sft_jsonl(v_path, tokenizer=tokenizer)

    tc: TrainConfig = exp_cfg.training
    steps_per_epoch = max(1, len(train_ds) // max(1, tc.per_device_train_batch_size * tc.gradient_accumulation_steps))
    eval_every = max(5, min(tc.eval_steps, steps_per_epoch))

    sft_args = SFTConfig(
        output_dir=str(ckpt_dir),
        num_train_epochs=tc.num_train_epochs,
        per_device_train_batch_size=tc.per_device_train_batch_size,
        per_device_eval_batch_size=tc.per_device_eval_batch_size,
        gradient_accumulation_steps=tc.gradient_accumulation_steps,
        learning_rate=tc.learning_rate,
        lr_scheduler_type=tc.lr_scheduler_type,
        warmup_steps=tc.warmup_steps,
        weight_decay=tc.weight_decay,
        optim=tc.optim,
        bf16=(verified_cfg.model_dtype.lower() in {"bf16", "bfloat16"} and torch.cuda.is_available()),
        fp16=(verified_cfg.model_dtype.lower() in {"fp16", "float16"} and torch.cuda.is_available()),
        gradient_checkpointing=tc.gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=verified_cfg.max_sequence_length,
        completion_only_loss=True,
        packing=False,
        logging_steps=tc.logging_steps,
        eval_strategy="steps",
        eval_steps=eval_every,
        save_strategy="steps",
        save_steps=eval_every,
        save_total_limit=tc.save_total_limit,
        save_only_model=True,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        seed=tc.seed,
        data_seed=tc.seed,
        report_to=[],
        dataloader_pin_memory=False,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        peft_config=lora_cfg,
    )

    # Explicitly verify frozen quantized base parameters vs trainable LoRA adapter matrices
    live_report = count_model_parameters(
        trainer.model,
        model_id=verified_cfg.model_id,
        max_parameter_limit=verified_cfg.max_parameter_limit,
        precomputed_base_total=pre_report.total_logical_parameters,
    )
    LOGGER.info(
        "[%s] Logical base params=%s | Trainable LoRA params=%s (%.3f%%) | Modules=%s",
        exp_cfg.experiment_name,
        f"{live_report.total_logical_parameters:,}",
        f"{live_report.trainable_parameters:,}",
        live_report.trainable_percent,
        live_report.trainable_module_names,
    )

    t0 = time.perf_counter()
    train_out = trainer.train()
    elapsed_s = round(time.perf_counter() - t0, 2)
    eval_metrics = trainer.evaluate()
    eval_loss = float(eval_metrics.get("eval_loss", float("nan")))
    eval_ppl = float(torch.exp(torch.tensor(min(eval_loss, 20.0))).item()) if eval_loss == eval_loss else float("nan")
    best_eval_loss = float(getattr(trainer.state, "best_metric", None) or eval_loss)
    best_ckpt = Path(getattr(trainer.state, "best_model_checkpoint", None) or best_dir)

    trainer.model.save_pretrained(str(best_dir))
    tokenizer.save_pretrained(str(best_dir))

    peak_vram_mib = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        if torch.cuda.is_available()
        else 0.0
    )

    metrics_payload = {
        "experiment_name": exp_cfg.experiment_name,
        "model_id": verified_cfg.model_id,
        "model_name": verified_cfg.model_name,
        "quantization": asdict(verified_cfg.quantization),
        "lora": asdict(verified_cfg.lora),
        "weights_updated_note": (
            f"Base weights ({live_report.total_logical_parameters:,}) remain FROZEN in 4-bit NF4 precision; "
            f"ONLY LoRA adapter A/B matrices ({live_report.trainable_parameters:,} params, "
            f"{live_report.trainable_percent:.3f}%) across {list(live_report.trainable_module_names)} were trained."
        ),
        "param_report": asdict(live_report),
        "train_token_stats": train_tok_stats,
        "val_token_stats": val_tok_stats,
        "train_loss": round(float(train_out.training_loss), 4),
        "eval_loss": round(eval_loss, 4),
        "best_eval_loss": round(best_eval_loss, 4),
        "eval_perplexity": round(eval_ppl, 3),
        "training_time_s": elapsed_s,
        "peak_vram_mib": peak_vram_mib,
        "global_steps": int(trainer.state.global_step),
        "best_checkpoint": str(best_ckpt),
        "best_adapter_dir": str(best_dir),
        "log_history": list(trainer.state.log_history),
    }
    metrics_path = exp_dir / "training_metrics.json"
    metrics_path.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8", newline="\n")

    # Release GPU memory cleanly for subsequent experiments/evaluations
    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return TrainingResult(
        experiment_name=exp_cfg.experiment_name,
        model_id=verified_cfg.model_id,
        best_checkpoint_dir=best_ckpt,
        final_adapter_dir=best_dir,
        metrics_path=metrics_path,
        param_report=asdict(live_report),
        train_loss=round(float(train_out.training_loss), 4),
        eval_loss=round(eval_loss, 4),
        eval_perplexity=round(eval_ppl, 3),
        best_eval_loss=round(best_eval_loss, 4),
        training_time_s=elapsed_s,
        peak_vram_mib=peak_vram_mib,
        global_steps=int(trainer.state.global_step) if "trainer" in locals() else int(metrics_payload["global_steps"]),
        train_examples=len(train_ds),
        val_examples=len(val_ds),
        log_history=metrics_payload["log_history"],
    )


def run_hp_search(
    base_cfg: ExperimentConfig,
    trials: list[dict[str, Any]] | None = None,
    *,
    train_jsonl: Path | None = None,
    val_jsonl: Path | None = None,
) -> dict[str, Any]:
    """Run controlled hyperparameter search (LR, LoRA rank) and select best checkpoint by eval_loss."""
    grid = trials or [
        {"name": "lr2e4_r16", "learning_rate": 2e-4, "r": 16, "lora_alpha": 32},
        {"name": "lr1e4_r8", "learning_rate": 1e-4, "r": 8, "lora_alpha": 16},
    ]
    results: list[dict[str, Any]] = []
    for t in grid:
        trial_cfg = ExperimentConfig.load(
            model_id_override=base_cfg.model.model_id,
            experiment_name_override=f"{base_cfg.experiment_name}_hp_{t['name']}",
            max_parameter_limit_override=base_cfg.model.max_parameter_limit,
        )
        trial_cfg.model.max_sequence_length = base_cfg.model.max_sequence_length
        trial_cfg.model.lora.r = int(t["r"])
        trial_cfg.model.lora.lora_alpha = int(t["lora_alpha"])
        trial_cfg.training = TrainConfig(
            **{
                **asdict(base_cfg.training),
                "learning_rate": float(t["learning_rate"]),
            }
        )
        trial_cfg.data_dir = base_cfg.data_dir
        trial_cfg.output_dir = base_cfg.output_dir
        res = train_qlora(trial_cfg, train_jsonl=train_jsonl, val_jsonl=val_jsonl)
        results.append({
            "trial": t["name"],
            "learning_rate": t["learning_rate"],
            "lora_r": t["r"],
            "experiment_name": res.experiment_name,
            "best_adapter_dir": str(res.final_adapter_dir),
            "train_loss": res.train_loss,
            "best_eval_loss": res.best_eval_loss,
            "eval_perplexity": res.eval_perplexity,
            "training_time_s": res.training_time_s,
            "peak_vram_mib": res.peak_vram_mib,
        })

    results.sort(key=lambda x: x["best_eval_loss"])
    summary = {
        "model_id": base_cfg.model.model_id,
        "best_trial": results[0],
        "all_trials": results,
    }
    hp_path = base_cfg.output_dir / f"{base_cfg.experiment_name}_hp_search.json"
    hp_path.parent.mkdir(parents=True, exist_ok=True)
    hp_path.write_text(json.dumps(summary, indent=2), encoding="utf-8", newline="\n")
    return summary


def load_adapter_for_eval(
    model_cfg: ModelConfig,
    adapter_dir: Path | None = None,
    *,
    local_files_only: bool = False,
    prefer_bf16_eval: bool = True,
) -> tuple[Any, Any, ParameterReport]:
    """Load verified <=3B base model (and optional PEFT adapter) cleanly with KV cache enabled for inference."""
    verified_cfg, pre_report = verify_model_config(model_cfg, local_files_only=local_files_only)
    use_bf16_fast = (
        prefer_bf16_eval
        and torch.cuda.is_available()
        and (verified_cfg.model_parameter_count or 0) <= 2_200_000_000
    )
    model, tokenizer, verified_cfg, pre_report = load_verified_base_model_and_tokenizer(
        verified_cfg,
        local_files_only=local_files_only,
        force_bf16_no_bnb=use_bf16_fast,
    )
    if adapter_dir is not None and Path(adapter_dir).exists():
        model = PeftModel.from_pretrained(model, str(adapter_dir))
        if use_bf16_fast:
            model = model.merge_and_unload()
    model.config.use_cache = True
    model.eval()
    report = count_model_parameters(
        model,
        model_id=verified_cfg.model_id,
        max_parameter_limit=verified_cfg.max_parameter_limit,
        precomputed_base_total=pre_report.total_logical_parameters,
    )
    return model, tokenizer, report
