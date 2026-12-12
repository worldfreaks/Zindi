"""Dynamic configuration system for <=3B LLM fine-tuning experiments."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

MAX_PARAMETER_LIMIT = 3_000_000_000


@dataclass(slots=True)
class QuantizationSpec:
    """4-bit NF4 QLoRA quantization settings (reduces VRAM, NOT logical parameter count)."""

    load_in_4bit: bool = True
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_compute_dtype: str = "bfloat16"
    bnb_4bit_use_double_quant: bool = True


@dataclass(slots=True)
class LoraSpec:
    """LoRA adapter hyperparameters defining which trainable weights are updated."""

    r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list[str] = field(
        default_factory=lambda: [
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ]
    )


@dataclass(slots=True)
class ModelConfig:
    """Model-agnostic specification supporting dynamic swapping under the 3B parameter limit."""

    model_id: str = "Qwen/Qwen2.5-1.5B-Instruct"
    model_name: str = "Qwen 2.5 1.5B Instruct"
    model_provider: str = "Qwen"
    model_parameter_count: int | None = None
    max_parameter_limit: int = MAX_PARAMETER_LIMIT
    model_dtype: str = "bfloat16"
    quantization: QuantizationSpec = field(default_factory=QuantizationSpec)
    lora: LoraSpec = field(default_factory=LoraSpec)
    tokenizer_id: str | None = None
    chat_template: str | None = None
    max_sequence_length: int = 1280

    def effective_tokenizer_id(self) -> str:
        return self.tokenizer_id or self.model_id


@dataclass(slots=True)
class TrainConfig:
    """Resource-optimized training parameters tuned for 8 GB VRAM GPUs (RTX 5060)."""

    num_train_epochs: float = 2.0
    per_device_train_batch_size: int = 1
    per_device_eval_batch_size: int = 1
    gradient_accumulation_steps: int = 4
    learning_rate: float = 2e-4
    lr_scheduler_type: str = "cosine"
    warmup_steps: int = 5
    weight_decay: float = 0.01
    optim: str = "paged_adamw_8bit"
    gradient_checkpointing: bool = True
    eval_steps: int = 10
    save_steps: int = 10
    logging_steps: int = 5
    save_total_limit: int = 2
    seed: int = 42


@dataclass(slots=True)
class RetrievalConfig:
    """Optional non-generative embedding reranker configuration."""

    embedding_model_id: str = "BAAI/bge-small-en-v1.5"
    use_dense_reranker: bool = True


@dataclass(slots=True)
class ExperimentConfig:
    """Complete self-contained configuration for a single fine-tuning & inference experiment."""

    experiment_name: str = "exp1_qwen25_1_5b_qlora"
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainConfig = field(default_factory=TrainConfig)
    retrieval: RetrievalConfig = field(default_factory=RetrievalConfig)
    train_csv: Path = Path("by_domain/train/transport/train.csv")
    train_sources_dir: Path = Path("by_domain/train/transport/sources")
    test_csv: Path = Path("by_domain/test/transport/test.csv")
    test_sources_dir: Path = Path("by_domain/test/transport/sources")
    data_dir: Path = Path("outputs/data")
    output_dir: Path = Path("outputs/experiments")

    def experiment_path(self) -> Path:
        return self.output_dir / self.experiment_name

    def to_dict(self) -> dict[str, Any]:
        raw = asdict(self)
        for k in ("train_csv", "train_sources_dir", "test_csv", "test_sources_dir", "data_dir", "output_dir"):
            raw[k] = str(raw[k])
        return raw

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8", newline="\n")
        return p

    @classmethod
    def load(
        cls,
        config_path: str | Path | None = None,
        *,
        model_id_override: str | None = None,
        experiment_name_override: str | None = None,
        max_parameter_limit_override: int | None = None,
    ) -> ExperimentConfig:
        """Load experiment configuration from JSON file, env vars (`MODEL_ID`, etc.), and CLI overrides."""
        data: dict[str, Any] = {}
        if config_path is not None:
            data = json.loads(Path(config_path).read_text(encoding="utf-8"))

        m_raw = dict(data.get("model", {}))
        q_raw = dict(m_raw.pop("quantization", {}))
        l_raw = dict(m_raw.pop("lora", {}))

        env_model_id = os.environ.get("MODEL_ID")
        if env_model_id and not model_id_override:
            model_id_override = env_model_id
        if model_id_override:
            m_raw["model_id"] = model_id_override
            m_raw.setdefault("model_name", model_id_override.split("/")[-1])
            m_raw.setdefault("model_provider", model_id_override.split("/")[0] if "/" in model_id_override else "huggingface")
            # Clear static parameter count when overridden dynamically so verifier checks actual weights
            if config_path is None or model_id_override != data.get("model", {}).get("model_id"):
                m_raw["model_parameter_count"] = None

        env_max_params = os.environ.get("MAX_PARAMETER_LIMIT")
        if env_max_params and max_parameter_limit_override is None:
            max_parameter_limit_override = int(env_max_params)
        if max_parameter_limit_override is not None:
            m_raw["max_parameter_limit"] = max_parameter_limit_override

        env_seq_len = os.environ.get("MAX_SEQUENCE_LENGTH")
        if env_seq_len:
            m_raw["max_sequence_length"] = int(env_seq_len)

        model_cfg = ModelConfig(
            **m_raw,
            quantization=QuantizationSpec(**q_raw),
            lora=LoraSpec(**l_raw),
        )
        train_cfg = TrainConfig(**dict(data.get("training", {})))
        ret_cfg = RetrievalConfig(**dict(data.get("retrieval", {})))

        exp_name = experiment_name_override or os.environ.get("EXPERIMENT_NAME") or data.get(
            "experiment_name",
            f"exp_{model_cfg.model_id.split('/')[-1].lower().replace('-', '_').replace('.', '_')}",
        )
        return cls(
            experiment_name=exp_name,
            model=model_cfg,
            training=train_cfg,
            retrieval=ret_cfg,
        )
