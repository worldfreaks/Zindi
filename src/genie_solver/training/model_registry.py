"""Central model registry and automated <=3B parameter-limit verifier."""

from __future__ import annotations

import json
import logging
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, snapshot_download
from transformers import AutoConfig

from genie_solver.training.config import (
    MAX_PARAMETER_LIMIT,
    LoraSpec,
    ModelConfig,
    QuantizationSpec,
)

LOGGER = logging.getLogger(__name__)


class ParameterLimitError(ValueError):
    """Raised when a candidate model exceeds the strict competition parameter ceiling."""


@dataclass(frozen=True, slots=True)
class RegistryEntry:
    """Catalog metadata for known open-weights models (strictly validated against live weights)."""

    model_id: str
    model_name: str
    model_provider: str
    known_parameter_count: int
    default_target_modules: tuple[str, ...]
    gated: bool = False
    notes: str = ""


MODEL_REGISTRY: dict[str, RegistryEntry] = {
    "Qwen/Qwen2.5-1.5B-Instruct": RegistryEntry(
        model_id="Qwen/Qwen2.5-1.5B-Instruct",
        model_name="Qwen 2.5 1.5B Instruct",
        model_provider="Qwen",
        known_parameter_count=1_543_714_304,
        default_target_modules=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
        gated=False,
        notes="Strictly <=3.0B (1.54B total); ungated HF model, well suited for 8 GB VRAM.",
    ),
    "HuggingFaceTB/SmolLM2-1.7B-Instruct": RegistryEntry(
        model_id="HuggingFaceTB/SmolLM2-1.7B-Instruct",
        model_name="SmolLM2 1.7B Instruct",
        model_provider="HuggingFaceTB",
        known_parameter_count=1_711_376_384,
        default_target_modules=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
        gated=False,
        notes="Strictly <=3.0B (1.71B total); strong open compact instruct model.",
    ),
    "google/gemma-2-2b-it": RegistryEntry(
        model_id="google/gemma-2-2b-it",
        model_name="Gemma 2 2B Instruct",
        model_provider="google",
        known_parameter_count=2_614_341_888,
        default_target_modules=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
        gated=True,
        notes="Strictly <=3.0B (2.61B total); requires Hugging Face license token.",
    ),
    "Qwen/Qwen2.5-3B-Instruct": RegistryEntry(
        model_id="Qwen/Qwen2.5-3B-Instruct",
        model_name="Qwen 2.5 3B Instruct",
        model_provider="Qwen",
        known_parameter_count=3_085_938_688,
        default_target_modules=("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
        gated=False,
        notes="REJECTED under strict <=3,000,000,000 cap (3.086B actual total params).",
    ),
}


@dataclass(frozen=True, slots=True)
class ParameterReport:
    """Detailed verification report showing logical base vs trainable LoRA weights."""

    model_id: str
    total_logical_parameters: int
    trainable_parameters: int
    frozen_parameters: int
    trainable_percent: float
    max_parameter_limit: int
    verification_source: str
    compliant: bool
    trainable_module_names: tuple[str, ...] = ()


def estimate_params_from_config(cfg: Any) -> int | None:
    """Analytically compute dense transformer parameter count from AutoConfig without loading weights."""
    vocab = getattr(cfg, "vocab_size", None)
    hidden = getattr(cfg, "hidden_size", None)
    layers = getattr(cfg, "num_hidden_layers", None)
    inter = getattr(cfg, "intermediate_size", None)
    n_heads = getattr(cfg, "num_attention_heads", None)
    n_kv = getattr(cfg, "num_key_value_heads", n_heads)
    if not all(isinstance(v, int) and v > 0 for v in (vocab, hidden, layers, inter, n_heads, n_kv)):
        return None

    head_dim = getattr(cfg, "head_dim", hidden // n_heads)
    kv_dim = n_kv * head_dim
    q_dim = n_heads * head_dim
    attn_per_layer = hidden * q_dim + 2 * hidden * kv_dim + q_dim * hidden
    # SwiGLU / gated MLP has gate, up, and down projections
    mlp_per_layer = 3 * hidden * inter
    norms_per_layer = 2 * hidden
    tie_emb = bool(getattr(cfg, "tie_word_embeddings", True))
    emb = vocab * hidden if tie_emb else 2 * vocab * hidden
    return emb + layers * (attn_per_layer + mlp_per_layer + norms_per_layer) + hidden


def _count_cached_safetensors_params(model_id: str) -> int | None:
    """Read exact tensor element count directly from cached safetensors headers without loading weights."""
    try:
        snap = Path(snapshot_download(repo_id=model_id, local_files_only=True))
    except Exception:
        return None
    st_files = sorted(snap.glob("*.safetensors"))
    if not st_files:
        return None
    total = 0
    for fpath in st_files:
        with fpath.open("rb") as f:
            hdr_len = struct.unpack("<Q", f.read(8))[0]
            meta = json.loads(f.read(hdr_len).decode("utf-8"))
        for k, v in meta.items():
            if k == "__metadata__":
                continue
            prod = 1
            for d in v.get("shape", []):
                prod *= int(d)
            total += prod
    return total if total > 0 else None


def inspect_actual_parameter_count(
    model_id: str,
    *,
    local_files_only: bool = False,
) -> tuple[int, str]:
    """Verify actual model parameter count via cached safetensors, HF Hub metadata, or AutoConfig."""
    offline = local_files_only or os.environ.get("HF_HUB_OFFLINE", "").lower() in {"1", "true", "yes"}
    cached_total = _count_cached_safetensors_params(model_id)
    if cached_total is not None:
        return cached_total, "local_safetensors_header"

    if not offline:
        try:
            api = HfApi()
            info = api.model_info(model_id, files_metadata=False)
            if getattr(info, "safetensors", None) and getattr(info.safetensors, "total", None):
                total = int(info.safetensors.total)
                return total, "huggingface_safetensors_metadata"
        except Exception as exc:
            LOGGER.debug("Hub safetensors metadata lookup failed for %s: %s", model_id, exc)

    try:
        cfg = AutoConfig.from_pretrained(model_id, local_files_only=offline)
        est = estimate_params_from_config(cfg)
        if est is not None:
            return est, "transformers_config_architecture"
    except Exception as exc:
        LOGGER.debug("AutoConfig parameter estimation failed for %s: %s", model_id, exc)

    entry = MODEL_REGISTRY.get(model_id)
    if entry is not None:
        return entry.known_parameter_count, "registry_metadata_fallback"
    raise ParameterLimitError(
        f"Could not independently verify total parameter count for {model_id!r}; rejecting to guarantee compliance."
    )


def resolve_model_config(
    model_id: str | None = None,
    *,
    base_config: ModelConfig | None = None,
) -> ModelConfig:
    """Resolve a ModelConfig dynamically by model_id and registry metadata."""
    cfg = base_config or ModelConfig()
    target_id = model_id or cfg.model_id
    entry = MODEL_REGISTRY.get(target_id)
    target_modules = (
        list(entry.default_target_modules)
        if entry is not None
        else list(cfg.lora.target_modules)
    )
    return ModelConfig(
        model_id=target_id,
        model_name=entry.model_name if entry is not None else target_id.split("/")[-1],
        model_provider=entry.model_provider if entry is not None else (target_id.split("/")[0] if "/" in target_id else "huggingface"),
        model_parameter_count=cfg.model_parameter_count,
        max_parameter_limit=cfg.max_parameter_limit,
        model_dtype=cfg.model_dtype,
        quantization=QuantizationSpec(
            load_in_4bit=cfg.quantization.load_in_4bit,
            bnb_4bit_quant_type=cfg.quantization.bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=cfg.quantization.bnb_4bit_compute_dtype,
            bnb_4bit_use_double_quant=cfg.quantization.bnb_4bit_use_double_quant,
        ),
        lora=LoraSpec(
            r=cfg.lora.r,
            lora_alpha=cfg.lora.lora_alpha,
            lora_dropout=cfg.lora.lora_dropout,
            target_modules=target_modules,
        ),
        tokenizer_id=cfg.tokenizer_id or target_id,
        chat_template=cfg.chat_template,
        max_sequence_length=cfg.max_sequence_length,
    )


def verify_model_config(
    model_config: ModelConfig,
    *,
    local_files_only: bool = False,
) -> tuple[ModelConfig, ParameterReport]:
    """Verify actual model parameters do not exceed MAX_PARAMETER_LIMIT before downloading/training."""
    actual_params, source = inspect_actual_parameter_count(
        model_config.model_id,
        local_files_only=local_files_only,
    )
    limit = model_config.max_parameter_limit or MAX_PARAMETER_LIMIT
    if actual_params > limit:
        raise ParameterLimitError(
            f"Model {model_config.model_id!r} rejected: verified parameter count {actual_params:,} "
            f"exceeds strict limit {limit:,} (checked via {source}). Note: quantization does not alter parameter count."
        )
    updated = ModelConfig(
        model_id=model_config.model_id,
        model_name=model_config.model_name,
        model_provider=model_config.model_provider,
        model_parameter_count=actual_params,
        max_parameter_limit=limit,
        model_dtype=model_config.model_dtype,
        quantization=model_config.quantization,
        lora=model_config.lora,
        tokenizer_id=model_config.tokenizer_id,
        chat_template=model_config.chat_template,
        max_sequence_length=model_config.max_sequence_length,
    )
    report = ParameterReport(
        model_id=updated.model_id,
        total_logical_parameters=actual_params,
        trainable_parameters=0,
        frozen_parameters=actual_params,
        trainable_percent=0.0,
        max_parameter_limit=limit,
        verification_source=source,
        compliant=True,
    )
    return updated, report


def _logical_param_count(param: Any) -> int:
    """Return unquantized logical element count even when tensor is 4-bit packed uint8."""
    qstate = getattr(param, "quant_state", None)
    if qstate is not None and getattr(qstate, "shape", None) is not None:
        shape = qstate.shape
        prod = 1
        for dim in shape:
            prod *= int(dim)
        return prod
    return int(param.numel())


def count_model_parameters(
    model: Any,
    *,
    model_id: str,
    max_parameter_limit: int = MAX_PARAMETER_LIMIT,
    precomputed_base_total: int | None = None,
) -> ParameterReport:
    """Count exact logical total, frozen base, and trainable LoRA parameters on a live PyTorch/PEFT model."""
    trainable = 0
    frozen = 0
    trainable_modules: set[str] = set()
    for name, p in model.named_parameters():
        logical_n = _logical_param_count(p)
        if p.requires_grad:
            trainable += logical_n
            parts = name.split(".")
            if len(parts) >= 2:
                trainable_modules.add(parts[-2])
        else:
            frozen += logical_n

    # Base model count excludes newly added LoRA adapter tensors when verifying base compliance
    logical_total = frozen if trainable > 0 else frozen + trainable
    if precomputed_base_total is not None and precomputed_base_total > logical_total:
        logical_total = precomputed_base_total

    compliant = logical_total <= max_parameter_limit
    if not compliant:
        raise ParameterLimitError(
            f"Loaded model {model_id!r} exceeds strict limit: {logical_total:,} > {max_parameter_limit:,}."
        )
    pct = (trainable / max(1, logical_total + trainable)) * 100.0
    return ParameterReport(
        model_id=model_id,
        total_logical_parameters=logical_total,
        trainable_parameters=trainable,
        frozen_parameters=frozen,
        trainable_percent=round(pct, 4),
        max_parameter_limit=max_parameter_limit,
        verification_source="live_model_tensors",
        compliant=compliant,
        trainable_module_names=tuple(sorted(trainable_modules)),
    )
