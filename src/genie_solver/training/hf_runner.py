"""Local Hugging Face generative runner matching QuestionBudget (<=15 calls, <=12k gen tokens)."""

from __future__ import annotations

import gc
import time
from pathlib import Path
from typing import Any

import torch
from transformers import StoppingCriteria, StoppingCriteriaList

from genie_solver.config import QuestionBudget
from genie_solver.training.config import ModelConfig
from genie_solver.training.trainer import load_adapter_for_eval


class _StopOnSubstrings(StoppingCriteria):
    """Stop autoregressive generation as soon as a sequence matches any stop string."""

    def __init__(self, tokenizer: Any, start_len: int, stop_strings: list[str]) -> None:
        self.tokenizer = tokenizer
        self.start_len = start_len
        self.stop_strings = stop_strings

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs: Any) -> bool:
        gen_ids = input_ids[0, self.start_len :]
        if gen_ids.numel() < 2:
            return False
        tail_ids = gen_ids[-24:]
        text = self.tokenizer.decode(tail_ids, skip_special_tokens=True)
        return any(s in text for s in self.stop_strings)


class HFGenerativeClient:
    """Budget-enforcing <=3B Hugging Face inference client (base or fine-tuned PEFT adapter)."""

    def __init__(
        self,
        model_cfg: ModelConfig,
        *,
        adapter_dir: Path | None = None,
        max_tokens_per_call: int = 900,
        local_files_only: bool = False,
    ) -> None:
        self.model_cfg = model_cfg
        self.adapter_dir = adapter_dir
        self.max_tokens_per_call = max_tokens_per_call
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        self.model, self.tokenizer, self.param_report = load_adapter_for_eval(
            model_cfg,
            adapter_dir=adapter_dir,
            local_files_only=local_files_only,
        )
        self._supports_system: bool | None = None

    def _prepare_messages(self, messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        cleaned = [{"role": str(m["role"]), "content": str(m["content"])} for m in messages]
        if self._supports_system is None:
            try:
                self.tokenizer.apply_chat_template(cleaned, tokenize=False, add_generation_prompt=True)
                self._supports_system = True
            except Exception:
                self._supports_system = False
        if not self._supports_system:
            sys_txt = "\n\n".join(m["content"] for m in cleaned if m["role"] == "system")
            rest = [m for m in cleaned if m["role"] != "system"]
            if sys_txt and rest and rest[0]["role"] == "user":
                rest[0]["content"] = sys_txt + "\n\n" + rest[0]["content"]
            return rest
        return cleaned

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        budget: QuestionBudget,
        tools: list[dict[str, Any]] | None = None,
        format_schema: dict[str, Any] | str | None = None,
        temperature_override: float | None = None,
        stop: list[str] | None = None,
    ) -> dict[str, Any]:
        """Generate one assistant reply while strictly tracking competition call & token budgets."""
        budget.ensure_can_call()

        prepared = self._prepare_messages(messages)
        if format_schema is not None:
            prepared = prepared + [
                {
                    "role": "user",
                    "content": "Return ONLY a valid JSON object matching keys `answer` and `evidence`.",
                }
            ]

        prompt_text = self.tokenizer.apply_chat_template(
            prepared,
            tokenize=False,
            add_generation_prompt=True,
        )
        # Keep context window comfortably inside 8 GB VRAM while fitting Step-0 briefing + recent turns
        tok_limit = int(getattr(self.tokenizer, "model_max_length", 4608) or 4608)
        if tok_limit > 32768:
            tok_limit = 4608
        max_inp = max(3072, min(tok_limit, 4608))
        inputs = self.tokenizer(
            prompt_text,
            return_tensors="pt",
            truncation=True,
            max_length=max_inp,
        )
        device = next(self.model.parameters()).device
        inputs = {k: v.to(device) for k, v in inputs.items()}
        in_len = int(inputs["input_ids"].shape[1])

        max_new = min(self.max_tokens_per_call, budget.remaining_generated_tokens)
        temp = 0.0 if temperature_override is None else float(temperature_override)
        do_sample = temp > 0.0
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": max_new,
            "do_sample": do_sample,
            "pad_token_id": self.tokenizer.pad_token_id,
            "eos_token_id": self.tokenizer.eos_token_id,
        }
        if do_sample:
            gen_kwargs["temperature"] = temp
            gen_kwargs["top_p"] = 0.9

        if stop:
            gen_kwargs["stopping_criteria"] = StoppingCriteriaList(
                [_StopOnSubstrings(self.tokenizer, in_len, list(stop))]
            )

        t0 = time.perf_counter()
        with torch.inference_mode():
            out_ids = self.model.generate(**inputs, **gen_kwargs)
        dt = time.perf_counter() - t0

        new_tokens = out_ids[0, in_len:]
        gen_count = int(new_tokens.numel())
        raw_text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        if stop:
            for s in stop:
                if s in raw_text:
                    raw_text = raw_text.split(s, 1)[0]

        budget.calls_used += 1
        budget.prompt_tokens += in_len
        budget.generated_tokens += gen_count
        budget.elapsed_s += dt
        budget.call_log.append({
            "call": budget.calls_used,
            "prompt_tokens": in_len,
            "eval_tokens": gen_count,
            "elapsed_s": round(dt, 3),
        })
        return {"message": {"role": "assistant", "content": raw_text}}

    def peak_vram_mib(self) -> float:
        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        return 0.0

    def close(self) -> None:
        """Unload model weights cleanly so another experiment can fit inside 8 GB VRAM."""
        if hasattr(self, "model"):
            del self.model
        if hasattr(self, "tokenizer"):
            del self.tokenizer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
