"""Runtime configuration and Zindi competition budget constants."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


class BudgetExceededError(RuntimeError):
    """Raised if a question attempts to exceed Zindi's call or generated-token cap."""


@dataclass(slots=True)
class QuestionBudget:
    """Tracks per-question LLM calls and generated tokens."""

    max_calls: int = 15
    max_generated_tokens: int = 12000
    calls_used: int = 0
    generated_tokens: int = 0
    prompt_tokens: int = 0
    elapsed_s: float = 0.0
    call_log: list[dict[str, Any]] = field(default_factory=list)

    @property
    def remaining_calls(self) -> int:
        return max(0, self.max_calls - self.calls_used)

    @property
    def remaining_generated_tokens(self) -> int:
        return max(0, self.max_generated_tokens - self.generated_tokens)

    def can_call(self) -> bool:
        return self.remaining_calls > 0 and self.remaining_generated_tokens > 0

    def ensure_can_call(self) -> None:
        """Raise BudgetExceededError if either call or generated-token cap has been reached."""
        if not self.can_call():
            raise BudgetExceededError(
                f"Budget exhausted (calls={self.calls_used}/{self.max_calls}, "
                f"gen_tokens={self.generated_tokens}/{self.max_generated_tokens})."
            )


@dataclass(slots=True)
class SolverConfig:
    """Configuration enforcing Zindi's <=3B and per-question compute limits."""

    model: str = "Qwen/Qwen2.5-1.5B-Instruct"
    max_tokens_per_call: int = 1200

    # Official Zindi competition caps per question
    max_calls_per_question: int = 15
    max_generated_tokens_per_question: int = 12000

    # Tool execution safeguards
    python_timeout_s: int = 30
    max_tool_output_chars: int = 16000
    max_briefing_chars: int = 9500
