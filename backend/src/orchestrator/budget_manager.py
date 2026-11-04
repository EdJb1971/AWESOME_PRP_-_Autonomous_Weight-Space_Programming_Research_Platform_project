import json
from typing import Any, Dict, Optional
from backend.src.orchestrator.db_models import SessionRecord


class BudgetExceededError(Exception):
    """Raised when agent tool call or token budget is depleted."""
    pass


class BudgetManager:
    """Enforces tool-call limits and token consumption budgets per agent session."""

    @staticmethod
    def estimate_tokens_for_payload(data: Any) -> int:
        """Rough token estimation: ~4 characters per token."""
        if data is None:
            return 0
        if isinstance(data, (dict, list)):
            serialized = json.dumps(data)
        else:
            serialized = str(data)
        return max(1, len(serialized) // 4)

    @staticmethod
    def check_and_deduct_budget(
        session: SessionRecord,
        estimated_tokens: int,
        increment_call: bool = True,
    ) -> Dict[str, int]:
        remaining_calls = session.max_tool_calls - session.tool_calls_used
        if increment_call and remaining_calls <= 0:
            raise BudgetExceededError(
                f"Session {session.session_id} has exhausted its tool call budget ({session.max_tool_calls})."
            )

        if (session.tokens_consumed + estimated_tokens) > session.max_token_budget:
            raise BudgetExceededError(
                f"Session {session.session_id} token budget exceeded. "
                f"Consumed {session.tokens_consumed} + {estimated_tokens} > limit {session.max_token_budget}."
            )

        if increment_call:
            session.tool_calls_used += 1
        session.tokens_consumed += estimated_tokens

        return {
            "tool_calls_remaining": session.max_tool_calls - session.tool_calls_used,
            "tokens_consumed": session.tokens_consumed,
        }


_default_budget_manager: Optional[BudgetManager] = None


def get_budget_manager() -> BudgetManager:
    global _default_budget_manager
    if _default_budget_manager is None:
        _default_budget_manager = BudgetManager()
    return _default_budget_manager
