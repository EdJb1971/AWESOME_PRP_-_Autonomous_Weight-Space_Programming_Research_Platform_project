import json
from dataclasses import dataclass
from typing import Any

from weightforge.core.errors import BudgetExceeded
from weightforge.core.singletons import singleton
from weightforge.orchestrator.db_models import SessionRecord


class BudgetExceededError(BudgetExceeded):
    """Raised when agent tool call, transcript token, or forward/sequence/token budget is depleted."""


@dataclass(frozen=True)
class ExecutionBudgetReservation:
    """Worst-case preflight execution budget reservation for a tool call."""

    forward_passes: int = 0
    sequences: int = 0
    input_tokens: int = 0


class BudgetManager:
    """Enforces tool-call limits, transcript token budgets, and preflight/actual forward execution budgets."""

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
    def estimate_prompt_tokens(prompt: str) -> int:
        return min(128, max(1, (len(prompt) + 3) // 4 + 2))

    @classmethod
    def estimate_worst_case_execution(
        cls,
        action: str,
        tool_arguments: dict[str, Any],
    ) -> ExecutionBudgetReservation:
        """Compute worst-case forward/sequence/token reservation before execution."""
        if action == "trace_module":
            prompt = str(tool_arguments.get("prompt", ""))
            return ExecutionBudgetReservation(
                forward_passes=1,
                sequences=1,
                input_tokens=cls.estimate_prompt_tokens(prompt),
            )
        if action in {"trace_tokens", "real_trace"}:
            prompts = tool_arguments.get("prompts") or []
            if not isinstance(prompts, list) or not prompts:
                return ExecutionBudgetReservation(forward_passes=1, sequences=1, input_tokens=16)
            seq_count = len(prompts)
            tok_count = sum(cls.estimate_prompt_tokens(str(p)) for p in prompts)
            return ExecutionBudgetReservation(
                forward_passes=1,
                sequences=seq_count,
                input_tokens=tok_count,
            )
        if action in {"create_vector", "save_vector"}:
            pos = tool_arguments.get("positive_prompts") or []
            neg = tool_arguments.get("negative_prompts") or []
            if pos or neg:
                pos_list = pos if isinstance(pos, list) else []
                neg_list = neg if isinstance(neg, list) else []
                return ExecutionBudgetReservation(
                    forward_passes=(1 if pos_list else 0) + (1 if neg_list else 0),
                    sequences=len(pos_list) + len(neg_list),
                    input_tokens=sum(cls.estimate_prompt_tokens(str(p)) for p in pos_list + neg_list),
                )
            return ExecutionBudgetReservation()
        if action in {"intervene", "sweep_interventions"}:
            op = str(tool_arguments.get("operation", "zero"))
            prompt = str(tool_arguments.get("prompt", ""))
            prompt_tokens = cls.estimate_prompt_tokens(prompt)
            fwds = 1  # baseline capture
            seqs = 1
            toks = prompt_tokens
            if op == "patch" and tool_arguments.get("donor_prompt"):
                donor_tokens = cls.estimate_prompt_tokens(str(tool_arguments["donor_prompt"]))
                fwds += 1
                seqs += 1
                toks += donor_tokens
            elif op in {"mean", "resample"} and isinstance(tool_arguments.get("reference_prompts"), list):
                refs = tool_arguments["reference_prompts"]
                if refs:
                    fwds += 1
                    seqs += len(refs)
                    toks += sum(cls.estimate_prompt_tokens(str(r)) for r in refs)
            elif op == "steer" and (tool_arguments.get("positive_prompts") or tool_arguments.get("negative_prompts")):
                pos_list = tool_arguments.get("positive_prompts") or []
                neg_list = tool_arguments.get("negative_prompts") or []
                if isinstance(pos_list, list) and pos_list:
                    fwds += 1
                    seqs += len(pos_list)
                    toks += sum(cls.estimate_prompt_tokens(str(p)) for p in pos_list)
                if isinstance(neg_list, list) and neg_list:
                    fwds += 1
                    seqs += len(neg_list)
                    toks += sum(cls.estimate_prompt_tokens(str(p)) for p in neg_list)
            if action == "intervene":
                fwds += 1
                seqs += 1
                toks += prompt_tokens
            else:
                hooks = tool_arguments.get("hook_points") or []
                hook_count = len(hooks) if isinstance(hooks, list) and hooks else 1
                pos_map = tool_arguments.get("position_map")
                positions = tool_arguments.get("positions")
                if isinstance(pos_map, list) and pos_map:
                    col_count = len(pos_map)
                elif isinstance(positions, list) and positions:
                    col_count = len(positions)
                else:
                    col_count = prompt_tokens
                cells = hook_count * max(1, col_count)
                fwds += cells
                seqs += cells
                toks += cells * prompt_tokens
            return ExecutionBudgetReservation(forward_passes=fwds, sequences=seqs, input_tokens=toks)
        return ExecutionBudgetReservation()

    @staticmethod
    def check_preflight_reservation(
        session: SessionRecord,
        reservation: ExecutionBudgetReservation,
    ) -> None:
        """Verify worst-case forward/sequence/input-token budgets can accommodate reservation before running."""
        max_fwds = session.max_forward_passes if session.max_forward_passes is not None else 512
        used_fwds = session.forward_passes_used or 0
        if reservation.forward_passes > 0 and (used_fwds + reservation.forward_passes) > max_fwds:
            raise BudgetExceededError(
                f"Session {session.session_id} preflight forward-pass budget exceeded: "
                f"used {used_fwds} + worst-case {reservation.forward_passes} > limit {max_fwds}."
            )
        max_seqs = session.max_sequences if session.max_sequences is not None else 1024
        used_seqs = session.sequences_processed or 0
        if reservation.sequences > 0 and (used_seqs + reservation.sequences) > max_seqs:
            raise BudgetExceededError(
                f"Session {session.session_id} preflight sequence budget exceeded: "
                f"used {used_seqs} + worst-case {reservation.sequences} > limit {max_seqs}."
            )
        max_toks = session.max_input_tokens if session.max_input_tokens is not None else 32768
        used_toks = session.input_tokens_processed or 0
        if reservation.input_tokens > 0 and (used_toks + reservation.input_tokens) > max_toks:
            raise BudgetExceededError(
                f"Session {session.session_id} preflight input-token budget exceeded: "
                f"used {used_toks} + worst-case {reservation.input_tokens} > limit {max_toks}."
            )

    @staticmethod
    def extract_actual_execution_counts(response_model: Any) -> ExecutionBudgetReservation:
        """Extract actual measured forward_passes, sequences, and input_tokens from a service result."""
        counts = getattr(response_model, "counts", None)
        if counts is not None:
            fwds = int(getattr(counts, "forward_passes", 0) or getattr(counts, "forward_invocations", 0) or 0)
            seqs = int(getattr(counts, "sequences_processed", 0) or getattr(counts, "sequences", 0) or 0)
            toks = int(getattr(counts, "input_tokens_processed", 0) or getattr(counts, "input_tokens", 0) or 0)
            return ExecutionBudgetReservation(forward_passes=fwds, sequences=seqs, input_tokens=toks)
        inputs = getattr(response_model, "inputs", None)
        if isinstance(inputs, list) and inputs:
            toks = sum(len(getattr(item, "token_ids", [])) for item in inputs)
            return ExecutionBudgetReservation(forward_passes=1, sequences=len(inputs), input_tokens=toks)
        token_ids = getattr(response_model, "token_ids", None)
        if isinstance(token_ids, list) and token_ids:
            return ExecutionBudgetReservation(forward_passes=1, sequences=1, input_tokens=len(token_ids))
        return ExecutionBudgetReservation()

    @staticmethod
    def charge_actual_execution(
        session: SessionRecord,
        actual: ExecutionBudgetReservation,
    ) -> dict[str, int]:
        max_fwds = session.max_forward_passes if session.max_forward_passes is not None else 512
        max_seqs = session.max_sequences if session.max_sequences is not None else 1024
        max_toks = session.max_input_tokens if session.max_input_tokens is not None else 32768
        used_fwds = (session.forward_passes_used or 0) + actual.forward_passes
        used_seqs = (session.sequences_processed or 0) + actual.sequences
        used_toks = (session.input_tokens_processed or 0) + actual.input_tokens
        if actual.forward_passes > 0 and used_fwds > max_fwds:
            raise BudgetExceededError(
                f"Session {session.session_id} forward-pass budget exceeded ({used_fwds} > {max_fwds})."
            )
        if actual.sequences > 0 and used_seqs > max_seqs:
            raise BudgetExceededError(
                f"Session {session.session_id} sequence budget exceeded ({used_seqs} > {max_seqs})."
            )
        if actual.input_tokens > 0 and used_toks > max_toks:
            raise BudgetExceededError(
                f"Session {session.session_id} input-token budget exceeded ({used_toks} > {max_toks})."
            )
        session.forward_passes_used = used_fwds
        session.sequences_processed = used_seqs
        session.input_tokens_processed = used_toks
        return {
            "forward_passes_used": used_fwds,
            "forward_passes_remaining": max(0, max_fwds - used_fwds),
            "sequences_processed": used_seqs,
            "sequences_remaining": max(0, max_seqs - used_seqs),
            "input_tokens_processed": used_toks,
            "input_tokens_remaining": max(0, max_toks - used_toks),
        }

    @staticmethod
    def check_and_deduct_budget(
        session: SessionRecord,
        estimated_tokens: int,
        increment_call: bool = True,
    ) -> dict[str, int]:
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

        max_fwds = session.max_forward_passes if session.max_forward_passes is not None else 512
        max_seqs = session.max_sequences if session.max_sequences is not None else 1024
        max_toks = session.max_input_tokens if session.max_input_tokens is not None else 32768
        used_fwds = session.forward_passes_used or 0
        used_seqs = session.sequences_processed or 0
        used_toks = session.input_tokens_processed or 0

        return {
            "tool_calls_remaining": session.max_tool_calls - session.tool_calls_used,
            "tokens_consumed": session.tokens_consumed,
            "forward_passes_used": used_fwds,
            "forward_passes_remaining": max(0, max_fwds - used_fwds),
            "sequences_processed": used_seqs,
            "sequences_remaining": max(0, max_seqs - used_seqs),
            "input_tokens_processed": used_toks,
            "input_tokens_remaining": max(0, max_toks - used_toks),
        }


@singleton
def get_budget_manager() -> BudgetManager:
    return BudgetManager()
