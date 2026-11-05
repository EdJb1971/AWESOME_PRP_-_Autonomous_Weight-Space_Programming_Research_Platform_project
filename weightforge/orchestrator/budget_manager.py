import hashlib
import json
from dataclasses import dataclass
from typing import Any

from weightforge.core.errors import BudgetExceeded, Conflict
from weightforge.core.singletons import singleton
from weightforge.orchestrator.db_models import SessionRecord


class BudgetExceededError(BudgetExceeded):
    """Raised when agent tool call, transcript token, or forward/sequence/token/eval/time budget is depleted."""


@dataclass(frozen=True)
class ExecutionBudgetReservation:
    """Worst-case preflight execution budget reservation for a tool call."""

    forward_passes: int = 0
    sequences: int = 0
    input_tokens: int = 0
    evaluation_calls: int = 0
    candidate_attempts: int = 0


EVIDENCE_POLICIES = {"weights_only", "attention_only", "activation_access", "output_access"}
SEARCH_MODES = {"one_shot", "iterative_search"}
PUBLICATION_PERMISSIONS = {"none", "local_export_only", "external_publication"}
SESSION_STATES = {"active", "paused", "completed", "aborted"}


def sanitize_tool_arguments_for_lineage(tool_arguments: dict[str, Any]) -> dict[str, Any]:
    """Sanitize and bound tool arguments before persisting to SQLite lineage (fixing D18)."""
    sanitized: dict[str, Any] = {}
    for key, val in tool_arguments.items():
        if key in {"u_matrix", "v_matrix"} and isinstance(val, list):
            rows = len(val)
            cols = len(val[0]) if rows and isinstance(val[0], list) else 0
            flat = [float(x) for row in val if isinstance(row, list) for x in row if isinstance(x, (int, float))]
            digest = hashlib.sha256(json.dumps(val, separators=(",", ":")).encode("utf-8")).hexdigest()
            sanitized[key] = {
                "_sanitized_matrix": True,
                "shape": [rows, cols],
                "sha256": digest,
                "preview": flat[:8],
            }
        elif key in {"vector", "values"} and isinstance(val, list) and len(val) > 32:
            digest = hashlib.sha256(json.dumps(val, separators=(",", ":")).encode("utf-8")).hexdigest()
            sanitized[key] = {
                "_sanitized_vector": True,
                "length": len(val),
                "sha256": digest,
                "preview": val[:8],
            }
        elif key == "indices" and isinstance(val, list) and len(val) > 32:
            digest = hashlib.sha256(json.dumps(val, separators=(",", ":")).encode("utf-8")).hexdigest()
            sanitized[key] = {
                "_sanitized_indices": True,
                "count": len(val),
                "sha256": digest,
                "preview": val[:8],
            }
        elif isinstance(val, str) and len(val) > 512:
            sanitized[key] = val[:512] + "…"
        else:
            sanitized[key] = val
    return sanitized


def compute_action_digest(
    *,
    session_id: str,
    model_id: str,
    operation: str,
    scope: str,
    state_id_before: str | None,
    content_digest_before: str | None,
    tool_arguments: dict[str, Any],
) -> str:
    """Compute a deterministic SHA-256 digest binding an approval to the exact state, operation, scope, and arguments."""
    canonical_args = dict(tool_arguments)
    canonical_args.pop("approval_id", None)
    if operation == "apply_patch":
        canonical_args.pop("patch_id", None)
    payload = {
        "session_id": session_id,
        "model_id": model_id,
        "operation": operation,
        "scope": scope,
        "state_id_before": state_id_before or "",
        "content_digest_before": content_digest_before or "",
        "arguments": canonical_args,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class BudgetManager:
    """Enforces session status, evidence policy, model scope, and atomic preflight/settled budgets."""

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

    @staticmethod
    def estimate_max_output_tokens(action: str) -> int:
        """Conservative upper bound on serialized output tokens reserved BEFORE executing side effects."""
        if action in {"unload_model", "revert_patch", "rollback_patch", "get_vector"}:
            return 64
        if action in {"apply_patch", "create_vector", "load_model", "get_model_info", "list_models"}:
            return 120
        return 160

    @staticmethod
    def validate_session_active(session: SessionRecord) -> None:
        status = session.status or "active"
        if status != "active":
            raise Conflict(f"Session '{session.session_id}' is '{status}' and cannot execute tool calls.")

    @staticmethod
    def validate_session_model_scope(
        session: SessionRecord,
        action: str,
        target_model_id: str | None,
    ) -> None:
        """Enforce that a session bound to a concrete model_id cannot operate on a different model (fixing D18/§3.8)."""
        if action in {"load_model", "list_models", "get_evaluation"}:
            return
        bound = (session.model_id or "").strip()
        if not bound or bound in {"global", "matrix"}:
            return
        if target_model_id and target_model_id != bound:
            raise BudgetExceededError(
                f"Session '{session.session_id}' is bound to model '{bound}' and cannot access model '{target_model_id}'."
            )

    @staticmethod
    def enforce_evidence_policy(
        session: SessionRecord,
        action: str,
        tool_arguments: dict[str, Any],
    ) -> None:
        """Enforce experimental evidence access policy at tool dispatch (Slice 6.2)."""
        policy = session.evidence_policy or "output_access"
        search_mode = session.search_mode or "iterative_search"

        if search_mode == "one_shot":
            if (
                action == "apply_patch"
                and not tool_arguments.get("dry_run", False)
                and (session.candidate_attempts_used or 0) >= 1
            ):
                raise BudgetExceededError(
                    f"Session '{session.session_id}' is configured for 'one_shot' edit policy and has already attempted a candidate edit."
                )
            if (
                action in {"evaluate", "compare_candidate", "run_regression", "run_final_evaluation", "run_benchmark"}
                and (session.evaluation_calls_used or 0) >= 1
            ):
                raise BudgetExceededError(
                    f"Session '{session.session_id}' is configured for 'one_shot' policy and has already consumed its single evaluation."
                )

        forward_tools = {
            "trace_module",
            "trace_tokens",
            "get_trace",
            "intervene",
            "sweep_interventions",
            "create_vector",
            "trace_activations",
            "causal_intervene",
            "evaluate",
            "get_evaluation",
            "compare_candidate",
            "run_regression",
            "run_final_evaluation",
            "run_benchmark",
        }
        eval_tools = {
            "evaluate",
            "get_evaluation",
            "compare_candidate",
            "run_regression",
            "run_final_evaluation",
            "run_benchmark",
        }
        intervention_or_lens_tools = {
            "intervene",
            "sweep_interventions",
            "create_vector",
            "causal_intervene",
        }

        if policy == "weights_only":
            if action in forward_tools:
                raise BudgetExceededError(
                    f"Evidence policy 'weights_only' forbids forward-pass or evaluation tool '{action}'."
                )
            if action == "get_vector":
                raise BudgetExceededError("Evidence policy 'weights_only' forbids activation direction vector access.")
        elif policy == "attention_only":
            if action in eval_tools or action in intervention_or_lens_tools or action == "trace_activations":
                raise BudgetExceededError(
                    f"Evidence policy 'attention_only' forbids '{action}'; only attention hook traces are permitted."
                )
            if action == "trace_module":
                hp = str(tool_arguments.get("hook_point", ""))
                if "attn" not in hp:
                    raise BudgetExceededError(f"Evidence policy 'attention_only' forbids non-attention hook '{hp}'.")
            if action == "trace_tokens":
                if tool_arguments.get("include_logit_lens"):
                    raise BudgetExceededError("Evidence policy 'attention_only' forbids logit-lens output projection.")
                hooks = tool_arguments.get("hook_points") or []
                if any("attn" not in str(h) for h in hooks):
                    raise BudgetExceededError(
                        "Evidence policy 'attention_only' permits only attention hook points (blocks[i].attn_out)."
                    )
            if action == "get_trace":
                hp = tool_arguments.get("hook_point")
                if not hp or "attn" not in str(hp):
                    raise BudgetExceededError(
                        "Evidence policy 'attention_only' requires an explicit attention hook_point filter on get_trace."
                    )
        elif policy == "activation_access":
            if action in eval_tools or action in intervention_or_lens_tools:
                raise BudgetExceededError(
                    f"Evidence policy 'activation_access' forbids output/logit/evaluation tool '{action}'."
                )
            if action == "trace_tokens" and tool_arguments.get("include_logit_lens"):
                raise BudgetExceededError("Evidence policy 'activation_access' forbids logit-lens output projection.")

    @classmethod
    def estimate_worst_case_execution(
        cls,
        action: str,
        tool_arguments: dict[str, Any],
    ) -> ExecutionBudgetReservation:
        """Compute worst-case forward/sequence/token/eval/candidate reservation before execution."""
        cand = 1 if (action == "apply_patch" and not tool_arguments.get("dry_run", False)) else 0
        if action in {"evaluate", "compare_candidate", "run_regression", "run_final_evaluation", "run_benchmark"}:
            panels = (tool_arguments.get("protocol") or {}).get("panels") or [{}]
            panel_count = len(panels) if isinstance(panels, list) and panels else 1
            return ExecutionBudgetReservation(
                forward_passes=panel_count,
                sequences=panel_count,
                input_tokens=panel_count * 16,
                evaluation_calls=1,
                candidate_attempts=cand,
            )
        if action == "trace_module":
            prompt = str(tool_arguments.get("prompt", ""))
            return ExecutionBudgetReservation(
                forward_passes=1,
                sequences=1,
                input_tokens=cls.estimate_prompt_tokens(prompt),
                candidate_attempts=cand,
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
                candidate_attempts=cand,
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
                    candidate_attempts=cand,
                )
            return ExecutionBudgetReservation(candidate_attempts=cand)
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
            return ExecutionBudgetReservation(
                forward_passes=fwds,
                sequences=seqs,
                input_tokens=toks,
                candidate_attempts=cand,
            )
        return ExecutionBudgetReservation(candidate_attempts=cand)

    @staticmethod
    def check_preflight_reservation(
        session: SessionRecord,
        reservation: ExecutionBudgetReservation,
    ) -> None:
        """Verify worst-case forward/sequence/input-token/eval/candidate/time budgets before running."""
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
        max_evals = session.max_evaluation_calls if session.max_evaluation_calls is not None else 16
        used_evals = session.evaluation_calls_used or 0
        if reservation.evaluation_calls > 0 and (used_evals + reservation.evaluation_calls) > max_evals:
            raise BudgetExceededError(
                f"Session {session.session_id} evaluation feedback budget exceeded: "
                f"used {used_evals} + {reservation.evaluation_calls} > limit {max_evals}."
            )
        max_cands = session.max_candidate_attempts if session.max_candidate_attempts is not None else 16
        used_cands = session.candidate_attempts_used or 0
        if reservation.candidate_attempts > 0 and (used_cands + reservation.candidate_attempts) > max_cands:
            raise BudgetExceededError(
                f"Session {session.session_id} candidate search budget exceeded: "
                f"used {used_cands} + {reservation.candidate_attempts} > limit {max_cands}."
            )
        max_wall = session.max_wall_clock_seconds if session.max_wall_clock_seconds is not None else 600.0
        used_wall = session.wall_clock_seconds_used or 0.0
        if used_wall >= max_wall:
            raise BudgetExceededError(
                f"Session {session.session_id} wall-clock budget exhausted ({used_wall:.2f}s >= {max_wall:.2f}s)."
            )
        max_gpu = session.max_gpu_seconds if session.max_gpu_seconds is not None else 600.0
        used_gpu = session.gpu_seconds_used or 0.0
        if used_gpu >= max_gpu:
            raise BudgetExceededError(
                f"Session {session.session_id} GPU-seconds budget exhausted ({used_gpu:.2f}s >= {max_gpu:.2f}s)."
            )

    @staticmethod
    def extract_actual_execution_counts(
        response_model: Any,
        *,
        action: str = "",
        dry_run: bool = False,
    ) -> ExecutionBudgetReservation:
        """Extract actual measured forward_passes, sequences, input_tokens, and eval/candidate counts."""
        eval_calls = 1 if action in {"evaluate", "compare_candidate", "run_regression", "run_final_evaluation"} else 0
        cand_attempts = 1 if (action == "apply_patch" and not dry_run) else 0
        counts = getattr(response_model, "counts", None)
        if counts is not None:
            fwds = int(getattr(counts, "forward_passes", 0) or getattr(counts, "forward_invocations", 0) or 0)
            seqs = int(getattr(counts, "sequences_processed", 0) or getattr(counts, "sequences", 0) or 0)
            toks = int(getattr(counts, "input_tokens_processed", 0) or getattr(counts, "input_tokens", 0) or 0)
            return ExecutionBudgetReservation(
                forward_passes=fwds,
                sequences=seqs,
                input_tokens=toks,
                evaluation_calls=eval_calls,
                candidate_attempts=cand_attempts,
            )
        inputs = getattr(response_model, "inputs", None)
        if isinstance(inputs, list) and inputs:
            toks = sum(len(getattr(item, "token_ids", [])) for item in inputs)
            return ExecutionBudgetReservation(
                forward_passes=1,
                sequences=len(inputs),
                input_tokens=toks,
                evaluation_calls=eval_calls,
                candidate_attempts=cand_attempts,
            )
        token_ids = getattr(response_model, "token_ids", None)
        if isinstance(token_ids, list) and token_ids:
            return ExecutionBudgetReservation(
                forward_passes=1,
                sequences=1,
                input_tokens=len(token_ids),
                evaluation_calls=eval_calls,
                candidate_attempts=cand_attempts,
            )
        return ExecutionBudgetReservation(evaluation_calls=eval_calls, candidate_attempts=cand_attempts)

    @staticmethod
    def format_budget_snapshot(session: SessionRecord) -> dict[str, Any]:
        max_fwds = session.max_forward_passes if session.max_forward_passes is not None else 512
        max_seqs = session.max_sequences if session.max_sequences is not None else 1024
        max_toks = session.max_input_tokens if session.max_input_tokens is not None else 32768
        max_evals = session.max_evaluation_calls if session.max_evaluation_calls is not None else 16
        max_cands = session.max_candidate_attempts if session.max_candidate_attempts is not None else 16
        max_wall = session.max_wall_clock_seconds if session.max_wall_clock_seconds is not None else 600.0
        max_gpu = session.max_gpu_seconds if session.max_gpu_seconds is not None else 600.0

        used_fwds = session.forward_passes_used or 0
        used_seqs = session.sequences_processed or 0
        used_toks = session.input_tokens_processed or 0
        used_evals = session.evaluation_calls_used or 0
        used_cands = session.candidate_attempts_used or 0
        used_wall = float(session.wall_clock_seconds_used or 0.0)
        used_gpu = float(session.gpu_seconds_used or 0.0)

        return {
            "tool_calls_remaining": max(0, (session.max_tool_calls or 20) - (session.tool_calls_used or 0)),
            "tokens_consumed": session.tokens_consumed or 0,
            "forward_passes_used": used_fwds,
            "forward_passes_remaining": max(0, max_fwds - used_fwds),
            "sequences_processed": used_seqs,
            "sequences_remaining": max(0, max_seqs - used_seqs),
            "input_tokens_processed": used_toks,
            "input_tokens_remaining": max(0, max_toks - used_toks),
            "evaluation_calls_used": used_evals,
            "evaluation_calls_remaining": max(0, max_evals - used_evals),
            "candidate_attempts_used": used_cands,
            "candidate_attempts_remaining": max(0, max_cands - used_cands),
            "wall_clock_seconds_used": round(used_wall, 4),
            "wall_clock_seconds_remaining": round(max(0.0, max_wall - used_wall), 4),
            "gpu_seconds_used": round(used_gpu, 4),
            "gpu_seconds_remaining": round(max(0.0, max_gpu - used_gpu), 4),
            "evidence_policy": session.evidence_policy or "output_access",
            "search_mode": session.search_mode or "iterative_search",
        }

    @classmethod
    def charge_actual_execution(
        cls,
        session: SessionRecord,
        actual: ExecutionBudgetReservation,
        *,
        wall_clock_seconds: float = 0.0,
        gpu_seconds: float = 0.0,
    ) -> dict[str, Any]:
        max_fwds = session.max_forward_passes if session.max_forward_passes is not None else 512
        max_seqs = session.max_sequences if session.max_sequences is not None else 1024
        max_toks = session.max_input_tokens if session.max_input_tokens is not None else 32768
        max_evals = session.max_evaluation_calls if session.max_evaluation_calls is not None else 16
        max_cands = session.max_candidate_attempts if session.max_candidate_attempts is not None else 16
        used_fwds = (session.forward_passes_used or 0) + actual.forward_passes
        used_seqs = (session.sequences_processed or 0) + actual.sequences
        used_toks = (session.input_tokens_processed or 0) + actual.input_tokens
        used_evals = (session.evaluation_calls_used or 0) + actual.evaluation_calls
        used_cands = (session.candidate_attempts_used or 0) + actual.candidate_attempts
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
        if actual.evaluation_calls > 0 and used_evals > max_evals:
            raise BudgetExceededError(
                f"Session {session.session_id} evaluation call budget exceeded ({used_evals} > {max_evals})."
            )
        if actual.candidate_attempts > 0 and used_cands > max_cands:
            raise BudgetExceededError(
                f"Session {session.session_id} candidate attempts budget exceeded ({used_cands} > {max_cands})."
            )
        session.forward_passes_used = used_fwds
        session.sequences_processed = used_seqs
        session.input_tokens_processed = used_toks
        session.evaluation_calls_used = used_evals
        session.candidate_attempts_used = used_cands
        session.wall_clock_seconds_used = (session.wall_clock_seconds_used or 0.0) + max(0.0, wall_clock_seconds)
        session.gpu_seconds_used = (session.gpu_seconds_used or 0.0) + max(0.0, gpu_seconds)
        return cls.format_budget_snapshot(session)

    @classmethod
    def check_and_deduct_budget(
        cls,
        session: SessionRecord,
        estimated_tokens: int,
        increment_call: bool = True,
    ) -> dict[str, Any]:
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

        return cls.format_budget_snapshot(session)


@singleton
def get_budget_manager() -> BudgetManager:
    return BudgetManager()
