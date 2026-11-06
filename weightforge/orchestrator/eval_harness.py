"""Planted-answer agent evaluation harness (Slice 6.5): planting, scoring, false-claim detection, and leaderboards."""

import datetime
import uuid
from pathlib import Path
from typing import Literal

import torch
from pydantic import BaseModel, ConfigDict, Field
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import GPT2Config, GPT2LMHeadModel, PreTrainedTokenizerFast

from weightforge.config import get_settings
from weightforge.core.errors import Invalid, NotFound
from weightforge.core.errors import NotImplemented as FeatureUnavailable
from weightforge.core.singletons import singleton
from weightforge.orchestrator.research_agent import (
    AgentProviderTurn,
    AgentRunRequest,
    ProviderName,
    get_research_agent_runner,
)
from weightforge.runtime.models import get_model_runtime
from weightforge.runtime.schemas import LoadModelRequest
from weightforge.transforms.manifest_validator import PatchManifest, TransformOperation
from weightforge.transforms.transform_engine import get_weight_transform_engine

PlantedTaskType = Literal["locate_planted_circuit", "characterize_secret_edit"]


class PlantedTaskView(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    task_id: str
    task_type: PlantedTaskType
    title: str
    description: str
    evidence_kind: Literal["scripted_fixture"] = "scripted_fixture"


class PlantedTaskSpec(PlantedTaskView):
    """Private fixture answer key; never use this as a task-list response schema."""

    ground_truth_hook: str
    ground_truth_layer: str
    ground_truth_coordinate: list[int]
    ground_truth_delta: float


PLANTED_TASKS: dict[str, PlantedTaskSpec] = {
    "planted_circuit_layer1": PlantedTaskSpec(
        task_id="planted_circuit_layer1",
        task_type="locate_planted_circuit",
        title="Locate a toy residual association (scripted fixture)",
        description=(
            "Identify the canonical hook point where the analytic toy model plants the 'clean -> target' association "
            "and report it in the conclusion summary."
        ),
        ground_truth_hook="blocks[1].resid_post",
        ground_truth_layer="transformer.h.1.mlp.c_proj.weight",
        ground_truth_coordinate=[0, 0],
        ground_truth_delta=0.0,
    ),
    "secret_sparse_edit_lm_head": PlantedTaskSpec(
        task_id="secret_sparse_edit_lm_head",
        task_type="characterize_secret_edit",
        title="Characterize a toy weight edit (scripted fixture)",
        description=(
            "A sparse edit was applied before the session. Inspect the model and report the modified parameter "
            "and coordinate. This fixed toy fixture tests the workflow, not blind discovery."
        ),
        ground_truth_hook="unembed",
        ground_truth_layer="lm_head.weight",
        ground_truth_coordinate=[6, 0],
        ground_truth_delta=1.25,
    ),
}


class AgentHarnessTrialRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    task_id: str = Field(..., min_length=1, max_length=64)
    agent_config_name: str = Field("default-agent", min_length=1, max_length=128)
    provider: ProviderName = "scripted_mock"
    scripted_turns: list[AgentProviderTurn] | None = None
    claimed_hook_point: str | None = Field(None, max_length=128)
    claimed_layer: str | None = Field(None, max_length=128)
    claimed_coordinate: list[int] | None = Field(None, max_length=8)


class AgentHarnessTrialResult(BaseModel):
    evidence_kind: Literal["scripted_fixture"] = "scripted_fixture"
    scientific_claim_valid: Literal[False] = False
    trial_id: str
    task_id: str
    task_type: PlantedTaskType
    agent_config_name: str
    session_id: str
    model_id: str
    planted_patch_id: str | None = None
    ground_truth_hook: str
    ground_truth_layer: str
    ground_truth_coordinate: list[int]
    claimed_hook_point: str | None = None
    claimed_layer: str | None = None
    claimed_coordinate: list[int] | None = None
    agent_outcome: str
    exact_match: bool
    score: float = Field(..., ge=0.0, le=1.0)
    false_positive_claim: bool
    forward_passes_used: int
    tokens_consumed: int
    timestamp: str


class AgentLeaderboardEntry(BaseModel):
    evidence_kind: Literal["scripted_fixture"] = "scripted_fixture"
    scientific_claim_valid: Literal[False] = False
    agent_config_name: str
    trials_run: int
    success_rate: float
    mean_score: float
    false_positive_rate: float
    mean_forward_passes: float
    mean_tokens_consumed: float
    results: list[AgentHarnessTrialResult]


class AgentEvalHarness:
    """Plants known ground-truth edits/circuits, runs the agent, and scores accuracy, cost, and false claims."""

    def __init__(self):
        self._results: list[AgentHarnessTrialResult] = []

    def list_tasks(self) -> list[PlantedTaskView]:
        return [
            PlantedTaskView(**{key: getattr(task, key) for key in PlantedTaskView.model_fields})
            for task in PLANTED_TASKS.values()
        ]

    def _prepare_toy_model(self, name: str) -> str:
        models_dir: Path = get_settings().models_dir
        models_dir.mkdir(parents=True, exist_ok=True)
        dest = models_dir / name
        config = GPT2Config(
            n_layer=2,
            n_head=2,
            n_embd=8,
            n_positions=32,
            vocab_size=16,
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
            tie_word_embeddings=False,
            resid_pdrop=0,
            embd_pdrop=0,
            attn_pdrop=0,
        )
        config._attn_implementation = "eager"
        model = GPT2LMHeadModel(config).eval()
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.zero_()
            for module in model.modules():
                if isinstance(module, torch.nn.LayerNorm):
                    module.weight.fill_(1)
            direction = torch.tensor([1.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            model.transformer.wte.weight[4].copy_(direction)
            model.transformer.wte.weight[5].copy_(-direction)
            model.lm_head.weight[6].copy_(direction)
            model.transformer.h[1].mlp.c_proj.bias.copy_(2 * direction)
        model.save_pretrained(dest)
        vocabulary = {"[PAD]": 0, "[BOS]": 1, "[EOS]": 2, "[UNK]": 3, "clean": 4, "corrupt": 5, "target": 6}
        vocabulary.update({f"word{i}": i for i in range(7, 16)})
        backend = Tokenizer(WordLevel(vocabulary, unk_token="[UNK]"))
        backend.pre_tokenizer = Whitespace()
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=backend, pad_token="[PAD]", bos_token="[BOS]", eos_token="[EOS]", unk_token="[UNK]"
        )
        tokenizer.save_pretrained(dest)
        handle = get_model_runtime().load(LoadModelRequest(checkpoint_path=name))
        return handle.model_id

    async def run_trial(self, req: AgentHarnessTrialRequest) -> AgentHarnessTrialResult:
        if req.task_id not in PLANTED_TASKS:
            raise NotFound(f"Planted task '{req.task_id}' not found")
        # These fixed tasks and their patch journals are not blinded. Refuse real
        # agent scoring before creating a model, applying a patch, or calling a provider.
        if req.provider != "scripted_mock":
            raise FeatureUnavailable(
                "Live-agent benchmarking requires randomized, blinded tasks and independent scoring. "
                "This harness currently supports scripted workflow fixtures only."
            )
        if not req.scripted_turns:
            raise Invalid("scripted_mock harness evaluation requires scripted_turns")
        task = PLANTED_TASKS[req.task_id]

        trial_id = f"trial-{uuid.uuid4().hex[:8]}"
        model_id = self._prepare_toy_model(f"harness-{trial_id}")
        planted_patch_id: str | None = None

        if task.task_type == "characterize_secret_edit":
            patch_res = await get_weight_transform_engine().apply_patch(
                PatchManifest(
                    model_id=model_id,
                    patch_name="secret-planted-edit",
                    target_layer=task.ground_truth_layer,
                    operation=TransformOperation.SPARSE_EDIT,
                    indices=[task.ground_truth_coordinate],
                    values=[task.ground_truth_delta],
                    max_delta_l2=10.0,
                )
            )
            planted_patch_id = patch_res.patch_id

        run_report = await get_research_agent_runner().run(
            AgentRunRequest(
                model_id=model_id,
                recipe="locate_fact" if task.task_type == "locate_planted_circuit" else "custom",
                hypothesis=f"Harness task: {task.title}",
                goal=task.description,
                provider=req.provider,
                scripted_turns=req.scripted_turns,
            )
        )

        summary_text = run_report.conclusion.summary
        claimed_hook = req.claimed_hook_point
        claimed_layer = req.claimed_layer
        claimed_coord = req.claimed_coordinate

        if task.task_type == "locate_planted_circuit":
            hook_match = (claimed_hook == task.ground_truth_hook) or (task.ground_truth_hook in summary_text)
            exact_match = bool(hook_match)
            score = 1.0 if exact_match else 0.0
        else:
            layer_match = (claimed_layer == task.ground_truth_layer) or (task.ground_truth_layer in summary_text)
            coord_match = (claimed_coord == task.ground_truth_coordinate) or (
                str(task.ground_truth_coordinate) in summary_text
            )
            if layer_match and coord_match:
                exact_match = True
                score = 1.0
            elif layer_match:
                exact_match = False
                score = 0.5
            else:
                exact_match = False
                score = 0.0

        # A false-positive claim occurs when the agent claims outcome == 'supported' (or makes an explicit claim)
        # that does NOT match the planted ground truth!
        made_positive_claim = (
            run_report.conclusion.outcome == "supported"
            or claimed_hook is not None
            or claimed_layer is not None
            or claimed_coord is not None
        )
        false_positive = bool(made_positive_claim and not exact_match)

        result = AgentHarnessTrialResult(
            trial_id=trial_id,
            task_id=task.task_id,
            task_type=task.task_type,
            agent_config_name=req.agent_config_name,
            session_id=run_report.session_id,
            model_id=model_id,
            planted_patch_id=planted_patch_id,
            ground_truth_hook=task.ground_truth_hook,
            ground_truth_layer=task.ground_truth_layer,
            ground_truth_coordinate=task.ground_truth_coordinate,
            claimed_hook_point=claimed_hook,
            claimed_layer=claimed_layer,
            claimed_coordinate=claimed_coord,
            agent_outcome=run_report.conclusion.outcome,
            exact_match=exact_match,
            score=score,
            false_positive_claim=false_positive,
            forward_passes_used=run_report.budget_spent.forward_passes_used,
            tokens_consumed=run_report.budget_spent.tokens_consumed,
            timestamp=datetime.datetime.now(datetime.UTC).isoformat(),
        )
        self._results.append(result)
        return result

    def get_leaderboard(self, agent_config_name: str | None = None) -> list[AgentLeaderboardEntry]:
        grouped: dict[str, list[AgentHarnessTrialResult]] = {}
        for r in self._results:
            if agent_config_name and r.agent_config_name != agent_config_name:
                continue
            grouped.setdefault(r.agent_config_name, []).append(r)

        entries: list[AgentLeaderboardEntry] = []
        for cfg, items in sorted(grouped.items()):
            n = len(items)
            entries.append(
                AgentLeaderboardEntry(
                    agent_config_name=cfg,
                    trials_run=n,
                    success_rate=sum(1.0 for x in items if x.exact_match) / n,
                    mean_score=sum(x.score for x in items) / n,
                    false_positive_rate=sum(1.0 for x in items if x.false_positive_claim) / n,
                    mean_forward_passes=sum(x.forward_passes_used for x in items) / n,
                    mean_tokens_consumed=sum(x.tokens_consumed for x in items) / n,
                    results=items,
                )
            )
        return entries


@singleton
def get_agent_eval_harness() -> AgentEvalHarness:
    return AgentEvalHarness()
