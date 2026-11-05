"""Unified experiment service layer (Slice 4.1): REST routes and agent tools share one execution path."""

from weightforge.services.experiment_service import (
    ExperimentContext,
    ExperimentService,
    get_experiment_service,
    scratch_session_id,
)
from weightforge.services.experiment_spec import (
    CandidateMethodSpec,
    CandidatePatchSpec,
    ExperimentConstraintsSpec,
    ExperimentSpec,
    ExperimentSpecExecutionReport,
    ExperimentSpecRunner,
    MatrixTrialCell,
    ModelTargetSpec,
    get_experiment_spec_runner,
)

__all__ = [
    "CandidateMethodSpec",
    "CandidatePatchSpec",
    "ExperimentConstraintsSpec",
    "ExperimentContext",
    "ExperimentService",
    "ExperimentSpec",
    "ExperimentSpecExecutionReport",
    "ExperimentSpecRunner",
    "MatrixTrialCell",
    "ModelTargetSpec",
    "get_experiment_service",
    "get_experiment_spec_runner",
    "scratch_session_id",
]
