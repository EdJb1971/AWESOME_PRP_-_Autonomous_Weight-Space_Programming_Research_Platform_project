"""Benchmark capability boundary; real dataset evaluation ships in Phase 3."""

from typing import Literal, NoReturn

from pydantic import BaseModel, Field

from weightforge.core.errors import NotImplemented as FeatureUnavailable
from weightforge.core.singletons import singleton


class BenchmarkRunRequest(BaseModel):
    model_id: str = Field(..., description="Target model identifier")
    patch_id: str = Field(..., description="Patch identifier")
    benchmark_suite: str = Field(..., description="Requested benchmark suite (not implemented)")
    split: Literal["val", "test"]


class BenchmarkRunner:
    async def evaluate_candidate(self, req: BenchmarkRunRequest) -> NoReturn:
        raise FeatureUnavailable("Benchmarks are unavailable: real datasets, evaluation and controls ship in Phase 3.")


@singleton
def get_benchmark_runner() -> BenchmarkRunner:
    return BenchmarkRunner()
