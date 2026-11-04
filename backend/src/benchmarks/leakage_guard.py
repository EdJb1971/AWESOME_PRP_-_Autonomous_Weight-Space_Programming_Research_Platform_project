import datetime
from typing import Any, Dict, List, Optional
from sqlalchemy import select
from backend.src.orchestrator.db_models import (
    BenchmarkExposureRecord,
    async_session_factory,
    init_db,
)


class BenchmarkLeakageGuard:
    """Guards held-out validation and test evaluation sets against data contamination."""

    FORBIDDEN_KEYS = {
        "label",
        "labels",
        "ground_truth",
        "target",
        "targets",
        "expected",
        "expected_answer",
        "expected_test",
        "answer",
        "gold",
        "solution",
        "test_output",
    }

    def __init__(self):
        self._exposure_counts: Dict[str, int] = {}
        self._initialized = False

    async def ensure_db(self) -> None:
        if not self._initialized:
            await init_db()
            self._initialized = True

    async def track_and_increment_exposure(
        self, model_id: str, benchmark_suite: str, split: str
    ) -> int:
        key = f"{model_id}:{benchmark_suite}:{split}"
        await self.ensure_db()
        async with async_session_factory() as db:
            res = await db.execute(
                select(BenchmarkExposureRecord).where(
                    BenchmarkExposureRecord.model_id == model_id,
                    BenchmarkExposureRecord.benchmark_suite == benchmark_suite,
                    BenchmarkExposureRecord.split == split,
                )
            )
            record = res.scalar_one_or_none()
            if record is None:
                record = BenchmarkExposureRecord(
                    model_id=model_id,
                    benchmark_suite=benchmark_suite,
                    split=split,
                    exposure_count=1,
                    last_accessed=datetime.datetime.now(datetime.timezone.utc),
                )
                db.add(record)
                count = 1
            else:
                record.exposure_count += 1
                record.last_accessed = datetime.datetime.now(datetime.timezone.utc)
                count = record.exposure_count
            await db.commit()
            self._exposure_counts[key] = count
            return count

    def is_forbidden_key(self, key: str) -> bool:
        k_lower = key.lower()
        if k_lower in ("target_layer", "target_layers"):
            return False
        return any(token in k_lower for token in self.FORBIDDEN_KEYS)

    def sanitize_agent_payload(self, data: Any) -> Any:
        """Recursively strips ground-truth labels and answers from payloads destined for agents."""
        if isinstance(data, dict):
            cleaned = {}
            for k, v in data.items():
                if self.is_forbidden_key(k):
                    continue
                cleaned[k] = self.sanitize_agent_payload(v)
            return cleaned
        elif isinstance(data, list):
            return [self.sanitize_agent_payload(item) for item in data]
        return data


_default_guard: Optional[BenchmarkLeakageGuard] = None


def get_leakage_guard() -> BenchmarkLeakageGuard:
    global _default_guard
    if _default_guard is None:
        _default_guard = BenchmarkLeakageGuard()
    return _default_guard
