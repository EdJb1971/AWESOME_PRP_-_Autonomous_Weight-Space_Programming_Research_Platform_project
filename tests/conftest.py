"""Shared test harness.

Every test runs against its own data directory and SQLite file, with all service
singletons rebuilt, so tests are order-independent and re-runnable. Settings are
injected as environment variables, which take precedence over any developer ``.env``.
"""

import json
import os
import platform
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

# Never let Hugging Face libraries reach the network from tests.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import pytest
import torch

from weightforge.core.singletons import reset_singletons

REPO_ROOT = Path(__file__).resolve().parents[1]
EMPIRICAL_REPORT_DIR = REPO_ROOT / "reports" / "empirical"


@pytest.fixture(scope="session", autouse=True)
def deterministic_cpu_threads():
    """Tiny CPU mechanics avoid oversubscription; empirical tests may explicitly choose another count."""
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture(autouse=True)
def isolated_backend(tmp_path, monkeypatch):
    data_dir = tmp_path / "wf-data"
    monkeypatch.setenv("WEIGHTFORGE_DATA_DIR", str(data_dir))
    monkeypatch.setenv("WEIGHTFORGE_DATABASE_URL", f"sqlite+aiosqlite:///{(data_dir / 'test.db').as_posix()}")
    monkeypatch.setenv("WEIGHTFORGE_ALLOWED_MODEL_DIRS", json.dumps([str(tmp_path)]))
    monkeypatch.setenv("WEIGHTFORGE_AUTH_TOKEN", "test-only-token-00000000000000000000000000000000")
    monkeypatch.setenv("WEIGHTFORGE_DEVICE", "cpu")
    previous_deterministic = torch.are_deterministic_algorithms_enabled()
    previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    reset_singletons()
    yield data_dir
    torch.use_deterministic_algorithms(previous_deterministic, warn_only=previous_warn_only)
    reset_singletons()


@dataclass
class TinyModel:
    path: Path
    num_parameters: int


@pytest.fixture
def tiny_gpt2(tmp_path) -> TinyModel:
    """A seeded 2-layer GPT-2 built from a local config (no downloads), saved as safetensors."""
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(0)
    config = GPT2Config(
        n_layer=2, n_head=2, n_embd=64, n_positions=64, vocab_size=128, bos_token_id=1, eos_token_id=2, pad_token_id=0
    )
    model = GPT2LMHeadModel(config).eval()
    out = tmp_path / "tiny-gpt2"
    model.save_pretrained(out)
    from tests.fixtures.toy_models import save_tokenizer

    save_tokenizer(out)
    return TinyModel(path=out, num_parameters=sum(p.numel() for p in model.parameters()))


@pytest.fixture
def empirical_report(request):
    """T2 tests record measurements here instead of asserting hard thresholds."""

    def write(measurements: dict, *, tolerance_band: dict | None = None, seeds: list | None = None) -> Path:
        EMPIRICAL_REPORT_DIR.mkdir(parents=True, exist_ok=True)
        name = re.sub(r"[^A-Za-z0-9_.-]+", "_", request.node.nodeid)
        report = {
            "schema_version": 1,
            "test": request.node.nodeid,
            "measurements": measurements,
            "tolerance_band": tolerance_band,
            "seeds": seeds,
            "environment": {
                "code_version": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True).strip(),
                "dirty_worktree": bool(
                    subprocess.check_output(
                        ["git", "status", "--porcelain", "--untracked-files=normal"], cwd=REPO_ROOT, text=True
                    ).strip()
                ),
                "python": platform.python_version(),
                "platform": platform.platform(),
                "torch": torch.__version__,
                "cuda_available": torch.cuda.is_available(),
            },
        }
        path = EMPIRICAL_REPORT_DIR / f"{name}.json"
        path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return path

    return write
