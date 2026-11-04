"""Create a known local model under the browser suite's isolated data directory."""

import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

from tests.fixtures.toy_models import analytic_gpt2, save_tokenizer


def main():
    path = Path(sys.argv[1]) / "models" / "browser-tiny"
    analytic_gpt2().save_pretrained(path)
    save_tokenizer(path, 16)
    save_file(
        {"U": torch.full((16, 1), 0.25), "V": torch.full((1, 8), 0.125)},
        Path(sys.argv[1]) / "browser-factors.safetensors",
    )


if __name__ == "__main__":
    main()
