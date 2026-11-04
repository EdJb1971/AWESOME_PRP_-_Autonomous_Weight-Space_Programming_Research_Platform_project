"""Create a known local model under the browser suite's isolated data directory."""

import sys
from pathlib import Path

from tests.fixtures.toy_models import analytic_gpt2, save_tokenizer


def main():
    path = Path(sys.argv[1]) / "models" / "browser-tiny"
    analytic_gpt2().save_pretrained(path)
    save_tokenizer(path, 16)


if __name__ == "__main__":
    main()
