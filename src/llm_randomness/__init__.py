"""llm_randomness: replication code for the LLM randomness paper.

Importing the package loads environment variables from `.env` in the repository root
(see `.env.example`). Variables already set in the shell take precedence.
"""
import os
from pathlib import Path

ENV_FILE = Path(__file__).resolve().parents[2] / ".env"


def load_env(path: Path = ENV_FILE) -> None:
    """Set KEY=VALUE pairs from `path` that are not already in the environment.
    Blank lines, comments and a leading `export ` are ignored; surrounding quotes
    are stripped."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.removeprefix("export ").split("=", 1)
        key, value = key.strip(), value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        if key and value:
            os.environ.setdefault(key, value)


load_env()
