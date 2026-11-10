"""Per-run reproducibility manifest (#17). Every run_protocol_* script should
call write_manifest() once, after loading its model/client, so a results
directory is self-describing: which commit, OS, package versions, device,
and model revision actually produced the CSVs sitting next to it. Answers
referee comment #15 ("was the identifier constant across runs?") by
construction instead of by inspecting source history.
"""
import json
import platform
import subprocess
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parent, text=True
        ).strip()
    except Exception:
        return "unknown"


def _pkg_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "not installed"


def write_manifest(results_dir: Path, *, backend: str, model_repo: str, model_revision: str,
                    device: str, seed: int, packages: list[str], extra: dict | None = None) -> Path:
    """Write results_dir/manifest.json. Call once per run_all(), after the
    model is loaded (so `device` reflects what was actually used, not just
    what was requested)."""
    manifest = {
        "git_sha": _git_sha(),
        "backend": backend,
        "os": platform.system(),
        "os_release": platform.release(),
        "arch": platform.machine(),
        "python_version": platform.python_version(),
        "packages": {name: _pkg_version(name) for name in packages},
        "model_repo": model_repo,
        "model_revision": model_revision,
        "device": device,
        "seed": seed,
    }
    if extra:
        manifest.update(extra)

    path = results_dir / "manifest.json"
    path.write_text(json.dumps(manifest, indent=2, sort_keys=False) + "\n")
    return path
