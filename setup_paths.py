"""Project root and path helpers.

Scripts in subpackages should add the repo root to sys.path, then import this module:

    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[N]))  # N=1 or 2
    import setup_paths

Optional: set TRANSFORMER_TIMEEMOTION_ROOT to point at a clone outside the default location.
"""
import os
import sys
from pathlib import Path

_env_root = os.environ.get("TRANSFORMER_TIMEEMOTION_ROOT")
PROJECT_ROOT = Path(_env_root).resolve() if _env_root else Path(__file__).resolve().parent

module_path = str(PROJECT_ROOT)
hmm_path = str(PROJECT_ROOT / "HMM")
class_path = str(PROJECT_ROOT / "classification")

REPO_ROOT = PROJECT_ROOT

os.chdir(module_path)

if module_path not in sys.path:
    sys.path.insert(0, module_path)

for sub in ("classification", "HMM"):
    _sub = os.path.join(module_path, sub)
    if _sub not in sys.path:
        sys.path.append(_sub)


def project_path(*parts: str) -> str:
    """Absolute path under the repository root."""
    return str(PROJECT_ROOT.joinpath(*parts))


def ensure_dir(*parts: str) -> str:
    """Create a directory under the repo root if missing; return its path."""
    path = PROJECT_ROOT.joinpath(*parts)
    path.mkdir(parents=True, exist_ok=True)
    return str(path)


PLOTS_EVOLUTION = project_path("classification_eval", "plots", "evolution")
RESULTS_DIR = project_path("classification_eval", "results")
