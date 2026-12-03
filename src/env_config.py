"""DocMind AI — shared local environment loader.

CLI scripts (evaluation, semantic index build, hybrid search, Qdrant upload)
previously relied on the caller exporting GEMINI/QDRANT variables in the shell.
The Streamlit app loaded ``.env`` but the command-line tools did not, so live
evaluation silently reported "GEMINI_API_KEY not configured in shell".

This module is the single place that reads ``.env`` so the app and every CLI
entry point behave the same way. It uses the standard library only.
"""

import os
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_FILE = ROOT / ".env"


def parse_env_file(path=None):
    """Return the KEY=VALUE pairs from a .env file (never raises).

    Supports blank lines, ``#`` comments, optional ``export`` prefixes, and
    single- or double-quoted values. The last value for a key wins.
    """
    env_path = Path(path) if path is not None else DEFAULT_ENV_FILE
    pairs = {}

    if not env_path.exists():
        return pairs

    try:
        text = env_path.read_text(encoding="utf-8")
    except OSError:
        return pairs

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):].strip()
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            pairs[key] = value

    return pairs


def running_under_test():
    """True when unittest/pytest is running, so imports never load real keys."""
    import sys

    return "unittest" in sys.modules or "pytest" in sys.modules


def load_local_env(path=None, override=False):
    """Populate ``os.environ`` from a .env file and return the loaded keys.

    Existing environment variables win unless ``override`` is true, so a value
    exported in the shell (or injected by tests) is never clobbered.
    """
    pairs = parse_env_file(path)
    loaded = []

    for key, value in pairs.items():
        if override or not os.getenv(key):
            os.environ[key] = value
            loaded.append(key)

    return loaded
