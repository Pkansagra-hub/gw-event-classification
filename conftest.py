"""Pytest configuration.

Tests may be executed from the workspace root (one level above this repo folder),
so we ensure the repository root is on `sys.path` for imports like `import src`.
"""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
