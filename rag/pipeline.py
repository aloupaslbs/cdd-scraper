# This module is superseded by run.py at the project root.
# Use:   python run.py --company "Tesco PLC" --country gb
# run.py imports all agents directly (no subprocess) and exposes a run() function.

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from run import run, DEFAULT_QUESTIONS  # noqa: F401 — re-export for backwards compat
