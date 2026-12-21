"""Shared setup of the tests: the modules of ELENA are imported from ``src`` as in the README and the notebooks.

Run from the repository root with ``python -m pytest tests``.  ``pytest`` is the only requirement beyond those of
ELENA; the tests of the model and of the temperature scan are skipped when ``cosmoTransitions`` is not installed.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "src"))
