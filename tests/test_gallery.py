"""The notebook gallery must actually run (ROADMAP M1.3).

We exec every code cell of every gallery notebook headless (Agg backend, IPython
magics stripped) in a shared namespace. This is the cheap rot-guard: if an API
the gallery teaches changes, the gallery — the distribution engine — fails CI
instead of shipping broken lessons.
"""

import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

_ROOT = Path(__file__).resolve().parents[1]
_BUILDER = _ROOT / "notebooks" / "build_gallery.py"


def _load_builder():
    spec = importlib.util.spec_from_file_location("build_gallery", _BUILDER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_GALLERY = _load_builder()


def _strip_magics(src: str) -> str:
    return "\n".join(
        line for line in src.splitlines() if not line.lstrip().startswith("%")
    )


@pytest.mark.parametrize(
    "spec", _GALLERY.NOTEBOOKS, ids=[s["filename"] for s in _GALLERY.NOTEBOOKS]
)
def test_gallery_notebook_code_runs(spec):
    ns: dict = {}
    try:
        for cell in spec["cells"]:
            if cell["type"] != "code":
                continue
            code = _strip_magics(cell["src"])
            exec(compile(code, spec["filename"], "exec"), ns)
    finally:
        plt.close("all")
