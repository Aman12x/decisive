"""The two structural firewalls (docs/design.md §5) — enforced in CI, not convention."""

import ast
import importlib
from pathlib import Path

import decisive


def _imported_modules(module_file: Path) -> set[str]:
    """Collect the dotted module names referenced by import statements."""
    tree = ast.parse(module_file.read_text())
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                names.add(a.name)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            names.add(mod)
            for a in node.names:
                names.add(f"{mod}.{a.name}")
    return names


def test_router_does_not_import_descriptive_clustering():
    """Firewall 5.1: the causal router cannot reach descriptive clustering."""
    analyze_mod = importlib.import_module("decisive.analyze")
    analyze_file = Path(analyze_mod.__file__)
    names = _imported_modules(analyze_file)
    assert not any("descriptive" in n for n in names), (
        "analyze.py imports descriptive clustering — firewall §5.1 violated"
    )


def test_descriptive_clustering_cannot_be_reached_from_router_at_runtime():
    """Even transitively, importing the router must not pull in descriptive."""
    import sys

    for mod in list(sys.modules):
        if "segmentation.descriptive" in mod:
            del sys.modules[mod]
    analyze_mod = importlib.import_module("decisive.analyze")
    importlib.reload(analyze_mod)
    assert "decisive.segmentation.descriptive" not in sys.modules


def test_hte_hard_depends_on_multiplicity():
    """Firewall 5.2: HTE cannot exist without multiplicity correction wired."""
    hte = importlib.import_module("decisive.segmentation.hte")
    names = _imported_modules(Path(hte.__file__))
    assert any("multiplicity" in n for n in names), (
        "hte.py does not import inference.multiplicity — firewall §5.2 violated"
    )
    # the correction function is actually referenced, not just imported
    assert hasattr(hte, "_REQUIRED_CORRECTION")
