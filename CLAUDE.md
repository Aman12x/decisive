# CLAUDE.md

The full design document — the verdict rules, the three moments, the build
order, the firewalls, and the naming rationale — lives at
[`docs/design.md`](docs/design.md). Read it before adding methods or changing
verdict behavior.

Quick invariants (details in the design doc):

- **§3.1 inversion**: statistical significance never overrides a design
  failure. A blocking assumption failure caps trust at `unreliable`.
- **Firewalls (§5, CI-enforced)**: the causal router must not import
  descriptive clustering; HTE hard-depends on multiplicity correction.
- Every estimator lands with its ground-truth DGP and a Monte-Carlo test.
- Run `pytest` before committing; the gallery (`tests/test_gallery.py`)
  executes every notebook cell.
