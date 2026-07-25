# The `decisive` gallery

Copy-runnable lessons. Each one sets a **known true effect**, then shows the
library recovering it — or refusing to — so the reasoning is visible, not
asserted. Open any notebook, or run everything with the recovered figures:

```bash
pip install -e ".[dev,plot]"
python notebooks/build_gallery.py        # re-executes and embeds the figures
```

The notebook content lives in `build_gallery.py` (the maintainable source);
`tests/test_gallery.py` runs every code cell so the gallery can't silently rot.

| # | Lesson | What you'll see |
|---|--------|-----------------|
| **01** | [The teaching loop](01_the_teaching_loop.ipynb) | Same true effect, one assumption flipped — the verdict goes STRONG→Ship, then UNRELIABLE. Significance can't launder a broken design. |
| **02** | [Why cluster-robust SEs matter](02_cluster_robust_ses.ipynb) | Measured CI coverage: classical SEs undercover under serial correlation; cluster-robust + t(G−1) restores ~95%. |
| **03** | [Honest pre-trends](03_honest_pretrends.ipynb) | A pre-trend test with a fine p-value that the library still **refuses** — because it was too underpowered to clear the assumption. |
| **04** | [Known truth across the catalog](04_ground_truth_catalog.ipynb) | Selection bias (naive vs adjusted vs unobserved), RDD (the jump + manipulation), ITS (level shift + curvature trap). |
| **05** | [Moment A — make a holdout cheap](05_moment_a_holdout.ipynb) | Put a number on the holdout: hold out 5%, run ~N days, detect a lift this size. Prevention, not salvage. |
| **06** | [The router — DiD vs ITS](06_its_vs_did_routing.ipynb) | Same true effect, two data shapes: a panel earns STRONG, a single series caps at MODERATE. You describe the data; the router picks the method. |
| **07** | [Synthetic control](07_synthetic_control.ipynb) | One treated unit, a donor pool. The iconic gap-spaghetti placebo test; a bad pre-fit routes to UNRELIABLE. |
| **08** | [HonestDiD](08_honest_did.ipynb) | From a binary pre-trends test to a breakdown value: how many times the pre-trend the post-period could bend before the effect dies. |
| **09** | [Staggered adoption](09_staggered_adoption.ipynb) | Different adoption times break naive DiD (Goodman-Bacon). Callaway-Sant'Anna recovers the true ATT; the router picks it automatically. |
| **10** | [Ship or don't](10_ship_or_dont.ipynb) | Decide on the dollar cost of being wrong, not a p-value: breakeven, expected value, downside — still gated on trust. |

Start with **01** — it's the whole thesis in two figures.
