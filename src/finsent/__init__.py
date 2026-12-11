"""Label-efficient sentiment measurement on financial social media.

Subpackages and modules, in pipeline order:

* :mod:`finsent.data` -- raw export -> leakage-safe post table, splits, label budgets;
* :mod:`finsent.teachers` -- zero-shot teacher scores and the label-free weak target;
* :mod:`finsent.models` / :mod:`finsent.training` -- FinBERT + metadata autoencoder, training loop;
* :mod:`finsent.protocol` -- the experiments and their report (``docs/experimental_setup.md``);
* :mod:`finsent.stats` -- AUC, clustered bootstrap, Holm correction, equivalence tests.

The command-line entry point is :mod:`finsent.cli` (``finsent --help``).
"""

__version__ = "1.0.0"
