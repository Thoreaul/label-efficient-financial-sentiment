"""Data: schema of the raw export, preparation, splits and label budgets.

* :mod:`~finsent.data.schema` -- what is text, label and metadata; prepared feature description;
* :mod:`~finsent.data.prepare` -- streaming conversion of the wide CSV into a compact post table;
* :mod:`~finsent.data.splits` -- text-hash and author-disjoint splits, author keys, label budgets;
* :mod:`~finsent.data.loading` -- prepared posts + teacher scores, cached tokenization;
* :mod:`~finsent.data.synthetic` -- synthetic posts with the real export's layout (tests, smoke runs).
"""

from .schema import UNLABELED, DataSpec, FeatureInfo, cat_col

__all__ = ["UNLABELED", "DataSpec", "FeatureInfo", "cat_col"]
