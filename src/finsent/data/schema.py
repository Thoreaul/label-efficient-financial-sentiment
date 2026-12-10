"""Schema of the raw export and of the prepared metadata.

The raw export has one row per post: a text column plus thousands of metadata columns, most of
them one-hot encodings ``<field>_<value>`` of a handful of categorical fields. One of those one-hot
groups is the poster's own self-reported stance (bullish / bearish / none). That group is the
*label*: preparation splits it off, and :meth:`DataSpec.check_no_leakage` refuses any config that
lists it among the features.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

UNLABELED = -1  # stance of posts without a self-reported tag


def cat_col(f: str) -> str:
    """Column of the prepared table holding the integer index of categorical field ``f``."""
    return f"cat__{f}"


@dataclass
class DataSpec:
    """Which raw columns are text, label and features (the ``data`` section of the config)."""

    text_col: str
    label_prefix: str
    label_positive: str
    label_negative: str
    dense: list[str]
    multi_hot: list[str]
    categorical: list[str]  # one-hot groups ``<field>_<value>``
    exclude_prefixes: list[str] = field(default_factory=list)

    @classmethod
    def from_config(cls, cfg: dict) -> DataSpec:
        d = cfg["data"]
        spec = cls(
            text_col=d.get("text_col", "full_body"),
            label_prefix=d["label"]["prefix"],
            label_positive=d["label"]["positive"],
            label_negative=d["label"]["negative"],
            dense=list(d["features"].get("dense") or []),
            multi_hot=list(d["features"].get("multi_hot") or []),
            categorical=list(d["features"].get("categorical") or []),
            exclude_prefixes=list(d.get("exclude_prefixes") or []),
        )
        spec.check_no_leakage()
        return spec

    def check_no_leakage(self) -> None:
        """The label group must not appear among the features under any name."""
        lp = self.label_prefix + "_"
        bad = [c for c in self.dense + self.multi_hot if c.startswith(lp) or c == self.label_prefix]
        bad += [f for f in self.categorical if f == self.label_prefix]
        if bad:
            raise ValueError(f"Label columns listed as features: {bad}")


@dataclass
class FeatureInfo:
    """What the model needs to know about the prepared metadata."""

    dense: list[str]
    multi_hot: list[str]
    categorical: list[str]
    cardinalities: list[int]  # per categorical field, incl. index 0 = missing
    dense_mean: list[float] = field(default_factory=list)
    dense_std: list[float] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> FeatureInfo:
        return cls(**d)
