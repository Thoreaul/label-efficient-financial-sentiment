"""Synthetic posts with the same *layout* as the real export (generic column names).

Used by the tests and for smoke runs of the whole pipeline before touching the private data.
Stance depends on both the text (sentiment words) and one metadata field, so both branches of the
model have something to learn.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

POS_WORDS = "bullish long calls moon breakout buy beat upgrade rally".split()
NEG_WORDS = "bearish short puts crash dump sell miss downgrade selloff".split()
NEUTRAL_WORDS = "stock market price today earnings volume chart watch news week".split()

SYNTHETIC_DATA_CONFIG = {
    "text_col": "full_body",
    "label": {"prefix": "stance", "positive": "Bullish", "negative": "Bearish"},
    "features": {
        "dense": ["num_a", "num_b", "num_c"],
        "multi_hot": ["flag_one", "flag_two", "flag_three"],
        "categorical": ["ticker", "level", "style"],
    },
    "exclude_prefixes": [],
    "splits": {"val": 0.15, "test": 0.25},
}


def make_synthetic_posts(n: int = 600, n_tickers: int = 40, label_rate: float = 0.5, seed: int = 0) -> pd.DataFrame:
    """``n`` posts; a fraction ``label_rate`` carries a self-reported stance."""
    rng = np.random.default_rng(seed)
    level = rng.choice(["Novice", "Pro", "nan"], size=n, p=[0.4, 0.4, 0.2])
    latent = rng.normal(size=n) + np.where(level == "Pro", 0.8, np.where(level == "Novice", -0.4, 0.0))
    bull = latent > 0.2
    texts = []
    for i in range(n):
        k = int(rng.integers(4, 14))
        words = list(rng.choice(NEUTRAL_WORDS, size=k))
        lex = POS_WORDS if bull[i] else NEG_WORDS
        if rng.random() < 0.7:  # 30% of posts carry no lexical cue
            words[int(rng.integers(0, k))] = str(rng.choice(lex))
        text = f"${'T%02d' % rng.integers(0, n_tickers)} " + " ".join(words)  # noqa: UP031
        texts.append(text + (" nan" if i % 5 == 0 else ""))
    df = pd.DataFrame(
        {
            "num_a": rng.normal(size=n) * 30 + 100,
            "num_b": rng.exponential(5, size=n),
            "num_c": latent + rng.normal(scale=2.0, size=n),
        }
    )
    for j, c in enumerate(["flag_one", "flag_two", "flag_three"]):
        df[c] = (rng.random(n) < 0.2 + 0.2 * j).astype(np.float32)
    tick = rng.integers(0, n_tickers, size=n)
    for t in range(n_tickers):
        df[f"ticker_T{t:02d}"] = (tick == t).astype(np.float32)
    for v in ["Novice", "Pro", "nan"]:
        df[f"level_{v}"] = (level == v).astype(np.float32)
    style = rng.choice(["Value", "Growth", "Technical", "none"], size=n)
    for v in ["Value", "Growth", "Technical"]:
        df[f"style_{v}"] = (style == v).astype(np.float32)  # "none": no active column = missing
    labeled = rng.random(n) < label_rate
    df["stance_Bullish"] = (labeled & bull).astype(np.float32)
    df["stance_Bearish"] = (labeled & ~bull).astype(np.float32)
    df["stance_nan"] = (~labeled).astype(np.float32)
    df["full_body"] = texts
    df["unused_col"] = 0.0
    return df
