import json

import numpy as np
import pandas as pd
import pytest

from finsent.ner import build_lexicon, fuzzy_filter, match_lexicon, normalize_term
from finsent.topics import tokenize_for_lda


def test_tokenizer_drops_urls_tickers_and_stopwords():
    toks = tokenize_for_lda(pd.Series(["$AAPL earnings beat! see https://x.com/a and www.y.com #stocks the"]))
    assert toks == [["earnings", "beat"]]


def test_lexicon_build_and_trie_matching(tmp_path):
    fibo = [{"definition": {"term": "preferred share", "alt_labels": ["pref stock"]}},
            {"definition": {"term": "blue sky law", "alt_labels": []}}]
    (tmp_path / "fibo.json").write_text(json.dumps(fibo))
    pd.DataFrame({"term": ["AcceptorConfiguration", "BlueSkyLaw", None]}).to_csv(tmp_path / "d.csv", index=False)
    lex = build_lexicon([tmp_path / "fibo.json"], [tmp_path / "d.csv"])
    assert lex == ["acceptor configuration", "blue sky law", "pref stock", "preferred share"]
    assert normalize_term("MiFIDRegulatedSecurity") == "mi fid regulated security"
    assert normalize_term("BondCoupon") == "bond coupon"
    m = match_lexicon(["Buying the Preferred Share; blue sky law applies", "nothing here"], lex)
    assert sorted(m[0]) == ["blue sky law", "preferred share"] and m[1] == []


def test_fuzzy_filter_tolerates_typos():
    texts = ["Long $AAPL into earnings", "aple is cheap", "GoPro hero launch", "random chatter"]
    mask = fuzzy_filter(texts, ["apple", "aapl"], threshold=80)
    assert mask.tolist() == [True, True, False, False]


def test_lda_runs():
    pytest.importorskip("gensim")
    from finsent.topics import fit_lda, lda_topic_table

    rng = np.random.default_rng(0)
    a, b = ["earnings revenue profit margin guidance"], ["options calls puts strike expiry"]
    docs = [" ".join(rng.choice((a if i % 2 else b)[0].split(), 8)) for i in range(200)]
    lda, _, coh = fit_lda(tokenize_for_lda(pd.Series(docs)), num_topics=2, passes=5, no_below=1, workers=1)
    assert lda_topic_table(lda, 5).shape == (10, 4) and np.isfinite(coh)
