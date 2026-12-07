"""Tier-1 protocol: unit tests of the pieces the conclusions rest on, plus an end-to-end run."""

import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from finsent.data import UNLABELED
from finsent.evaluate import (auc_score, clustered_comparison, holm, verdict, weighted_auc_rows)
from finsent.synthetic import make_synthetic_posts
from finsent.tier1 import ALL, budget_indices, hybrid_key, make_spec, spec_id, stage_a_specs, weak_seed

ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- #
# Label budgets
# --------------------------------------------------------------------------- #
def _stance(n=2000, seed=0):
    rng = np.random.default_rng(seed)
    st = np.where(rng.random(n) < 0.3, UNLABELED, (rng.random(n) < 0.78).astype(int))
    return st, np.arange(n)


def test_budget_is_stratified_nested_and_disjoint():
    st, pool = _stance()
    rate = (st[pool][st[pool] != UNLABELED] == 1).mean()
    prev = set()
    for n in (100, 250, 500, ALL):
        tr, va = budget_indices(st, pool, n, seed=3)
        both = np.concatenate([tr, va])
        assert len(np.intersect1d(tr, va)) == 0
        assert (st[both] != UNLABELED).all()
        if n != ALL:
            assert len(both) == n
        assert abs((st[both] == 1).mean() - rate) < 0.02            # stratified
        assert abs(len(va) / len(both) - 0.2) < 0.02                 # 20 % validation inside the budget
        assert {0, 1} <= set(st[va])
        assert prev <= set(both)                                     # nested across budgets
        prev = set(both)
    tr2, _ = budget_indices(st, pool, 100, seed=4)
    assert set(tr2) != set(budget_indices(st, pool, 100, seed=3)[0])  # seeds draw different labels


def test_author_grouped_budget_keeps_authors_apart():
    rng = np.random.default_rng(1)
    st, pool = _stance(4000)
    cluster = rng.integers(0, 600, size=len(st))                 # ~6 posts per author
    lab = pool[st[pool] != UNLABELED]
    rate = (st[lab] == 1).mean()
    prev_tr, prev_va = set(), set()
    for n in (100, 250, 1000, ALL):
        tr, va = budget_indices(st, pool, n, seed=7, cluster=cluster)
        assert not set(cluster[tr]) & set(cluster[va])         # no author on both sides
        assert (st[np.concatenate([tr, va])] != UNLABELED).all()
        if n != ALL:
            assert len(tr) + len(va) == n and len(va) == round(0.2 * n)
            assert abs((st[tr] == 1).mean() - rate) < 0.03     # stratified
        assert {0, 1} <= set(st[va])
        assert prev_tr <= set(tr) and prev_va <= set(va)       # nested within a seed
        prev_tr, prev_va = set(tr), set(va)
    all_tr, all_va = budget_indices(st, pool, ALL, seed=7, cluster=cluster)
    assert abs(len(all_va) / (len(all_tr) + len(all_va)) - 0.2) < 0.02
    other = budget_indices(st, pool, ALL, seed=8, cluster=cluster)[1]
    assert set(other) != set(all_va)                             # seeds draw different val authors


def test_budget_larger_than_pool_fails():
    st, pool = _stance(200)
    with pytest.raises(ValueError):
        budget_indices(st, pool, 10_000, seed=0)


# --------------------------------------------------------------------------- #
# Author key
# --------------------------------------------------------------------------- #
def test_hybrid_key_splits_only_large_clusters():
    rng = np.random.default_rng(0)
    n = 1000
    df = pd.DataFrame({"prof": np.where(np.arange(n) < 600, 0, rng.integers(1, 200, n)),
                       "cnt": rng.integers(0, 50, n)})
    key, stats = hybrid_key(df, ["prof", "cnt"], dense=["cnt"], max_frac=0.02)
    big = df["prof"] == 0                                            # the "all missing" profile pattern
    assert key[big].nunique() > 1                                    # split further by the counts
    small = ~big
    assert key[small].nunique() == df.loc[small, "prof"].nunique()   # small clusters keep the coarse key
    assert stats["n_cons_clusters_split"] >= 1


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def test_weighted_auc_matches_replication_with_ties():
    rng = np.random.default_rng(1)
    y = (rng.random(300) < 0.7).astype(float)
    s = np.round(y + rng.normal(size=300), 1)                        # many ties
    w = rng.integers(0, 4, size=300).astype(float)
    rep = np.repeat(np.arange(300), w.astype(int))
    assert weighted_auc_rows(y, s, w[None])[0] == pytest.approx(auc_score(y[rep], s[rep]))
    assert weighted_auc_rows(y, s, np.ones((1, 300)))[0] == pytest.approx(auc_score(y, s))


def test_clustered_comparison_detects_and_bounds():
    rng = np.random.default_rng(2)
    n = 2000
    cl = rng.integers(0, 300, n)
    u = rng.normal(size=300)[cl]                                     # author-level signal
    y = (u + rng.normal(size=n) > 0.5).astype(float)
    good = {k: u + rng.normal(size=n) * 0.5 for k in range(5)}
    bad = {k: u + rng.normal(size=n) * 2.0 for k in range(5)}
    r = clustered_comparison(y, cl, good, bad, n_boot=400)
    assert r["diff_auc"] > 0 and r["ci95_low"] > 0 and r["paired_seeds"]
    same = clustered_comparison(y, cl, good, good, n_boot=200)
    assert same["diff_auc"] == 0 and same["ci95_low"] == 0 == same["ci95_high"]


def test_holm_and_verdicts():
    adj = holm([0.01, 0.04, 0.03, 0.2])
    np.testing.assert_allclose(adj, [0.04, 0.09, 0.09, 0.2])
    assert verdict(0.02, 0.01, (0.01, 0.03), 0.01) == "supported"
    assert verdict(-0.02, 0.01, (-0.03, -0.01), 0.01) == "contradicted"
    assert verdict(0.001, 0.5, (-0.004, 0.006), 0.01) == "not supported (equivalent)"
    assert verdict(0.001, 0.5, (-0.02, 0.02), 0.01) == "inconclusive"


# --------------------------------------------------------------------------- #
# Specs and seeds
# --------------------------------------------------------------------------- #
def _cfg():
    return yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())


def test_spec_ids_unique_and_text_specs_ignore_metadata_knobs():
    cfg = _cfg()
    ids = [spec_id(s) for f in ("sup_text", "sup_multimodal", "sup_multimodal_ss", "twostage_text",
                                "twostage_multimodal") for s in stage_a_specs(cfg, f)]
    assert len(ids) == len(set(ids))
    assert spec_id(make_spec(cfg, "sup_text", alpha=3.0)) == spec_id(make_spec(cfg, "sup_text"))
    assert "init-dapt" in spec_id(make_spec(cfg, "twostage_text", init="dapt"))


def test_weak_seed_mapping():
    cfg = _cfg()
    assert [weak_seed(cfg, s) for s in (0, 1, 10, 14)] == [0, 1, 10, 14]
    assert [weak_seed(cfg, s) for s in range(15, 20)] == [10, 11, 12, 13, 14]


# --------------------------------------------------------------------------- #
# End to end on synthetic data
# --------------------------------------------------------------------------- #
def _run(cfg, *args):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / args[0]), "--config", str(cfg), *args[1:]],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-8000:]
    return r.stdout + r.stderr


@pytest.mark.slow
def test_tier1_end_to_end(tmp_path, tiny_dirs):
    csv = tmp_path / "posts.csv"
    make_synthetic_posts(700, seed=5, label_rate=0.6).to_csv(csv, index=False)
    cfg = yaml.safe_load((ROOT / "configs" / "synthetic.yaml").read_text())
    cfg["extends"] = str(ROOT / "configs" / "default.yaml")
    cfg["paths"] = {"processed_dir": str(tmp_path / "proc"), "output_dir": str(tmp_path / "out"),
                    "results_dir": str(tmp_path / "results")}
    cfg["data"]["posts_csv"] = str(csv)
    cfg["labels"] = {"teacher_models": {"roberta": tiny_dirs["classifier"], "finbert": tiny_dirs["classifier"]},
                     "batch_size": 64, "max_length": 32}
    cfg["model"] = {"text_model": tiny_dirs["encoder"], "max_length": 32, "latent_dim": 8, "ae_hidden_dim": 16,
                    "head_hidden_dim": 8, "lora": {"r": 2, "alpha": 4}}
    cfg["train"] = {"num_workers": 0, "log_every": 0}
    cfg["tier1"] = {
        "split": {"by": "pseudo_user", "salt": "t"},     # key fields reused from data.split (private config)
        "budgets": [40, 80, "all"], "small_budget": 40, "many_seeds_budget": 40,
        "small_schedule": {"batch_size": 8, "max_steps": 6, "max_epochs": 2},
        "large_schedule": {"batch_size": 16, "epochs": 2, "patience": 1},
        "selection_seeds": [0], "final_seeds": [10], "final_seeds_small": [10, 11],
        "weak": {"epochs": 1, "batch_size": 32, "lr": {"lora": 1e-3, "full": 1e-4}},
        "dapt": {"mlm_prob": 0.15, "mlm_head_from": None},
        "stage_a": [["lora", 1e-3], ["full", 1e-4]],
        "stage_b_text": [[0.0, 0.1]], "stage_b_multimodal": [0.3],
        "controls_budget": 80, "extra_control_budgets": [40], "ablation_budget": 80,
        "ablations": [{"name": "alpha0", "alpha": 0.0}, {"name": "pretrain1", "pretrain": 1}],
        "oracle": [{"family": "sup_text", "budgets": [40, "all"]}],
        "self_training": {"taus": [0.9], "pool": 200}, "n_boot": 100,
        "confirmatory": [
            {"claim": "H1", "a": "twostage_text", "b": "sup_text", "budgets": [40, "all"]},
            {"claim": "H2", "a": "twostage_text", "b": "twostage_text@dapt", "budgets": [80]},
            {"claim": "H2", "a": "twostage_text", "b": "twostage_text@shuffled", "budgets": [80]},
            {"claim": "H5", "a": "sup_multimodal", "b": "sup_multimodal@alpha0", "budgets": [80]},
            {"claim": "H5", "a": "sup_multimodal_ss", "b": "sup_multimodal", "budgets": [40]},
            {"claim": "H6", "a": "best_system", "b": "best_baseline", "budgets": [40, "all"]}],
        "sensitivity": [{"a": "sup_text@oracle", "b": "sup_text", "budgets": [40]},
                        {"a": "twostage_text", "b": "twostage_text@shuffled", "budgets": [40]}],
    }
    # the earlier user-disjoint check's config: Tier 1 reuses its key fields but makes its own split
    cfg["data"]["split"] = {"by": "pseudo_user", "key": ["cat__level", "cat__style", "flag_one", "num_a"]}
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg))

    _run(p, "prepare_data.py")
    _run(p, "build_targets.py")
    _run(p, "tier1.py", "diagnose")
    for stage in ("baselines", "weak", "tune_a", "tune_b", "tune_budgets", "final", "controls", "ablations",
                  "oracle"):
        log = _run(p, "tier1.py", stage)
        assert "test AUC" not in log                       # nothing before the report looks at the test split
    # the report refuses while anything is missing: remove one run and check
    out = tmp_path / "out" / "tier1"
    victim = next((out / "runs").glob("sup_text__*/nall/seed10/metrics.json"))
    keep = victim.read_text()
    victim.unlink()
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "tier1.py"), "--config", str(p), "report"],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode != 0 and "missing" in r.stderr
    victim.write_text(keep)
    _run(p, "tier1.py", "report")

    res = tmp_path / "results" / "tier1"
    md = (res / "RESULTS_T1.md").read_text()
    assert "INCOMPLETE" not in md and "Confirmatory comparisons" in md
    conf = pd.read_csv(res / "confirmatory.csv")
    assert len(conf) == 8 and set(conf.verdict) <= {"supported", "contradicted", "not supported (equivalent)",
                                                     "inconclusive"}
    assert (conf.p_holm >= conf.p_value - 1e-12).all()
    summ = pd.read_csv(res / "summary.csv")
    assert {"sup_text", "twostage_multimodal", "self_training", "tfidf_teacher_lr", "meta_lgbm"} <= set(summ.system)
    # stage 2 re-initializes the head and loads stage-1 weights of the mapped seed
    import json
    m = json.loads(next((out / "runs").glob("twostage_text__*/n40/seed11/metrics.json")).read_text())
    assert m["stage1"]["weak_seed"] == 10 and m["stage1"]["tensors"] > 0
    assert m["train_config"]["early_stopping"] is False             # small budget: fixed schedule
    assert m["budget_val_by"] == "author"
    assert any((out / "runs").glob("twostage_text__*init-shuffled/n40/seed11/metrics.json"))  # exploratory controls
    sens = pd.read_csv(res / "sensitivity.csv")
    assert ((sens.b == "twostage_text@shuffled") & (sens.budget.astype(str) == "40")).any()
    big = json.loads(next((out / "runs").glob("sup_text__*/nall/seed10/metrics.json")).read_text())
    assert big["train_config"]["early_stopping"] is True
    ss = json.loads(next((out / "runs").glob("sup_multimodal_ss__*/n40/seed10/metrics.json")).read_text())
    assert ss["spec"]["ss"] is True
    assert (out / "weak" / "weak_text_dapt_lora" / "seed10" / "weights.pt").exists() or \
        (out / "weak" / "weak_text_dapt_full" / "seed10" / "weights.pt").exists()
    # only aggregates in the results directory
    for f in res.rglob("*"):
        assert f.suffix in {".md", ".csv", ".png", ".json", ""}
    # rerunning a stage does nothing
    assert "0 to do" in _run(p, "tier1.py", "final")

    # replication on the text-hash split, reusing the primary selections
    rep = yaml.safe_load(p.read_text())
    rep["paths"] = {**rep["paths"], "output_dir": str(tmp_path / "out_text"), "results_dir": str(tmp_path / "res_text")}
    rep["tier1"].update({"split": {"by": "text"}, "budgets": [40, "all"], "replicate": True,
                         "selection_dir": str(out / "selection"), "controls": [], "ablations": [], "oracle": [],
                         "sensitivity": [],
                         "confirmatory": [{"claim": "H1", "a": "twostage_text", "b": "sup_text", "budgets": [40, "all"]}]})
    q = tmp_path / "rep.yaml"
    q.write_text(yaml.safe_dump(rep))
    for stage in ("baselines", "final", "report"):
        _run(q, "tier1.py", stage)
    rmd = (tmp_path / "res_text" / "tier1" / "RESULTS_T1.md").read_text()
    assert "Split: text" in rmd and "INCOMPLETE" not in rmd
    rs = pd.read_csv(tmp_path / "res_text" / "tier1" / "summary.csv")
    assert "user_prior" in set(rs.system)                         # only on the text split
    assert not (tmp_path / "out_text" / "tier1" / "selection").exists()   # never re-selects
    # primary and replication use different test posts
    ps = json.loads((res / "manifest.json").read_text())["split"]
    rsplit = json.loads((tmp_path / "res_text" / "tier1" / "manifest.json").read_text())["split"]
    assert ps["by"] == "pseudo_user" and rsplit["by"] == "text"


def test_tiny_tokenizer_knows_its_words(tiny_dirs):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(tiny_dirs["encoder"])
    assert tok.unk_token not in tok.tokenize("bullish stock crash")


@pytest.mark.slow
def test_text_branch_learns_lexical_cues(tmp_path, tiny_dirs):
    """The supervised text model must beat chance clearly on synthetic posts whose stance is
    carried by sentiment words -- guards against silent input bugs (e.g. all-[UNK] tokens)."""
    import torch

    from finsent.data import FeatureInfo, cat_col
    from finsent.models import SentimentModel
    from finsent.train import PostArrays, TrainConfig, fit, predict
    from transformers import AutoTokenizer

    df = make_synthetic_posts(800, seed=9, label_rate=1.0)
    df["stance"] = df["stance_Bullish"].astype(int)
    df["post_id"] = range(len(df))
    tok = AutoTokenizer.from_pretrained(tiny_dirs["encoder"])
    ids = tok(df["full_body"].tolist(), truncation=True, max_length=32)["input_ids"]
    info = FeatureInfo([], [], [], [], [], [])
    arrays = PostArrays.build(df, info, ids)
    torch.manual_seed(0)
    model = SentimentModel(info, text_model=tiny_dirs["encoder"], use_text=True, use_metadata=False,
                           objective="supervised", latent_dim=8, ae_hidden_dim=16, head_hidden_dim=16,
                           lora={"full_finetune": True})
    tr, te = np.arange(600), np.arange(600, 800)
    cfg = TrainConfig(batch_size=32, epochs=15, early_stopping=False, encoder_lr=3e-4, head_lr=1e-3,
                      num_workers=0, log_every=0)
    model, _ = fit(model, arrays, tr, te, cfg, torch.device("cpu"), 0, tok.pad_token_id)
    auc = auc_score(df["stance"].to_numpy()[te], predict(model, arrays, te, torch.device("cpu"), num_workers=0))
    assert auc > 0.7, auc
