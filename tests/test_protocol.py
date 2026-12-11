"""The evaluation protocol: design helpers, baselines' metadata matrix, and an end-to-end run on
synthetic data with tiny offline models."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from finsent.data.prepare import feature_info, prepare_posts
from finsent.data.schema import DataSpec, cat_col
from finsent.data.splits import assign_splits
from finsent.data.synthetic import SYNTHETIC_DATA_CONFIG, make_synthetic_posts
from finsent.protocol.baselines import metadata_matrix
from finsent.protocol.design import make_spec, spec_id, stage_a_specs, weak_seed
from finsent.stats import VERDICTS, auc_score

ROOT = Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------- #
# Specs and seeds
# --------------------------------------------------------------------------- #
def _cfg():
    return yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())


def test_legacy_section_name_is_read(tmp_path):
    from finsent.config import load_config

    (tmp_path / "base.yaml").write_text(yaml.safe_dump({"experiment": {"budgets": [100], "delta": 0.01}}))
    (tmp_path / "old.yaml").write_text("extends: base.yaml\ntier1:\n  split: {key: [a]}\n  delta: 0.02\n")
    cfg = load_config(tmp_path / "old.yaml")
    assert "tier1" not in cfg
    assert cfg["experiment"] == {"budgets": [100], "delta": 0.02, "split": {"key": ["a"]}}


def test_spec_ids_unique_and_text_specs_ignore_metadata_knobs():
    cfg = _cfg()
    ids = [
        spec_id(s)
        for f in ("sup_text", "sup_multimodal", "sup_multimodal_ss", "twostage_text", "twostage_multimodal")
        for s in stage_a_specs(cfg, f)
    ]
    assert len(ids) == len(set(ids))
    assert spec_id(make_spec(cfg, "sup_text", alpha=3.0)) == spec_id(make_spec(cfg, "sup_text"))
    assert "init-dapt" in spec_id(make_spec(cfg, "twostage_text", init="dapt"))


def test_weak_seed_mapping():
    cfg = _cfg()
    assert [weak_seed(cfg, s) for s in (0, 1, 10, 14)] == [0, 1, 10, 14]
    assert [weak_seed(cfg, s) for s in range(15, 20)] == [10, 11, 12, 13, 14]


# --------------------------------------------------------------------------- #
# Baselines
# --------------------------------------------------------------------------- #
def _posts(tmp_path, n=600):
    p = tmp_path / "posts.csv"
    make_synthetic_posts(n, seed=5).to_csv(p, index=False)
    spec = DataSpec.from_config({"data": SYNTHETIC_DATA_CONFIG})
    posts, vocab, _ = prepare_posts(p, spec)
    posts["split"] = assign_splits(posts["text"], 0.15, 0.25)
    info = feature_info(posts, spec, vocab, (posts["split"] == "train").to_numpy())
    return posts, info


def test_metadata_matrix_layout(tmp_path):
    posts, info = _posts(tmp_path)
    X = metadata_matrix(posts, info, (posts["split"] == "train").to_numpy())
    assert X.shape == (len(posts), len(info.dense) + len(info.multi_hot) + sum(info.cardinalities))
    off = len(info.dense) + len(info.multi_hot)
    lvl_start = off + info.cardinalities[0]  # 'level' is the 2nd categorical field
    block = X[:, lvl_start : lvl_start + info.cardinalities[1]].toarray()
    idx = posts[cat_col("level")].to_numpy()
    assert np.all(block.sum(1) == (idx > 0))
    assert np.all(block[idx > 0].argmax(1) == idx[idx > 0])
    tr = (posts["split"] == "train").to_numpy()
    np.testing.assert_allclose(X[tr, : len(info.dense)].toarray().mean(0), 0, atol=1e-8)


# --------------------------------------------------------------------------- #
# End to end on synthetic data
# --------------------------------------------------------------------------- #
def _run(cfg, *args):
    r = subprocess.run(
        [sys.executable, "-m", "finsent.cli", args[0], "--config", str(cfg), *args[1:]],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-8000:]
    return r.stdout + r.stderr


@pytest.mark.slow
def test_protocol_end_to_end(tmp_path, tiny_dirs):
    csv = tmp_path / "posts.csv"
    make_synthetic_posts(700, seed=5, label_rate=0.6).to_csv(csv, index=False)
    cfg = yaml.safe_load((ROOT / "configs" / "synthetic.yaml").read_text())
    cfg["extends"] = str(ROOT / "configs" / "default.yaml")
    cfg["paths"] = {
        "processed_dir": str(tmp_path / "proc"),
        "output_dir": str(tmp_path / "out"),
        "results_dir": str(tmp_path / "results"),
    }
    cfg["data"]["posts_csv"] = str(csv)
    cfg["labels"] = {
        "teacher_models": {"roberta": tiny_dirs["classifier"], "finbert": tiny_dirs["classifier"]},
        "batch_size": 64,
        "max_length": 32,
    }
    cfg["model"] = {
        "text_model": tiny_dirs["encoder"],
        "max_length": 32,
        "latent_dim": 8,
        "ae_hidden_dim": 16,
        "head_hidden_dim": 8,
        "lora": {"r": 2, "alpha": 4},
    }
    cfg["train"] = {"num_workers": 0, "log_every": 0}
    cfg["experiment"] = {
        "split": {"by": "pseudo_user", "salt": "t"},  # key fields reused from data.split (private config)
        "budgets": [40, 80, "all"],
        "small_budget": 40,
        "many_seeds_budget": 40,
        "small_schedule": {"batch_size": 8, "max_steps": 6, "max_epochs": 2},
        "large_schedule": {"batch_size": 16, "epochs": 2, "patience": 1},
        "selection_seeds": [0],
        "final_seeds": [10],
        "final_seeds_small": [10, 11],
        "weak": {"epochs": 1, "batch_size": 32, "lr": {"lora": 1e-3, "full": 1e-4}},
        "dapt": {"mlm_prob": 0.15, "mlm_head_from": None},
        "stage_a": [["lora", 1e-3], ["full", 1e-4]],
        "stage_b_text": [[0.0, 0.1]],
        "stage_b_multimodal": [0.3],
        "controls_budget": 80,
        "extra_control_budgets": [40],
        "ablation_budget": 80,
        "ablations": [{"name": "alpha0", "alpha": 0.0}, {"name": "pretrain1", "pretrain": 1}],
        "oracle": [{"family": "sup_text", "budgets": [40, "all"]}],
        "self_training": {"taus": [0.9], "pool": 200},
        "n_boot": 100,
        "comparisons": [
            {"group": "W", "label": "w", "a": "twostage_text", "b": "sup_text", "budgets": [40, "all"]},
            {"group": "S", "label": "dapt", "a": "twostage_text", "b": "twostage_text@dapt", "budgets": [80]},
            {"group": "S", "label": "shuf", "a": "twostage_text", "b": "twostage_text@shuffled", "budgets": [80]},
            {"group": "A", "label": "alpha", "a": "sup_multimodal", "b": "sup_multimodal@alpha0", "budgets": [80]},
            {"group": "A", "label": "ss", "a": "sup_multimodal_ss", "b": "sup_multimodal", "budgets": [40]},
            {"group": "F", "label": "full", "a": "best_system", "b": "best_baseline", "budgets": [40, "all"]},
        ],
        "sensitivity": [
            {"a": "sup_text@oracle", "b": "sup_text", "budgets": [40]},
            {"a": "twostage_text", "b": "twostage_text@shuffled", "budgets": [40]},
        ],
    }
    # author-key fields live in the private data config; the protocol makes its own split from them
    cfg["data"]["split"] = {"key": ["cat__level", "cat__style", "flag_one", "num_a"]}
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg))

    _run(p, "prepare")
    _run(p, "targets")
    _run(p, "protocol", "diagnose")
    for stage in ("baselines", "weak", "tune_a", "tune_b", "tune_budgets", "final", "controls", "ablations", "oracle"):
        log = _run(p, "protocol", stage)
        assert "test AUC" not in log  # nothing before the report looks at the test split
    # the report refuses while anything is missing: remove one run and check
    out = tmp_path / "out"
    victim = next((out / "runs").glob("sup_text__*/nall/seed10/metrics.json"))
    keep = victim.read_text()
    victim.unlink()
    r = subprocess.run(
        [sys.executable, "-m", "finsent.cli", "protocol", "--config", str(p), "report"],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )
    assert r.returncode != 0 and "missing" in r.stderr
    victim.write_text(keep)
    _run(p, "protocol", "report")

    res = tmp_path / "results"
    md = (res / "RESULTS.md").read_text()
    assert "INCOMPLETE" not in md and "Main comparisons" in md
    conf = pd.read_csv(res / "comparisons.csv")
    assert len(conf) == 8 and set(conf.verdict) <= set(VERDICTS)
    assert list(conf.group[:2]) == ["W", "W"] and conf.label.iloc[0] == "w"
    for fig in ("label_efficiency", "comparisons"):
        assert (res / "figures" / f"{fig}.png").stat().st_size > 0
    assert (conf.p_holm >= conf.p_value - 1e-12).all()
    summ = pd.read_csv(res / "summary.csv")
    assert {"sup_text", "twostage_multimodal", "self_training", "tfidf_teacher_lr", "meta_lgbm"} <= set(summ.system)
    # stage 2 re-initializes the head and loads stage-1 weights of the mapped seed
    m = json.loads(next((out / "runs").glob("twostage_text__*/n40/seed11/metrics.json")).read_text())
    assert m["stage1"]["weak_seed"] == 10 and m["stage1"]["tensors"] > 0
    assert m["train_config"]["early_stopping"] is False  # small budget: fixed schedule
    assert m["budget_val_by"] == "author"
    assert any((out / "runs").glob("twostage_text__*init-shuffled/n40/seed11/metrics.json"))  # extra controls budget
    sens = pd.read_csv(res / "sensitivity.csv")
    assert ((sens.b == "twostage_text@shuffled") & (sens.budget.astype(str) == "40")).any()
    big = json.loads(next((out / "runs").glob("sup_text__*/nall/seed10/metrics.json")).read_text())
    assert big["train_config"]["early_stopping"] is True
    ss = json.loads(next((out / "runs").glob("sup_multimodal_ss__*/n40/seed10/metrics.json")).read_text())
    assert ss["spec"]["ss"] is True
    assert (out / "weak" / "weak_text_dapt_lora" / "seed10" / "weights.pt").exists() or (
        out / "weak" / "weak_text_dapt_full" / "seed10" / "weights.pt"
    ).exists()
    # only aggregates in the results directory
    for f in res.rglob("*"):
        assert f.suffix in {".md", ".csv", ".png", ".json", ""}
    # rerunning a stage does nothing
    assert "0 to do" in _run(p, "protocol", "final")

    # replication on the text-hash split, reusing the primary selections
    rep = yaml.safe_load(p.read_text())
    rep["paths"] = {**rep["paths"], "output_dir": str(tmp_path / "out_text"), "results_dir": str(tmp_path / "res_text")}
    rep["experiment"].update(
        {
            "split": {"by": "text"},
            "budgets": [40, "all"],
            "replicate": True,
            "selection_dir": str(out / "selection"),
            "controls": [],
            "ablations": [],
            "oracle": [],
            "sensitivity": [],
            "comparisons": [
                {"group": "W", "label": "w", "a": "twostage_text", "b": "sup_text", "budgets": [40, "all"]}
            ],
        }
    )
    q = tmp_path / "rep.yaml"
    q.write_text(yaml.safe_dump(rep))
    for stage in ("baselines", "final", "report"):
        _run(q, "protocol", stage)
    rmd = (tmp_path / "res_text" / "RESULTS.md").read_text()
    assert "Split: text" in rmd and "INCOMPLETE" not in rmd
    rs = pd.read_csv(tmp_path / "res_text" / "summary.csv")
    assert "user_prior" in set(rs.system)  # only on the text split
    assert not (tmp_path / "out_text" / "selection").exists()  # never re-selects
    # primary and replication use different test posts
    ps = json.loads((res / "manifest.json").read_text())["split"]
    rsplit = json.loads((tmp_path / "res_text" / "manifest.json").read_text())["split"]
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
    from transformers import AutoTokenizer

    from finsent.data.schema import FeatureInfo
    from finsent.models import SentimentModel
    from finsent.training import PostArrays, TrainConfig, fit, predict

    df = make_synthetic_posts(800, seed=9, label_rate=1.0)
    df["stance"] = df["stance_Bullish"].astype(int)
    df["post_id"] = range(len(df))
    tok = AutoTokenizer.from_pretrained(tiny_dirs["encoder"])
    ids = tok(df["full_body"].tolist(), truncation=True, max_length=32)["input_ids"]
    info = FeatureInfo([], [], [], [], [], [])
    arrays = PostArrays.build(df, info, ids)
    torch.manual_seed(0)
    model = SentimentModel(
        info,
        text_model=tiny_dirs["encoder"],
        use_text=True,
        use_metadata=False,
        objective="supervised",
        latent_dim=8,
        ae_hidden_dim=16,
        head_hidden_dim=16,
        lora={"full_finetune": True},
    )
    tr, te = np.arange(600), np.arange(600, 800)
    cfg = TrainConfig(
        batch_size=32, epochs=15, early_stopping=False, encoder_lr=3e-4, head_lr=1e-3, num_workers=0, log_every=0
    )
    model, _ = fit(model, arrays, tr, te, cfg, torch.device("cpu"), 0, tok.pad_token_id)
    auc = auc_score(df["stance"].to_numpy()[te], predict(model, arrays, te, torch.device("cpu"), num_workers=0))
    assert auc > 0.7, auc
