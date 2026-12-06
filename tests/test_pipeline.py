"""End-to-end: synthetic CSV -> prepare -> targets -> baselines -> all planned runs -> report."""

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
import yaml

from finsent.synthetic import make_synthetic_posts

ROOT = Path(__file__).resolve().parents[1]


def _run(script, cfg):
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / script), "--config", str(cfg)],
                       capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-6000:]
    return r


@pytest.mark.slow
def test_full_pipeline_on_synthetic_data(tmp_path, tiny_dirs):
    csv = tmp_path / "posts.csv"
    make_synthetic_posts(500, seed=4).to_csv(csv, index=False)
    cfg = yaml.safe_load((ROOT / "configs" / "synthetic.yaml").read_text())
    cfg["extends"] = str(ROOT / "configs" / "default.yaml")
    cfg["paths"] = {"processed_dir": str(tmp_path / "proc"), "output_dir": str(tmp_path / "out"),
                    "results_dir": str(tmp_path / "results")}
    cfg["data"]["posts_csv"] = str(csv)
    cfg["labels"] = {"teacher_models": {"roberta": tiny_dirs["classifier"], "finbert": tiny_dirs["classifier"]},
                     "batch_size": 64, "max_length": 32}
    cfg["model"] = {"text_model": tiny_dirs["encoder"], "max_length": 32, "latent_dim": 8, "ae_hidden_dim": 16,
                    "head_hidden_dim": 8, "lora": {"r": 2, "alpha": 4}}
    cfg["train"] = {"epochs": 1, "batch_size": 32, "num_workers": 0, "log_every": 0}
    cfg["sup_train"] = None
    for m in ("sup_text", "sup_multimodal", "twostage_text"):
        cfg.setdefault("methods", {})[m] = {**yaml.safe_load((ROOT / "configs" / "default.yaml").read_text())
                                            ["methods"][m], "train": {"epochs": 1, "min_steps": 4}}
    p = tmp_path / "cfg.yaml"
    p.write_text(yaml.safe_dump(cfg))

    _run("prepare_data.py", p)
    proc = pd.read_parquet(tmp_path / "proc" / "posts.parquet")
    assert not any(c.startswith("stance_") for c in proc.columns)
    _run("build_targets.py", p)
    _run("run_baselines.py", p)
    _run("run_all.py", p)
    _run("aggregate.py", p)

    md = (tmp_path / "results" / "RESULTS.md").read_text()
    for name in ("Weak · text + metadata", "Weak → supervised · text", "TF-IDF + LR (labels)"):
        assert name in md
    runs = list((tmp_path / "out" / "runs").glob("*/frac*/seed*/metrics.json"))
    assert len(runs) >= 12
    assert (tmp_path / "results" / "figures" / "label_efficiency.png").exists()
    assert (tmp_path / "results" / "subgroups.csv").exists()
    # results directory holds only aggregates -- no per-post data
    for f in (tmp_path / "results").rglob("*"):
        assert f.suffix in {".md", ".csv", ".png", ".json", ""}
    sub = pd.read_csv(tmp_path / "results" / "summary.csv")
    assert {"auc_mean", "f1_mean"} <= set(sub.columns)
    # rerunning the plan does nothing (resume)
    r = _run("run_all.py", p)
    assert "0 remaining" in r.stderr + r.stdout
