"""The experiments: design, runs, baselines and the report (``docs/experimental_setup.md``).

* :mod:`~finsent.protocol.design` -- families, label budgets, seeds, run specifications, output
  layout and validation-based selection;
* :mod:`~finsent.protocol.context` -- the author-disjoint split and everything derived from it;
* :mod:`~finsent.protocol.neural` -- stage-1 (weak / DAPT) and stage-2 (supervised) runs;
* :mod:`~finsent.protocol.baselines` -- zero-shot and label-using baselines on the same budgets;
* :mod:`~finsent.protocol.report` -- the only code that scores the test split;
* :mod:`~finsent.protocol.stages` -- the resumable stage sequence driven by the CLI.

Before the report, every stage reads validation data only. Output layout under
``<paths.output_dir>`` (``<paths.output_dir>/tier1`` for outputs written before the layout was
flattened)::

    weak/<stage-1 name>/seed<s>/{weights.pt, meta.json}         stage-1 models (shared across budgets)
    runs/<spec id>/n<budget>/seed<s>/{metrics.json, predictions.parquet}
    baselines/<name>/n<budget>/seed<s>/{metrics.json, predictions.parquet}
    selection/*.json                                          validation-based choices
"""
