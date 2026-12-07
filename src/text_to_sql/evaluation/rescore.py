"""Re-score a finished paired dev run under the current scoring rules, without a GPU.

Reads the run's saved predictions, scores them again with the current evaluator and
writes a new directory; the original run is never modified. Use it when a scoring
rule changes (for example ``column_order``) so earlier runs stay comparable.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import yaml

from ..data.splits import db_path
from ..io import read_jsonl, write_jsonl
from .compare_dev import load_references, summarize
from .score import score_prediction

MODES = ("baseline", "adapter")


def rescore(*, run: Path, data_config: Path, output: Path) -> dict:
    cfg = yaml.safe_load(data_config.read_text())
    metadata = json.loads((run / "run.json").read_text())
    rows = read_jsonl(run / "predictions.jsonl")
    if [r["example_id"] for r in rows] != metadata["example_ids"]:
        raise ValueError("predictions are incomplete or out of order; finish the run before rescoring")
    examples = [{"example_id": r["example_id"], "db_id": r["db_id"], "query": r["reference_sql"]} for r in rows]
    _integrity, limits, references, _schemas = load_references(cfg, examples)

    output.mkdir(parents=True, exist_ok=False)
    flags = {mode: [] for mode in MODES}
    changed = {mode: [] for mode in MODES}
    for row in rows:
        db = db_path(Path(cfg["spider_root"]) / "database", row["db_id"])
        for mode in MODES:
            score = score_prediction(db, row[mode]["prediction"]["sql"], references[row["example_id"]], limits)
            if score.correct != row[mode]["score"]["correct"]:
                changed[mode].append(row["example_id"])
            row[mode]["score"] = asdict(score)
            flags[mode].append(score.correct)

    summary = {
        "provisional_dev_diagnostic": metadata.get("provisional_dev_diagnostic", True),
        **summarize(examples, flags),
        "rescored_from": str(run),
        "changed_verdicts": changed,
    }
    write_jsonl(output / "predictions.jsonl", rows)
    (output / "run.json").write_text(json.dumps({**metadata, "column_order": summary["column_order"],
                                                 "rescored_from": str(run)}, indent=2))
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True, help="finished compare_dev output directory")
    ap.add_argument("--data-config", type=Path, default=Path("configs/data.yaml"))
    ap.add_argument("--output", type=Path, required=True, help="new directory for the rescored run")
    args = ap.parse_args()
    print(json.dumps(rescore(run=args.run, data_config=args.data_config, output=args.output), indent=2))


if __name__ == "__main__":
    main()
