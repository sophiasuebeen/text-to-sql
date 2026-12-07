"""Interactive Gradio demo: compare baseline and adapter SQL on Spider databases.

Run on a Colab GPU with Drive mounted:

    python -m text_to_sql.demo \
        --adapter /content/drive/MyDrive/text-to-sql/runs/<run>/final \
        --spider-root /content/drive/MyDrive/text-to-sql/data/spider \
        --phase1 /content/drive/MyDrive/text-to-sql/artifacts/phase1 \
        --share

Gradio and the GPU stack are imported only when the app starts, so the helpers
below stay importable (and testable) on machines without CUDA.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from .data.schema import serialize_schema
from .data.splits import db_path
from .evaluation.compare import rows_match
from .evaluation.compare_dev import select_examples
from .evaluation.reference import order_info
from .evaluation.score import COLUMN_ORDER
from .sql.executor import ExecOutcome, execute_sql
from .sql.policy import parse_single_read

MAX_DISPLAY_ROWS = 50


@dataclass(frozen=True)
class SideResult:
    """Everything the UI shows for one model condition (baseline or adapter)."""

    sql: str
    status: str
    elapsed_s: float
    prompt_tokens: int
    outcome: ExecOutcome | None


def display_value(value: tuple) -> str:
    """Render one canonical (type, value) cell as plain text."""
    kind, v = value
    if kind == "null":
        return "NULL"
    if kind == "num":
        # Canonical numbers carry six decimals; trim them for readability only.
        return v.rstrip("0").rstrip(".") if "." in v else v
    if kind == "blob":
        return f"0x{v}"
    return v


def display_rows(outcome: ExecOutcome | None) -> list[list[str]]:
    if outcome is None or not outcome.ok:
        return []
    return [[display_value(cell) for cell in row] for row in outcome.rows[:MAX_DISPLAY_ROWS]]


def reference_order(sql: str) -> bool:
    """Whether the reference result must be compared as an ordered list."""
    tree, err = parse_single_read(sql)
    return bool(tree is not None and err is None and order_info(tree).ordered)


def judge(pred: ExecOutcome | None, reference: ExecOutcome | None, ordered: bool) -> str:
    """Return a short verdict label comparing one prediction with the reference.

    ``pred`` is None when the model produced no extractable SQL; ``reference`` is
    None when the question was typed freely and has no reference query.
    """
    if pred is None:
        return "no SQL"
    if not pred.ok:
        return f"exec error ({pred.status})"
    if reference is None:
        return "ran, no reference"
    if not reference.ok:
        return f"reference error ({reference.status})"
    if rows_match(pred.rows, pred.ncols, reference.rows, reference.ncols, ordered=ordered,
                  any_column_order=COLUMN_ORDER == "any"):
        return "match"
    return "mismatch"


def group_examples(examples: list[dict]) -> dict[str, list[dict]]:
    by_db: dict[str, list[dict]] = defaultdict(list)
    for row in examples:
        by_db[row["db_id"]].append(row)
    return dict(sorted(by_db.items()))


def run_side(predictor, db: Path, schema: str, question: str, *, baseline: bool) -> SideResult:
    prediction = predictor.predict(schema, question, baseline=baseline)
    outcome = execute_sql(db, prediction.sql) if prediction.sql is not None else None
    return SideResult(
        sql=prediction.sql or prediction.raw,
        status=prediction.status if outcome is None else f"{prediction.status} / exec {outcome.status}",
        elapsed_s=prediction.elapsed_s,
        prompt_tokens=prediction.prompt_tokens,
        outcome=outcome,
    )


def build_app(predictor, spider_root: Path, examples: list[dict]):
    import gradio as gr

    database_root = spider_root / "database"
    by_db = group_examples(examples)
    db_ids = list(by_db)

    def on_db_change(db_id):
        schema = serialize_schema(db_path(database_root, db_id))
        questions = [row["question"] for row in by_db[db_id]]
        return schema, gr.update(choices=questions, value=None), "", ""

    def on_example_pick(db_id, question):
        for row in by_db.get(db_id, []):
            if row["question"] == question:
                return question, row["query"]
        return question or "", ""

    def side_outputs(side: SideResult, reference: ExecOutcome | None, ordered: bool):
        verdict = judge(side.outcome, reference, ordered)
        meta = (f"**{verdict}** · status `{side.status}` · "
                f"{side.elapsed_s:.2f}s · {side.prompt_tokens} prompt tokens")
        if side.outcome is not None and side.outcome.error:
            meta += f"\n\n`{side.outcome.error}`"
        return side.sql, meta, display_rows(side.outcome)

    def on_run(db_id, question, reference_sql):
        if not db_id or not question.strip():
            raise gr.Error("Pick a database and enter a question.")
        db = db_path(database_root, db_id)
        schema = serialize_schema(db)
        reference = execute_sql(db, reference_sql) if reference_sql.strip() else None
        ordered = reference_order(reference_sql) if reference is not None else False
        base = run_side(predictor, db, schema, question, baseline=True)
        adapted = run_side(predictor, db, schema, question, baseline=False)
        return (*side_outputs(base, reference, ordered),
                *side_outputs(adapted, reference, ordered),
                display_rows(reference))

    with gr.Blocks(title="Text-to-SQL demo") as app:
        gr.Markdown("# Text-to-SQL: baseline vs adapter\n"
                    "Both columns use the same 4-bit base model; the right column enables the LoRA adapter.")
        with gr.Row():
            db_box = gr.Dropdown(db_ids, label="Database (held-out dev)", value=None)
            example_box = gr.Dropdown([], label="Dev question (optional)", value=None)
        with gr.Accordion("Schema shown to the model", open=False):
            schema_box = gr.Code(language="sql", interactive=False)
        question_box = gr.Textbox(label="Question", placeholder="Type any English question")
        reference_box = gr.Code(label="Reference SQL (filled from dev questions; editable)",
                                language="sql", interactive=True)
        run_button = gr.Button("Generate", variant="primary")
        with gr.Row():
            with gr.Column():
                gr.Markdown("### Baseline (adapter off)")
                base_sql = gr.Code(language="sql", interactive=False)
                base_meta = gr.Markdown()
                base_rows = gr.Dataframe(interactive=False)
            with gr.Column():
                gr.Markdown("### Adapter")
                adapter_sql = gr.Code(language="sql", interactive=False)
                adapter_meta = gr.Markdown()
                adapter_rows = gr.Dataframe(interactive=False)
        with gr.Accordion("Reference result", open=False):
            reference_rows = gr.Dataframe(interactive=False)

        db_box.change(on_db_change, db_box, [schema_box, example_box, question_box, reference_box])
        example_box.change(on_example_pick, [db_box, example_box], [question_box, reference_box])
        run_button.click(
            on_run, [db_box, question_box, reference_box],
            [base_sql, base_meta, base_rows, adapter_sql, adapter_meta, adapter_rows, reference_rows],
        )
    return app


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", required=True, type=Path)
    ap.add_argument("--spider-root", required=True, type=Path)
    ap.add_argument("--phase1", required=True, type=Path)
    ap.add_argument("--share", action="store_true", help="create a temporary public gradio.live link")
    args = ap.parse_args()

    from .model.predict import SQLPredictor

    examples, _exclusions = select_examples(args.phase1)
    predictor = SQLPredictor(args.adapter)
    build_app(predictor, args.spider_root, examples).queue(max_size=8).launch(share=args.share)


if __name__ == "__main__":
    main()
