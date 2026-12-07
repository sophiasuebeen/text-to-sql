from text_to_sql.demo import display_rows, display_value, group_examples, judge, reference_order
from text_to_sql.sql.executor import ExecOutcome

ONE = (("num", "1.000000"),)
TWO = (("num", "2.000000"),)


def ok(*rows, ncols=1):
    return ExecOutcome(status="ok", ncols=ncols, rows=tuple(rows))


def test_judge_reports_failures_before_missing_reference():
    assert judge(None, ok(ONE), ordered=False) == "no SQL"
    assert judge(ExecOutcome(status="sql_error", error="no such column"), None, ordered=False).startswith("exec error")
    assert judge(ok(ONE), None, ordered=False) == "ran, no reference"
    assert judge(ok(ONE), ExecOutcome(status="timeout"), ordered=False).startswith("reference error")


def test_judge_respects_order_and_column_count():
    assert judge(ok(ONE, TWO), ok(TWO, ONE), ordered=False) == "match"
    assert judge(ok(ONE, TWO), ok(TWO, ONE), ordered=True) == "mismatch"
    assert judge(ok(ONE), ok((("num", "1.000000"), ("null", None)), ncols=2), ordered=False) == "mismatch"


def test_display_and_grouping_helpers():
    assert [display_value(v) for v in [("num", "30.000000"), ("num", "2.500000"), ("null", None), ("blob", "ff")]] \
        == ["30", "2.5", "NULL", "0xff"]
    assert display_rows(ExecOutcome(status="sql_error")) == []
    assert reference_order("SELECT a FROM t ORDER BY a") and not reference_order("SELECT a FROM t")
    grouped = group_examples([{"db_id": "b", "question": "q1"}, {"db_id": "a", "question": "q2"}])
    assert list(grouped) == ["a", "b"]
