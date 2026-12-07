"""Independently authored comparator fixtures (not reference self-comparison)."""

import pytest

from text_to_sql.evaluation.compare import (
    UnsupportedValue,
    canonicalize_number,
    canonicalize_row,
    canonicalize_value,
    rows_match,
)


@pytest.mark.parametrize(
    "value, expected",
    [
        (1, "1.000000"),
        (1.0, "1.000000"),
        (-3, "-3.000000"),
        (0.1 + 0.2, "0.300000"),
        # exact binary expansion decides, not the decimal literal:
        (1.0000005, "1.000001"),  # 1.00000050000000006988... rounds up
        (1.0000015, "1.000001"),  # 1.00000149999999998762... rounds down
        (2.0000025, "2.000002"),  # half-up on the literal would wrongly give 2.000003
        (-0.0, "0.000000"),
        (-0.0000001, "0.000000"),  # rounds to -0, normalized to 0
        (0.0000004, "0.000000"),
        (123456.7890123, "123456.789012"),
    ],
)
def test_canonicalize_number(value, expected):
    assert canonicalize_number(value) == expected


def test_integer_precision_is_preserved():
    big = 2**63 - 1
    assert canonicalize_number(big) == "9223372036854775807.000000"
    assert canonicalize_number(big) != canonicalize_number(float(big))
    assert canonicalize_number(2**53 + 1) != canonicalize_number(2**53)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_non_finite_rejected(bad):
    with pytest.raises(UnsupportedValue):
        canonicalize_number(bad)


def test_value_types_are_distinct():
    assert canonicalize_value(None) == canonicalize_value(None)
    assert canonicalize_value(None) != canonicalize_value(0)
    assert canonicalize_value(None) != canonicalize_value("")
    assert canonicalize_value("1") != canonicalize_value(1)
    assert canonicalize_value("Ann") != canonicalize_value("ann")
    assert canonicalize_value(b"\x00\x01") == ("blob", "0001")
    with pytest.raises(UnsupportedValue):
        canonicalize_value(object())


def R(*rows):
    return [canonicalize_row(r) for r in rows]


def test_empty_results_compare_arity():
    assert rows_match([], 2, [], 2, ordered=False)
    assert not rows_match([], 1, [], 2, ordered=False)
    assert not rows_match([], 1, [], 2, ordered=True)


def test_columns_by_position_names_ignored():
    assert rows_match(R((1, "a")), 2, R((1.0, "a")), 2, ordered=False)
    assert not rows_match(R((1, "a")), 2, R(("a", 1)), 2, ordered=False)


def test_multiset_keeps_duplicates():
    assert rows_match(R((1,), (2,), (1,)), 1, R((1,), (1,), (2,)), 1, ordered=False)
    assert not rows_match(R((1,), (2,)), 1, R((1,), (1,), (2,)), 1, ordered=False)
    assert not rows_match(R((1,), (1,), (2,)), 1, R((1,), (2,), (2,)), 1, ordered=False)


def test_ordered_requires_sequence():
    assert rows_match(R((1,), (2,)), 1, R((1,), (2,)), 1, ordered=True)
    assert not rows_match(R((2,), (1,)), 1, R((1,), (2,)), 1, ordered=True)
    assert rows_match(R((2,), (1,)), 1, R((1,), (2,)), 1, ordered=False)


def test_any_column_order_accepts_reordered_columns():
    pred = R((2, "Chicago"), (4, "Los Angeles"))
    reference = R(("Chicago", 2), ("Los Angeles", 4))
    assert not rows_match(pred, 2, reference, 2, ordered=False)
    assert rows_match(pred, 2, reference, 2, ordered=False, any_column_order=True)


def test_any_column_order_still_requires_same_values():
    pred = R((2, "Chicago"), (5, "Los Angeles"))
    reference = R(("Chicago", 2), ("Los Angeles", 4))
    assert not rows_match(pred, 2, reference, 2, ordered=False, any_column_order=True)
    assert not rows_match(R((1, 2, 3)), 3, R((1, 2)), 2, ordered=False, any_column_order=True)


def test_any_column_order_keeps_row_order_when_ordered():
    reference = R(("a", 1), ("b", 2))
    assert rows_match(R((1, "a"), (2, "b")), 2, reference, 2, ordered=True, any_column_order=True)
    assert not rows_match(R((2, "b"), (1, "a")), 2, reference, 2, ordered=True, any_column_order=True)


def test_any_column_order_needs_one_order_for_all_rows():
    # Each row matches under some order, but no single column order fits every row.
    pred = R((1, 2), (4, 3))
    reference = R((1, 2), (3, 4))
    assert not rows_match(pred, 2, reference, 2, ordered=True, any_column_order=True)


def test_any_column_order_with_equal_columns_and_duplicates():
    pred = R((1, 1, "x"), (1, 1, "x"), (2, 2, "y"))
    reference = R(("x", 1, 1), ("y", 2, 2), ("x", 1, 1))
    assert rows_match(pred, 3, reference, 3, ordered=False, any_column_order=True)


def test_any_column_order_wide_results_are_fast():
    import time

    n = 12  # 12! orders: brute force would take far too long
    rows = [tuple(r * n + c for c in range(n)) for r in range(5)]
    reference = R(*rows)
    reversed_pred = R(*(tuple(reversed(r)) for r in rows))
    almost = R(*(tuple(reversed(r)) for r in rows[:-1]), tuple(range(100, 100 + n)))
    started = time.monotonic()
    assert rows_match(reversed_pred, n, reference, n, ordered=False, any_column_order=True)
    assert not rows_match(almost, n, reference, n, ordered=False, any_column_order=True)
    assert time.monotonic() - started < 1.0


def test_mixed_types_in_one_column_do_not_crash():
    pred = R((1,), ("1",), (None,), (b"x",))
    reference = R((None,), (b"x",), ("1",), (1.0,))
    assert rows_match(pred, 1, reference, 1, ordered=False)
    assert not rows_match(pred, 1, R((None,), (b"x",), (1,), (1.0,)), 1, ordered=False)
