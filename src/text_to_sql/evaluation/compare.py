"""Canonical values and result-set comparison for execution accuracy.

Each SQLite value becomes a hashable, typed 2-tuple so mixed-type rows can be
compared and counted without ever sorting incompatible Python values:

    NULL            -> ("null", None)
    INTEGER / REAL  -> ("num",  "<decimal quantized to 6 places>")
    TEXT            -> ("text", <str, case-sensitive>)
    BLOB            -> ("blob", <hex>)

Comparison: column arity must match (even for empty results); column names are
ignored; unordered results compare as multisets (duplicates kept); ordered results
(audited reference top-level ORDER BY) compare as sequences. Columns compare by
position unless ``any_column_order`` is set, in which case some reordering of the
predicted columns must match (model scoring uses this; the reference audit does not).
"""

from __future__ import annotations

import decimal
from collections import Counter
from decimal import Decimal
from typing import Any, Iterable, Sequence

CanonicalValue = tuple[str, Any]
CanonicalRow = tuple[CanonicalValue, ...]

QUANTUM = Decimal("0.000001")
# Wide enough for any 64-bit integer plus 6 fractional digits, and for the exact
# binary expansion of any finite double before rounding.
_CTX = decimal.Context(prec=400, rounding=decimal.ROUND_HALF_EVEN, Emax=decimal.MAX_EMAX, Emin=decimal.MIN_EMIN)


class UnsupportedValue(ValueError):
    """A result value the metric does not define (NaN/inf, unknown type)."""


def canonicalize_number(v: int | float) -> str:
    """SQLite INTEGER/REAL -> decimal string quantized to 6 places, round-half-even.

    Must hold (see tests/unit/test_compare.py::test_canonicalize_number and friends):
      1 and 1.0 -> "1.000000";  2.0000025 -> "2.000002";  -0.0 -> "0.000000"
      2**63 - 1 keeps every digit;  NaN / +-inf raise UnsupportedValue
    """
    d = Decimal(v)
    if not d.is_finite():
        raise UnsupportedValue(f"non-finite numeric result: {v!r}")
    q = d.quantize(QUANTUM, context=_CTX)
    if q.is_zero():
        return "0.000000"
    return format(q, "f")



def canonicalize_value(v: Any) -> CanonicalValue:
    if v is None:
        return ("null", None)
    if isinstance(v, (int, float)):
        return ("num", canonicalize_number(v))
    if isinstance(v, str):
        return ("text", v)
    if isinstance(v, (bytes, bytearray, memoryview)):
        return ("blob", bytes(v).hex())
    raise UnsupportedValue(f"unsupported value type {type(v).__name__}")


def canonicalize_row(row: Sequence[Any]) -> CanonicalRow:
    return tuple(canonicalize_value(v) for v in row)


def _same_rows(pred_rows: Sequence[CanonicalRow], reference_rows: Sequence[CanonicalRow], ordered: bool) -> bool:
    if ordered:
        return list(pred_rows) == list(reference_rows)
    return Counter(pred_rows) == Counter(reference_rows)


def column_orders(
    pred_rows: Sequence[CanonicalRow], reference_rows: Sequence[CanonicalRow], ncols: int,
) -> Iterable[tuple[int, ...]]:
    """Yield candidate orders ``p``: output column ``i`` takes predicted column ``p[i]``.

    Every order that could make the reordered prediction equal the reference must be
    yielded; orders that cannot match may be skipped. Must stay fast for wide results.
    """
    # A predicted column can only sit where the reference column holds the same
    # multiset of values, so search assignments among those candidates only.
    pred_cols = [Counter(row[j] for row in pred_rows) for j in range(ncols)]
    ref_cols = [Counter(row[i] for row in reference_rows) for i in range(ncols)]
    candidates = [[j for j in range(ncols) if pred_cols[j] == ref_cols[i]] for i in range(ncols)]

    def assign(i: int, used: frozenset[int]) -> Iterable[tuple[int, ...]]:
        if i == ncols:
            yield ()
            return
        for j in candidates[i]:
            if j not in used:
                for rest in assign(i + 1, used | {j}):
                    yield (j, *rest)

    yield from assign(0, frozenset())


def rows_match(
    pred_rows: Sequence[CanonicalRow],
    pred_ncols: int,
    reference_rows: Sequence[CanonicalRow],
    reference_ncols: int,
    *,
    ordered: bool,
    any_column_order: bool = False,
) -> bool:
    if pred_ncols != reference_ncols:
        return False
    if _same_rows(pred_rows, reference_rows, ordered):
        return True
    if not any_column_order or pred_ncols < 2 or len(pred_rows) != len(reference_rows):
        return False
    return any(
        _same_rows([tuple(row[i] for i in order) for row in pred_rows], reference_rows, ordered)
        for order in column_orders(pred_rows, reference_rows, pred_ncols)
    )
