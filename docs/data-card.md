# Data card

## Source

**Spider** (Yu et al., 2018): English questions paired with SQL over real SQLite
databases. License: CC BY-SA 4.0. Derived artifacts must keep attribution and the
same license.

The Hugging Face copy (`xlangai/spider`) contains questions and SQL only. The
SQLite databases come from the separate Spider database bundle. Both are pinned
(revision and checksum) in `configs/data.yaml` before any real run;
`scripts/validate_reference_queries.py` refuses to run while they are unpinned.

## Splits

| Split | Source | Use |
|---|---|---|
| train | Spider train, minus held-out databases | QLoRA training |
| dev | ~10% of Spider train *databases* (seeded) | checkpoint choice, settings |
| test | Spider validation | final comparison, run once |

No database appears in more than one split (`data/splits.check_disjoint`).
Example IDs are stable positions in the pinned source files.

## Filtering

- Training drops examples whose reference SQL does not parse or execute, and examples
  longer than the context budget (dropped and counted, never truncated).
- Evaluation exclusions follow the reference query validation rules in `docs/evaluation.md`.

## Not stored in Git

Databases, model weights, checkpoints and tokens are ignored by Git and kept on
Google Drive.

## Known limitations

- Spider is public, so the base model may have seen it during pretraining.
- Small databases can make a wrong query return the right rows by coincidence.
- Some dev reference queries are wrong. They were found while reading model errors
  after dev scores existed, so they are **recorded, not excluded**: excluding them now
  would be a decision made with knowledge of which model each one favors. Every model
  is scored against the same references, so paired comparisons stay fair; absolute
  accuracy is slightly understated.

  | Example IDs | Database | Defect |
  |---|---|---|
  | train-01220, train-01221, train-01232 | apartment_rentals | Selects `booking_start_date` twice; the question asks for start and end dates |
  | train-01448 | college_2 | Aggregates over all instructors, then `ORDER BY budget LIMIT 1`; the question asks for the highest-budget department only |
  | train-06795, train-06796, train-06802 | activity_1 | Join condition `T2.actid = T2.actid` compares a column with itself |

  Found in a random sample of 25 of e3's 68 "executed but wrong" dev predictions
  (seed 20261207); IDs sharing the same defect were added by a text search of the
  dev references. The test split was not inspected.
