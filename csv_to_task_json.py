
#!/usr/bin/env python3
"""Extract CSV text and optionally all metadata columns into a task dataset."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile


@contextmanager
def open_csv_rows(
    path: Path,
    *,
    encoding: str = "utf-8-sig",
    delimiter: str = ",",
) -> Iterator[tuple[list[str], Iterator[tuple[int, list[str]]]]]:
    """Yield the header and records paired with their ending line numbers."""

    # The default CSV field limit can be too small for long clinical notes.
    csv.field_size_limit(2**31 - 1)

    with path.open(encoding=encoding, newline="") as input_file:
        reader = csv.reader(
            input_file,
            delimiter=delimiter,
            strict=True,
        )

        header = next((row for row in reader if row), [])

        def validated_rows() -> Iterator[tuple[int, list[str]]]:
            for row in reader:
                if not row:
                    continue

                if len(row) != len(header):
                    raise ValueError(
                        f"CSV record ending at line {reader.line_num} "
                        f"has {len(row)} columns. "
                        f"Expected {len(header)}."
                    )

                yield reader.line_num, row

        yield header, validated_rows()


def _read_records(
    path: Path,
    column: str,
    *,
    encoding: str,
    delimiter: str,
    include_all_columns: bool = False,
) -> tuple[list[dict[str, str]], list[int]]:
    """Read text records and optionally preserve all metadata columns."""

    records: list[dict[str, str]] = []
    empty_lines: list[int] = []

    with open_csv_rows(
        path,
        encoding=encoding,
        delimiter=delimiter,
    ) as (header, rows):

        if column not in header:
            raise ValueError(
                f"CSV column {column!r} was not found. "
                f"Available columns are {header!r}."
            )

        if header.count(column) > 1:
            raise ValueError(
                f"CSV header contains more than one column "
                f"named {column!r}."
            )

        column_index = header.index(column)

        # Validate metadata column names to prevent silent data loss.
        if include_all_columns:
            duplicate_columns = sorted(
                {
                    name
                    for name in header
                    if header.count(name) > 1
                }
            )

            if duplicate_columns:
                raise ValueError(
                    f"CSV contains duplicate column names: "
                    f"{duplicate_columns!r}."
                )

            # The selected text column is always renamed to "letter".
            # Prevent overwriting an existing metadata column.
            if column != "letter" and "letter" in header:
                raise ValueError(
                    "CSV already contains a column named 'letter', "
                    f"but {column!r} was selected as the text column. "
                    "Rename the existing 'letter' column before "
                    "exporting all columns."
                )

        for line_number, row in rows:
            text = row[column_index]

            # Skip records with empty text.
            if not text.strip():
                empty_lines.append(line_number)
                continue

            # Always use "letter" as the text field.
            record = {"letter": text}

            # Optionally preserve all remaining CSV columns.
            if include_all_columns:
                for index, column_name in enumerate(header):
                    if index == column_index:
                        continue

                    record[column_name] = row[index]

            records.append(record)

    if not records:
        raise ValueError(
            f"CSV column {column!r} has no non-empty text."
        )

    return records, empty_lines


def _write_records(
    path: Path,
    records: list[dict[str, str]],
) -> None:
    """Write records atomically to a JSON file."""

    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = None

    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            delete=False,
        ) as output_file:

            temporary_path = Path(output_file.name)

            json.dump(
                records,
                output_file,
                ensure_ascii=False,
                indent=2,
            )

            output_file.write("\n")

        temporary_path.replace(path)

    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Convert a CSV text column to a task-style JSON array "
            "with optional metadata preservation."
        ),
        epilog=(
            "Run examples/run_final_pipeline.py with "
            "--dataset and --no-eval to use the JSON."
        ),
    )

    parser.add_argument(
        "--input",
        required=True,
        type=Path,
        help="CSV file with a header row.",
    )

    parser.add_argument(
        "--column",
        required=True,
        help="Exact name of the text column. Empty cells are skipped.",
    )

    parser.add_argument(
        "--output",
        required=True,
        type=Path,
        help="Destination JSON file.",
    )

    parser.add_argument(
        "--encoding",
        default="utf-8-sig",
        help="CSV encoding. Default is UTF-8 with optional BOM.",
    )

    parser.add_argument(
        "--delimiter",
        default=",",
        help="Single-character delimiter. Default is comma.",
    )

    parser.add_argument(
        "--include-all-columns",
        action="store_true",
        help=(
            "Preserve all remaining CSV columns, including original "
            "IDs and metadata, in each JSON record. "
            "By default, only the letter field is exported."
        ),
    )

    args = parser.parse_args()

    if len(args.delimiter) != 1 or args.delimiter in '\r\n"':
        parser.error(
            "--delimiter must be a single valid CSV separator character."
        )

    try:
        if args.input.resolve() == args.output.resolve():
            raise ValueError(
                "Input and output paths must be different."
            )

        records, empty_lines = _read_records(
            args.input,
            args.column,
            encoding=args.encoding,
            delimiter=args.delimiter,
            include_all_columns=args.include_all_columns,
        )

        _write_records(args.output, records)

    except (csv.Error, LookupError, OSError, ValueError) as exc:
        parser.error(str(exc))

    if empty_lines:
        line_numbers = ", ".join(map(str, empty_lines))

        print(
            f"Skipped {len(empty_lines)} CSV record(s) "
            f"with empty {args.column!r} cells "
            f"ending on lines {line_numbers}.",
            file=sys.stderr,
        )

    print(f"Wrote {len(records)} records to {args.output}")

    if args.include_all_columns:
        print("Export mode: letter + all metadata columns")
    else:
        print("Export mode: letter only")

    print(f"Output fields: {', '.join(records[0].keys())}")


if __name__ == "__main__":
    main()


# python tools/csv_to_task_json.py \
#     --input notes.csv \
#     --column "letter" \
#     --output generated_outputs/letters.json 
#     --include-all-columns

# PYTHONPATH=. python examples/run_final_pipeline.py \
# --pipeline generated_outputs/harness_tasks/epilepsy_classification_single/versions/v001/pipeline.yaml \
# --dataset generated_outputs/letters.json \
# --no-eval
