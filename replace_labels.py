#!/usr/bin/env python3
"""Replace seizure-frequency references in a letter dataset with labels."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


_GOLD_FIELD = "seizure_frequency_number"


def _load_records(path: Path, required_key: str) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as input_file:
        records = json.load(input_file)
    if not isinstance(records, list):
        raise ValueError(f"{path} must contain a JSON array.")
    for index, record in enumerate(records, start=1):
        if not isinstance(record, dict) or required_key not in record:
            raise ValueError(
                f"Record {index} in {path} must be an object with {required_key!r}."
            )
    return records


def _write_new_file(path: Path, records: list[dict[str, Any]]) -> None:
    output_file = path.open("x", encoding="utf-8")
    try:
        with output_file:
            json.dump(records, output_file, ensure_ascii=False, indent=2)
            output_file.write("\n")
    except BaseException:
        path.unlink(missing_ok=True)
        raise


def main() -> None:
    parser = argparse.ArgumentParser(
        description=f"Copy label values to gold_output.{_GOLD_FIELD} in array order."
    )
    parser.add_argument("labels_json", type=Path, help="JSON array with the new labels.")
    parser.add_argument("letters_json", type=Path, help="JSON array with letter and gold_output records.")
    parser.add_argument("output_json", type=Path, help="Path for the new JSON file.")
    args = parser.parse_args()

    try:
        labels = _load_records(args.labels_json, "label")
        letters = _load_records(args.letters_json, "letter")
        if len(labels) != len(letters):
            raise ValueError(
                f"Record counts must match. {args.labels_json} has {len(labels)} "
                f"and {args.letters_json} has {len(letters)}."
            )

        for index, (source, target) in enumerate(zip(labels, letters), start=1):
            gold_output = target.get("gold_output")
            if not isinstance(gold_output, dict) or _GOLD_FIELD not in gold_output:
                raise ValueError(
                    f"Record {index} in {args.letters_json} must contain "
                    f"gold_output.{_GOLD_FIELD}."
                )
            gold_output[_GOLD_FIELD] = source["label"]

        _write_new_file(args.output_json, letters)
    except FileExistsError:
        parser.error(f"Output file already exists at {args.output_json}.")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    print(f"Wrote {len(letters)} records to {args.output_json}.")


if __name__ == "__main__":
    main()
