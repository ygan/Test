#!/usr/bin/env python3
"""Convert KCH/GSTT annotations into gold datasets for Tasks 01, 02, and 18."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MEDICATION_FIELD = "current_epilepsy_medications"
TASK_FILES = {
    "epilepsy_type": "task_01_epilepsy_classification_single",
    "seizure_type": "task_02_seizure_classification_single",
    MEDICATION_FIELD: "task_18_current_epilepsy_medications_multi",
}
EPILEPSY_COLUMNS = {
    f"Diagnosis_EpilepsyType_{label}": label
    for label in ("focal", "generalised", "combined_generalised_and_focal", "unknown")
}
SEIZURE_COLUMNS = {
    "Diagnosis_SeizureType_focal": "focal",
    "Diagnosis_SeizureType_generalised": "generalised",
    "Diagnosis_SeizureType_unclassified": "unknown",
}
SELECTED = {"1", "1.0", "true", "yes"}
UNSELECTED = {"", "0", "0.0", "false", "no"}


def _medication_columns() -> dict[str, str]:
    task_path = PROJECT_ROOT / "data" / "task" / f"{TASK_FILES[MEDICATION_FIELD]}.yaml"
    task = yaml.safe_load(task_path.read_text(encoding="utf-8"))
    field = task["fields"][MEDICATION_FIELD]
    labels = task["label_sets"][field["label_set"]]["values"]
    csv_suffixes = {"sodium_valproate": "SodiumValproate"}
    return {
        f"ASM_DrugName_{csv_suffixes.get(label, label.capitalize())}": label
        for label in labels
    }


def _read_datasets(path: Path, *, text_column: str) -> tuple[dict[str, list[dict[str, Any]]], int]:
    label_columns = {
        "epilepsy_type": EPILEPSY_COLUMNS,
        "seizure_type": SEIZURE_COLUMNS,
        MEDICATION_FIELD: _medication_columns(),
    }
    required = {text_column, *(column for columns in label_columns.values() for column in columns)}
    datasets: dict[str, list[dict[str, Any]]] = {field: [] for field in TASK_FILES}
    skipped = 0

    csv.field_size_limit(2**31 - 1)
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.reader(source, strict=True)
        header = next((row for row in reader if row), [])
        counts = Counter(header)
        for column in sorted(required):
            if counts[column] != 1:
                raise ValueError(f"Expected one CSV column named {column!r}, found {counts[column]}.")
        unexpected = sorted(
            column for column in counts if column.startswith("ASM_DrugName_") and column not in required
        )
        if unexpected:
            raise ValueError(f"Current medication columns without a Task 18 label: {', '.join(unexpected)}.")
        positions = {column: index for index, column in enumerate(header)}

        for row in reader:
            if not row:
                continue
            location = f"CSV record ending at line {reader.line_num}"
            if len(row) != len(header):
                raise ValueError(f"{location} has {len(row)} columns. Expected {len(header)}.")
            letter = row[positions[text_column]]
            if not letter.strip():
                skipped += 1
                continue

            for field, columns in label_columns.items():
                labels = []
                for column, label in columns.items():
                    flag = row[positions[column]].strip().casefold()
                    if flag in SELECTED:
                        labels.append(label)
                    elif flag not in UNSELECTED:
                        raise ValueError(f"{location}, column {column!r} must contain a binary flag or be blank.")
                if field != MEDICATION_FIELD and len(labels) > 1:
                    raise ValueError(f"{location} has multiple labels for {field!r}: {', '.join(labels)}.")
                value = labels if field == MEDICATION_FIELD else next(iter(labels), "unknown")
                datasets[field].append({"letter": letter, "gold_output": {field: value}})

    if not datasets["epilepsy_type"]:
        raise ValueError(f"The CSV has no data records with a non-empty cell in column {text_column!r}.")
    return datasets, skipped


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Write three task-style JSON datasets with gold_output from a KCH/GSTT CSV.",
    )
    parser.add_argument("--input", required=True, type=Path, help="KCH/GSTT annotation CSV")
    parser.add_argument("--column", default="letter", help="Exact name of the CSV text column, defaults to letter")
    parser.add_argument(
        "--output-dir", type=Path, default=PROJECT_ROOT / "generated_outputs" / "kch_gstt",
        help="Output directory, defaults to generated_outputs/kch_gstt",
    )
    args = parser.parse_args()
    destinations = {field: args.output_dir / f"{stem}.json" for field, stem in TASK_FILES.items()}

    try:
        if any(path.resolve() == args.input.resolve() for path in destinations.values()):
            raise ValueError("An output file would overwrite the input CSV.")
        datasets, skipped = _read_datasets(args.input, text_column=args.column)
        for destination in destinations.values():
            if destination.is_dir():
                raise ValueError(f"The output file path is a directory: {destination}")
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".kch-gstt-", dir=args.output_dir) as staging_dir:
            for field, destination in destinations.items():
                with (Path(staging_dir) / destination.name).open("w", encoding="utf-8") as output:
                    json.dump(datasets[field], output, ensure_ascii=False, indent=2)
                    output.write("\n")
            for destination in destinations.values():
                (Path(staging_dir) / destination.name).replace(destination)
    except (csv.Error, KeyError, OSError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))

    if skipped:
        print(f"Skipped {skipped} CSV record(s) with empty {args.column!r} cells.", file=sys.stderr)
    for field, destination in destinations.items():
        print(f"Wrote {len(datasets[field])} records to {destination}")


if __name__ == "__main__":
    main()



from harness.adapters.common import config_path


        _with_output_validation_path(stage, pipeline)




def _with_output_validation_path(stage: StageSpec, pipeline: PipelineSpec) -> StageSpec:
    if stage.type != "llm_extractor":
        return stage

    raw = stage.config.get("output_validation", False)
    validation = raw if isinstance(raw, Mapping) else {"enabled": raw}
    if validation.get("enabled") is not True or validation.get("config_path"):
        return stage

    predictions = {str(name) for name in stage.outputs.values()}
    evaluators = [
        candidate
        for candidate in pipeline.stages
        if candidate.type in {"medeval", "evaluator"}
        and str(candidate.inputs.get("predictions", "")) in predictions
    ]
    if len(evaluators) != 1:
        raise ValueError(
            f"llm_extractor stage {stage.id!r} output_validation requires exactly "
            "one downstream evaluator for its prediction artifact; found "
            f"{len(evaluators)}"
        )

    path = config_path(evaluators[0].config, base_dir=pipeline.source_dir)
    return replace(
        stage,
        config={
            **stage.config,
            "output_validation": {**validation, "config_path": str(path)},
        },
    )



from pipeline_runtime.transforms import extraction_only_pipeline as _runtime_extraction_only_pipeline



def extraction_only_pipeline(pipeline: PipelineSpec) -> PipelineSpec:
    """Remove evaluator stages so a saved pipeline can run without references."""

    return replace(
        _runtime_extraction_only_pipeline(pipeline),
        metadata={
            **dict(pipeline.metadata),
            "reuse_mode": "extract_only",
            "original_inputs": list(pipeline.inputs),
        },
    )
