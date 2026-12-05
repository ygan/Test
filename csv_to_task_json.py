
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


from harness.progress import (
    ProgressEvent,
    create_terminal_progress_reporter,
    ensure_progress_reporter,
)

parser.add_argument(
        "--progress",
        choices=("auto", "live", "plain", "off"),
        default="auto",
        help="Progress on stderr. auto uses a live line in terminals and throttled lines in logs.",
    )

progress = ensure_progress_reporter(
        create_terminal_progress_reporter(mode=args.progress, stage_timing=True)
    )
    progress.emit(
        ProgressEvent(kind="task_start", pipeline_version=run_version, message="Loading dataset")
    )
    try:
        dataset = load_pipeline_dataset(
            pipeline,
            args.dataset,
            text_key=args.text_key,
            reference_key=args.reference_key,
            require_references=not args.no_eval,
        )
        result = ExperimentRunner(args.output_root, progress=progress).run(
            pipeline,
            raw_documents=dataset.raw_documents,
            references=None if args.no_eval else dataset.references,
        )
    except (Exception, KeyboardInterrupt) as exc:
        progress.emit(ProgressEvent(kind="error", message=f"Reuse stopped ({type(exc).__name__})"))
        raise
    progress.emit(
        ProgressEvent(kind="task_end", pipeline_version=run_version, message="Reuse complete")
    )















from __future__ import annotations

import sys
from datetime import datetime, timedelta
from math import ceil
from threading import Lock
from time import monotonic, time
from typing import TextIO

from .events import ProgressEvent
from .reporter import NullProgressReporter, ProgressReporter


_PERMANENT_KINDS = {
    "task_start",
    "task_end",
    "phase_end",
    "batch_ready",
    "attempt_end",
    "warning",
    "error",
}
_LIVE_KINDS = {
    "phase_start",
    "phase_progress",
    "stage_start",
    "stage_progress",
    "attempt_start",
}
_STAGE_MILESTONES = {"stage_start", "stage_end"}


class TerminalProgressReporter(ProgressReporter):
    """Render progress as one live TTY line or throttled plain log lines."""

    def __init__(
        self,
        *,
        mode: str = "auto",
        stream: TextIO | None = None,
        min_interval: float = 10.0,
        verbose: bool = False,
        stage_timing: bool = False,
    ):
        if mode not in {"auto", "live", "plain"}:
            raise ValueError("Terminal progress mode must be auto, live, or plain")
        if min_interval < 0:
            raise ValueError("Progress min_interval must be at least 0")
        self.stream = stream or sys.stderr
        self.live = mode == "live" or (
            mode == "auto" and bool(getattr(self.stream, "isatty", lambda: False)())
        )
        self.min_interval = float(min_interval)
        self.verbose = bool(verbose)
        self.stage_timing = stage_timing
        self._lock = Lock()
        self._visible_width = 0
        self._last_plain_update: float | None = None
        self._stage_started_at: float | None = None

    def emit(self, event: ProgressEvent) -> None:
        if event.kind == "phase_skip" and not self.verbose:
            return
        timed_progress = self.stage_timing and event.kind == "stage_progress"
        text = _format_event(event, compact_stage=timed_progress)
        if not text:
            return
        with self._lock:
            if self.stage_timing and event.kind in _STAGE_MILESTONES:
                self._stage_started_at = None
            if timed_progress:
                estimate = self._stage_estimate(event)
                if estimate:
                    text = f"{text} | {estimate}"
            if self.live:
                self._emit_live(event, text)
            else:
                self._emit_plain(event, text)

    def _stage_estimate(self, event: ProgressEvent) -> str | None:
        current, total = event.current, event.total
        if current is None or total is None or current >= total:
            return None
        now = monotonic()
        if current == 0 or self._stage_started_at is None:
            self._stage_started_at = now
            return "estimating ETA"

        elapsed = now - self._stage_started_at
        remaining = max(1, ceil(elapsed * (total - current) / current))
        finish = datetime.fromtimestamp(time() + remaining)
        return f"~{timedelta(seconds=remaining)} left, ETA {finish:%H:%M:%S}"

    def _emit_live(self, event: ProgressEvent, text: str) -> None:
        if (
            event.kind in _PERMANENT_KINDS
            or (self.stage_timing and event.kind in _STAGE_MILESTONES)
            or event.kind == "phase_skip"
            or event.status == "failed"
        ):
            self._clear_live_line()
            self.stream.write(f"{_prefix(event)} {text}\n")
            self.stream.flush()
            return
        if event.kind in _LIVE_KINDS:
            rendered = f"{_prefix(event)} {text}"
            padding = " " * max(0, self._visible_width - len(rendered))
            self.stream.write(f"\r{rendered}{padding}")
            self.stream.flush()
            self._visible_width = len(rendered)

    def _emit_plain(self, event: ProgressEvent, text: str) -> None:
        if event.kind in _STAGE_MILESTONES:
            if not self.stage_timing and event.status != "failed":
                return
        elif event.kind in {"phase_progress", "stage_progress"}:
            now = monotonic()
            complete = (
                event.current is not None
                and event.total is not None
                and event.current >= event.total
            )
            if self.stage_timing and event.kind == "stage_progress" and event.current == 0:
                self._last_plain_update = None
            elif (
                not complete
                and self._last_plain_update is not None
                and now - self._last_plain_update < self.min_interval
            ):
                return
            else:
                self._last_plain_update = now
        elif event.kind not in _PERMANENT_KINDS | {
            "phase_start",
            "attempt_start",
            "phase_skip",
        }:
            return
        self.stream.write(f"{_prefix(event)} {text}\n")
        self.stream.flush()

    def _clear_live_line(self) -> None:
        if self._visible_width <= 0:
            return
        self.stream.write("\r" + (" " * self._visible_width) + "\r")
        self._visible_width = 0


def create_terminal_progress_reporter(
    *,
    mode: str = "auto",
    stream: TextIO | None = None,
    min_interval: float = 10.0,
    verbose: bool = False,
    stage_timing: bool = False,
) -> ProgressReporter:
    if mode == "off":
        return NullProgressReporter()
    return TerminalProgressReporter(
        mode=mode,
        stream=stream,
        min_interval=min_interval,
        verbose=verbose,
        stage_timing=stage_timing,
    )


def _prefix(event: ProgressEvent) -> str:
    if event.kind in {"warning", "error"} or event.status == "failed":
        return "[error]"
    if event.kind in {"task_end", "phase_end", "attempt_end", "stage_end"}:
        return "[done]"
    if event.kind == "phase_skip":
        return "[skip]"
    if event.kind in {"task_start", "phase_start", "attempt_start", "stage_start"}:
        return "[start]"
    return "[progress]"


def _format_event(event: ProgressEvent, *, compact_stage: bool = False) -> str:
    parts: list[str] = []
    if event.pipeline_mode:
        parts.append(event.pipeline_mode)
    if event.epoch is not None:
        if event.max_epochs is not None:
            parts.append(f"epoch {event.epoch}/{event.max_epochs}(max)")
        else:
            parts.append(f"epoch {event.epoch}")
    if event.phase:
        parts.append(event.phase.upper())
    if event.stage_id:
        parts.append(event.stage_id if compact_stage else f"stage={event.stage_id}")
    if event.batch is not None:
        parts.append(f"batch={event.batch}")
    if event.attempt is not None:
        if event.max_attempts is not None:
            parts.append(f"attempt={event.attempt}/{event.max_attempts}")
        else:
            parts.append(f"attempt={event.attempt}")
    if event.current is not None:
        if event.total is not None:
            count = f"{event.current}/{event.total}"
            if compact_stage and event.total > 0:
                count += f" ({event.current / event.total:.0%})"
            parts.append(count)
        else:
            parts.append(str(event.current))
    if event.pipeline_version and not compact_stage:
        parts.append(event.pipeline_version)
    if event.status and event.status not in {"running", "completed"}:
        parts.append(event.status)
    if event.message and not compact_stage:
        parts.append(event.message)
    return " | ".join(parts)
