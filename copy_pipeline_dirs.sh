#!/usr/bin/env bash
set -euo pipefail

usage() {
    printf 'Usage  %s SOURCE_DIR [DEST_DIR]\n' "${0##*/}"
    printf 'The default destination is generated_outputs/<source-directory-name> in this repository.\n'
}

if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
    usage
    exit 0
fi

if (( $# < 1 || $# > 2 )); then
    usage >&2
    exit 2
fi

if [[ ! -d "$1" ]]; then
    printf 'Source must be a directory. Got %s.\n' "$1" >&2
    exit 2
fi

repo_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
source_dir=$(realpath -e -- "$1")
destination_dir=$(realpath -m -- "${2:-$repo_dir/generated_outputs/${source_dir##*/}}")

if [[ "$destination_dir" == "$source_dir" || "$destination_dir" == "${source_dir%/}/"* ]]; then
    printf 'Choose a destination outside the source directory %s.\n' "$source_dir" >&2
    exit 2
fi

mkdir -p -- "$destination_dir"

# With --files-from, rsync needs --recursive to copy the selected directory trees.
(
    cd -- "$source_dir"
    find . -type d \( -name versions -o -name generated_configs \) -prune -print0
) | rsync --archive --recursive --relative --from0 --files-from=- -- "$source_dir/" "$destination_dir/"

printf 'Pipeline directories copied to %s.\n' "$destination_dir"
