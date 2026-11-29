#!/usr/bin/env bash

# Restart with Bash when the script is invoked through sh.
if [ -z "${BASH_VERSION:-}" ]; then
    exec bash -- "$0" "$@"
fi

set -euo pipefail

usage() {
    printf 'Usage  %s SOURCE_DIR [DEST_DIR]\n' "${0##*/}"
    printf 'Copy runtime versions and extractor directories with their relative paths.\n'
    printf 'The default destination is generated_outputs/<source-directory-name> in this repository.\n'
}

runtime_paths() {
    local directory pipeline_file task_dir version_dir
    local sft_config_path="^[[:space:]]*(config_path|api_config_path|merge_config_path|vllm_config_path):[[:space:]]*[\"']?(.*/)?sft/"

    find . -type d \( -name sft -o -name dev_set_runs -o -name stages \
        -o -name revision_validation -o -name feedback_batches -o -name task_state -o -name logs \) -prune -o \
        -type d \( -name versions -o -name extractor \) -prune -print0 |
        while IFS= read -r -d '' directory; do
            if [[ ${directory##*/} == extractor ]]; then
                printf '%s\0' "$directory"
                continue
            fi

            task_dir=${directory%/versions}
            for pipeline_file in "$directory"/*/pipeline.yaml; do
                [[ -f "$pipeline_file" ]] || continue
                version_dir=${pipeline_file%/pipeline.yaml}
                if [[ -d "$task_dir/sft/${version_dir##*/}/extractor" ]] ||
                    grep -Eq "$sft_config_path" "$pipeline_file"; then
                    printf 'Skipping SFT pipeline %s.\n' "$version_dir" >&2
                    continue
                fi
                printf '%s\0' "$version_dir"
            done
        done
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
    runtime_paths
) | rsync --archive --recursive --relative --from0 --files-from=- \
    --exclude='sft/' --exclude='dev_set_runs/' --exclude='stages/' \
    --exclude='revision_validation/' --exclude='feedback_batches/' \
    --exclude='task_state/' --exclude='logs/' --exclude='run.json' \
    --include='feedback/report.json' --exclude='feedback/*' \
    -- "$source_dir/" "$destination_dir/"

printf 'Pipeline directories copied to %s.\n' "$destination_dir"
