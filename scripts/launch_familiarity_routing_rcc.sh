#!/usr/bin/env bash
# Plan or submit the matched four-week, three-seed H&M routing experiment on RCC.
set -euo pipefail

if [[ $# -gt 1 || (${1:-} != "" && ${1:-} != "--submit") ]]; then
    echo "Usage: bash scripts/launch_familiarity_routing_rcc.sh [--submit]" >&2
    exit 2
fi
submit=${1:-}
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$root"
python=${HM_ROUTING_PYTHON:-"$HOME/hmrec/env/bin/python"}
reference=${HM_ROUTING_REFERENCE:-results/reference}
original=${HM_ROUTING_ORIGINAL:-results/by_week}
reuse=${HM_ROUTING_FINAL_FEATURES:-results/visgate_features}
output=${HM_ROUTING_OUTPUT:-results/familiarity_routing}

plan=$("$python" - "$reference" "$original" "$reuse" <<'PY'
import json
import sys
from datetime import date, timedelta
from pathlib import Path

reference, original, reuse = map(Path, sys.argv[1:])
weeks = ("2020-08-12", "2020-08-26", "2020-09-09", "2020-09-16")
for test in weeks:
    first = None
    for seed in range(3):
        key = f"{test}_s{seed}"
        ref = json.loads((reference / f"{key}.json").read_text())
        windows = [*ref["train_weeks"], ref["val_week"], ref["test_week"]]
        assert ref["test_week"] == test and ref["seed"] == seed and ref["sample"] == 1, key
        assert first is None or windows == first, key
        first = windows
        assert (original / f"{key}.parquet").is_file(), key
    seq_val = (date.fromisoformat(first[0]) - timedelta(days=7)).isoformat()
    for week in [seq_val, *first]:
        path = Path("data/processed/avp") / f"cands_{week}.parquet"
        if not path.is_file():
            raise FileNotFoundError(path)
    cached = all(
        (reuse / f"s{s}_settings.json").is_file()
        and json.loads((reuse / f"s{s}_settings.json").read_text())["export_weeks"] == first
        and json.loads((reuse / f"s{s}_settings.json").read_text())["validation"] == seq_val
        and all((reuse / f"{w}_s{s}_scores.parquet").is_file() for w in first)
        for s in range(3)
    )
    print(test, seq_val, int(cached), *first)
PY
)
if [[ "$submit" == "--submit" ]]; then
    mkdir -p "$output/logs" "$output/jobs"
    exec 9>"$output/jobs/launch.lock"
    flock -n 9 || { echo "A submission is in progress in $output" >&2; exit 1; }
fi

while read -r test seq_val cached weeks; do
    read -r -a export_weeks <<< "$weeks"
    frozen="$output/features/$test"
    if [[ "$cached" == 1 ]]; then
        frozen="$reuse"
        echo "$test uses the archived VisGate scores validated on $seq_val"
    else
        echo "$test trains three VisGate seeds, validates on $seq_val, and exports $weeks"
    fi
    echo "$test fits four matched LightGBM arms across three seeds"
    [[ "$submit" == "--submit" ]] || continue
    job_record="$output/jobs/$test"
    if [[ -s "$job_record.ranking" ]]; then
        echo "$test ranking array already submitted as $(cat "$job_record.ranking")"
        continue
    fi

    dependency=()
    gpu_job=-
    if [[ "$cached" != 1 ]]; then
        printf -v gpu_cmd '%q ' env OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=8 "$python" -u \
            scripts/run_visgate_baseline.py --output "$frozen" --validation "$seq_val" \
            --epochs 20 --patience 5 --export-weeks "${export_weeks[@]}"
        gpu_cmd+='--seed "$SLURM_ARRAY_TASK_ID" --threads "$SLURM_CPUS_PER_TASK"'
        if [[ -s "$job_record.visual" ]]; then
            gpu_job=$(cat "$job_record.visual")
        else
            gpu_job=$(sbatch --parsable --job-name=hm-familiarity-visual --array=0-2 \
                --partition=backfill2 --account=backfill2 --gres=gpu:ada4500:1 \
                --cpus-per-task=8 --mem=35G --time=02:15:00 \
                --output="$output/logs/${test}_visual_%A_%a.log" --wrap="$gpu_cmd")
            printf '%s\n' "$gpu_job" > "$job_record.visual"
        fi
        dependency=(--dependency="aftercorr:${gpu_job%%;*}")
    fi
    printf -v cpu_cmd '%q ' env "PYTHONPATH=$root/src" OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$python" -u \
        scripts/test_familiarity_routing.py --week "$test" --frozen "$frozen" --reference "$reference" \
        --original "$original" --output "$output/folds"
    cpu_cmd+='--seed "$SLURM_ARRAY_TASK_ID" --threads "$SLURM_CPUS_PER_TASK"'
    cpu_job=$(sbatch --parsable --job-name=hm-familiarity-ranking --array=0-2 \
        --partition=genacc_q --account=genacc_q --cpus-per-task=12 --mem=48G --time=02:00:00 \
        "${dependency[@]}" --output="$output/logs/${test}_ranking_%A_%a.log" --wrap="$cpu_cmd")
    printf '%s\n' "$cpu_job" > "$job_record.ranking"
    printf '%s\t%s\t%s\n' "$test" "$gpu_job" "$cpu_job" | tee -a "$output/jobs.tsv"
done <<< "$plan"
