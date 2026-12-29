#!/usr/bin/env bash
# Full K=1 campaign. The LD matrices alone require 224 GB.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export PYTHONPATH=".:src${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1

study=results/studies/M2.0_stress_benchmark
scripts=analysis/milestones/M2.0_stress_benchmark
shards="${1:-1}"
[[ "$shards" =~ ^[1-9][0-9]*$ ]] || { echo "Expected a positive shard count" >&2; exit 2; }
command -v bcftools >/dev/null
python -m concord.cli verify --backends
mkdir -p results/work "$study/results"
python -m workflow.data.prepare_metadata
python -m workflow.data._bulk_download_blocks --prefixes "$study/manifest_prefixes.txt" \
  --verify-against data/ukbb_ld/provenance.m2.csv
python -m workflow.data.acquire_1000g panel
python -m workflow.data.build_oos_ld build --manifest "$study/manifest.json"

pids=()
for ((i=0; i<shards; i++)); do
  python "$scripts/run_stress_grid.py" --manifest "$study/manifest.json" \
    --results-dir "$study/results" --reps 50 --shard "$i/$shards" \
    > "results/work/grid-$i-of-$shards.log" 2>&1 &
  pids+=($!)
done
failed=0
for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
if ((failed)); then echo "Grid failed. See results/work/grid-*.log" >&2; exit 1; fi

python "$scripts/evaluate_g2.py" --results-dir "$study/results" --reps 50 \
  --out results/work/g2_results.json
python "$scripts/evaluate_g2.py" --results-dir "$study/results" --reps 50 \
  --complete-case --out results/work/g2_results_complete_case.json
