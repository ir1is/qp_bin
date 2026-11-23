#!/bin/bash
# Padobran/PBS. Reuse the existing, working BdG Python environment.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
action=${1:-help}
if [[ "$action" == help ]]; then
    cat <<'HELP'
bash hpc/submit.sh run RUN_ID [prepare options]
bash hpc/submit.sh status RUN_ID
bash hpc/submit.sh analyze RUN_ID
bash hpc/submit.sh submit RUN_ID  # Resume an existing plan after its array ends

The default run preset is hpc: 20 cases, L=[8,12,16,24,32], U/t=[0.5,1,2,3].
Set BDG_PYTHON to an absolute path to an existing Python >=3.10 BdG venv.
HELP
    exit 0
fi
run=${2:?Give a run ID, for example gap-fss-001.}
[[ "$run" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]] || {
    echo "Use letters, digits, underscores or hyphens in the run ID." >&2; exit 2;
}
case "$action" in run|submit|status|analyze) ;; *) echo "Unknown action: $action" >&2; exit 2 ;; esac
export BDG_PYTHON_MODULE=${BDG_PYTHON_MODULE-utils/python/3.12.2}
if [[ -n "$BDG_PYTHON_MODULE" ]]; then
    type module >/dev/null 2>&1 || { echo "Load the cluster module environment first." >&2; exit 2; }
    module load "$BDG_PYTHON_MODULE"
fi
py=${BDG_PYTHON:-}
if [[ -z "$py" ]]; then
    for candidate in .venv/bin/python ../bdg-aa-hpc/.venv/bin/python; do
        if [[ -x "$candidate" ]]; then py=$candidate; break; fi
    done
fi
if [[ -z "$py" || ! -x "$py" ]]; then
    echo "Set BDG_PYTHON to the absolute path of your existing BdG venv Python." >&2
    echo 'Example: export BDG_PYTHON=/beegfs/home/imatkovi/projects/bdg-aa-hpc/.venv/bin/python' >&2
    exit 2
fi
# Preserve the venv path: resolving its Python symlink would lose the venv.
py="$(cd "$(dirname "$py")" && pwd)/$(basename "$py")"
[[ "$py" != *","* && "$py" != *" "* ]] || {
    echo "PBS -v requires a Python path without commas or spaces." >&2; exit 2;
}
"$py" -c 'import sys; sys.exit(0 if sys.version_info >= (3,10) else "Python >=3.10 is required; use the existing BdG venv.")'
"$py" clean_gap_fss.py check-env
mkdir -p logs runs
dir="runs/$run"
case "$action" in
    status)
        "$py" clean_gap_fss.py status --run-dir "$dir"
        exit 0
        ;;
    analyze)
        "$py" clean_gap_fss.py status --run-dir "$dir" --require-complete
        job=$(qsub -q cpu -l select=1:ncpus=1:mem=4gb -l walltime=00:20:00 \
            -v "GAP_RUN=$run,GAP_ACTION=analyze,GAP_THREADS=1,BDG_PYTHON=$py,BDG_PYTHON_MODULE=$BDG_PYTHON_MODULE" \
            hpc/worker.pbs)
        printf '%s\n' "$job" | tee -a "$dir/submissions.txt"
        echo "After this analysis job finishes: ls runs/$run/analysis/"
        exit 0
        ;;
    run)
        command -v qsub >/dev/null || { echo "qsub is unavailable." >&2; exit 2; }
        "$py" clean_gap_fss.py prepare --preset hpc --run-dir "$dir" "${@:3}"
        ;;
esac
count=$("$py" clean_gap_fss.py count --run-dir "$dir")
concurrency=${BDG_CONCURRENCY:-2}
threads=${BDG_THREADS:-4}
[[ "$concurrency" =~ ^[1-9][0-9]*$ && "$threads" =~ ^[1-9][0-9]*$ ]] || {
    echo "BDG_CONCURRENCY and BDG_THREADS must be positive integers." >&2; exit 2;
}
job=$(qsub -q cpu -J "1-${count}%${concurrency}" \
    -l "select=1:ncpus=$threads:mem=8gb" -l walltime=02:00:00 \
    -v "GAP_RUN=$run,GAP_ACTION=case,GAP_THREADS=$threads,BDG_PYTHON=$py,BDG_PYTHON_MODULE=$BDG_PYTHON_MODULE" \
    hpc/worker.pbs)
printf '%s\n' "$job" | tee -a "$dir/submissions.txt"
echo "Status: bash hpc/submit.sh status $run"
echo "After the array finishes: bash hpc/submit.sh analyze $run"
