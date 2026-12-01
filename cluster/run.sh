#!/usr/bin/env bash
# Run from any directory; the complete checkout must be on shared cluster storage.
set -euo pipefail

usage() {
    cat >&2 <<'USAGE'
Usage: bash cluster/run.sh {prepare|smoke|bench}

prepare  Resolve the locked environment and verify GPU access on a compute node.
smoke    Run CUDA correctness tests and a 5 x 5 timing.
bench    Run cold/cached CUDA timings, CPU baselines and full-grid validation.

Overrides: IMAGE, SLURM_ACCOUNT_NAME, PARTITION, QOS, HOURS, CPUS, GPUS,
           EXCLUSIVE (0 or 1), SCRATCH_ROOT, RESULTS_DIR, SIZES, REPEATS.
USAGE
    exit 2
}

worker() {
    local mode=$1
    # Each allocation gets its own environment and JIT caches. Only uv downloads
    # are shared, so concurrent jobs cannot replace one another's environments.
    local work
    work=$(mktemp -d "/scratch/job-${SLURM_JOB_ID}.XXXXXXXX")
    export TMPDIR="$work/tmp"
    export UV_CACHE_DIR=/state/uv-cache
    export UV_PROJECT_ENVIRONMENT="$work/venv"
    export NUMBA_CACHE_DIR="$work/numba-cache"
    export CUDA_CACHE_PATH="$work/cuda-cache"
    export NUMBA_NUM_THREADS="$SLURM_CPUS_PER_TASK"
    export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
    export OPENBLAS_NUM_THREADS=1
    export PYTHONDONTWRITEBYTECODE=1
    export PYTHONPATH=/work
    export LC_ALL=C
    unset NUMBA_ENABLE_CUDASIM
    mkdir -p "$TMPDIR" "$NUMBA_CACHE_DIR" "$CUDA_CACHE_PATH"
    cd /work

    local python
    if [[ -x /opt/tpp-venv/bin/python ]]; then
        # Refuse to benchmark different dependencies from the mounted checkout.
        sha256sum -c /opt/tpp-dependencies.sha256
        python=/opt/tpp-venv/bin/python
    else
        uv sync --locked --python python3.12 --extra cuda --extra test --no-install-project
        python="$UV_PROJECT_ENVIRONMENT/bin/python"
    fi

    "$python" /work/cluster/worker.py "$mode" --results /results \
        --sizes "$SIZES" --repeats "$REPEATS"
}

submit() {
    local mode=$1
    local threads=${CPUS:-32}
    local gpus=${GPUS:-4}
    local hours=${HOURS:-1}
    local exclusive=${EXCLUSIVE:-1}
    [[ $threads =~ ^[1-9][0-9]*$ && $gpus =~ ^[1-9][0-9]*$ &&
       $hours =~ ^[1-4]$ && $exclusive =~ ^[01]$ ]] || usage
    export SIZES=${SIZES:-'1 5 32 75 150'}
    export REPEATS=${REPEATS:-3}
    [[ $SIZES =~ ^[1-9][0-9]*(\ [1-9][0-9]*)*$ &&
       $REPEATS =~ ^[1-9][0-9]*$ ]] || usage

    local root state scratch results output image
    root=$(cd "$(dirname "$0")/.." && pwd -P)
    # Shared dependency downloads survive placement on a different node.
    state="$root/cluster/.state"
    scratch=${SCRATCH_ROOT:-"/raid/scratch/$USER/tppropertygrid"}
    results=${RESULTS_DIR:-"$root/cluster/results"}
    mkdir -p "$state" "$scratch" "$results"
    state=$(cd "$state" && pwd -P)
    scratch=$(cd "$scratch" && pwd -P)
    results=$(cd "$results" && pwd -P)
    output=$(mktemp -d "$results/$mode.XXXXXXXX")
    image=${IMAGE:-docker.io#astral/uv:python3.12-bookworm-slim}

    export ENROOT_CACHE_PATH="$scratch/enroot/cache"
    export ENROOT_DATA_PATH="$scratch/enroot/data"
    export ENROOT_TEMP_PATH="$scratch/enroot/tmp"
    mkdir -p "$ENROOT_CACHE_PATH" "$ENROOT_DATA_PATH" "$ENROOT_TEMP_PATH"

    if command -v git >/dev/null && git -C "$root" rev-parse HEAD > "$output/git.txt"; then
        git -C "$root" status --short >> "$output/git.txt"
    fi
    printf '%s\n' "$image" > "$output/image.txt"

    local allocation=(
        --account "${SLURM_ACCOUNT_NAME:-coreai_modulus_cae}"
        --partition "${PARTITION:-batch}"
        --qos "${QOS:-interactive}"
        --nodes 1 --ntasks 1 --cpus-per-task "$threads" --cpu-bind=cores
        --gpus-per-node "$gpus" --time "$hours:00:00"
        --job-name "tppropertygrid-$mode"
    )
    if [[ $exclusive == 1 ]]; then
        allocation+=(--exclusive)
    fi
    printf 'Image: %s\nResults: %s\nSlurm:' "$image" "$output"
    printf ' %q' "${allocation[@]}"
    printf '\n'

    srun "${allocation[@]}" \
        --container-image "$image" \
        --container-mounts "$root:/work:ro,$state:/state:rw,$scratch:/scratch:rw,$output:/results:rw" \
        --container-workdir /work \
        --container-env SIZES,REPEATS \
        bash /work/cluster/run.sh --worker "$mode" \
        2>&1 | tee "$output/run.log"
}

case ${1:-} in
    --worker)
        [[ $# == 2 && $2 =~ ^(prepare|smoke|bench)$ ]] || usage
        worker "$2"
        ;;
    prepare|smoke|bench)
        [[ $# == 1 ]] || usage
        submit "$1"
        ;;
    *) usage ;;
esac
