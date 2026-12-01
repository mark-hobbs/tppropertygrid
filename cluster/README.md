# Remote GPU cluster benchmarks

Run this repository's FP64 Peng–Robinson property grid on a Slurm cluster with
Pyxis/Enroot. The default settings come from the supplied internal cluster
example: account `coreai_modulus_cae`, partition `batch`, QoS `interactive`, one
exclusive node, 32 CPU cores, four GPUs, and one hour. The solver uses one GPU;
extra GPUs are reserved only to retain that allocation policy. ARM64 and x86-64
nodes use native Python environments; do not copy your laptop's `.venv`.

## First run

Copy or clone the **complete repository**, including `uv.lock`, `benchmarks/`
and its fixtures, to shared storage visible from login and compute nodes. From
that checkout on the login node:

```bash
bash cluster/run.sh prepare
bash cluster/run.sh smoke
bash cluster/run.sh bench
```

`prepare` installs the locked CUDA and test dependencies and verifies real GPU
access. It populates the shared uv download cache; every allocation creates its
own environment. `smoke` times a 5 × 5 grid and runs the CUDA correctness tests.
`bench` runs the following in order:

1. Two fresh-process 150 × 150 CUDA benchmarks: empty JIT caches, then the same
   populated caches. In each report, `warmup` measures that process's first call;
   `measurements` contains subsequent warm calls.
2. CUDA timings for side lengths 1, 5, 32, 75 and 150, with CUDA event profiling
   of the largest grid. A side length of 150 means 22,500 TP states.
3. CUDA correctness tests, including near-critical recovery.
4. Serial and parallel CPU timings on the same node and grid sizes.
5. Full-grid validation against the stored Java fixtures and the parallel CPU
   solver. GPU/CPU disagreement or solver failures fail the job. Strict Java
   acceptance is reported separately: the current implementation has 35 known
   differing cells, documented in the repository README.

No Java, Maven, external NeqSim checkout, Docker daemon on the compute node, or
notebook is required. The default image contains Python and uv; CUDA 12 toolkit
libraries are installed through this project's CUDA extra. The host driver must
support those libraries **and the allocated GPU**. A newer GPU may require a
newer toolkit and an intentional dependency/lockfile update.

The default path needs compute-node access to Python package downloads and
registry access for the container import. `prepare` is a connectivity and GPU
check, not an offline runtime export. For restricted compute nodes, use the
prebuilt dependency image below, imported through your approved registry.

## Cluster overrides

```bash
# If this cluster permits reserving a single GPU without an exclusive node:
GPUS=1 EXCLUSIVE=0 CPUS=16 bash cluster/run.sh smoke

SLURM_ACCOUNT_NAME=my_account PARTITION=batch QOS=interactive \
  CPUS=32 HOURS=2 SIZES='5 75 150' REPEATS=7 \
  bash cluster/run.sh bench
```

`HOURS` accepts 1–4, matching the original interactive allocation template.
`SCRATCH_ROOT` defaults to `/raid/scratch/$USER/tppropertygrid` and must exist or
be creatable on the login node and usable on compute nodes. Set it to your
cluster's supported scratch location if necessary. `RESULTS_DIR` overrides the
shared results destination. Paths used in container mounts must not contain
commas or colons.

Slurm calls are synchronous: keep the terminal session alive, for example using
`tmux`. Failures propagate through the log pipeline to the launcher's exit code.

## Results and caches

Each invocation creates a directory in `cluster/results/` containing `run.log`,
Git revision/status, the selected image reference and `metadata.json` (GPU,
architecture, packages, CPU affinity, cache paths and hashes of the source).
Benchmark JSON files preserve the existing benchmark schemas:

- `cuda-cold.json` and `cuda-cached.json`: fresh-process startup comparisons at
  150 × 150. Compare their `warmup.seconds`; compare `measurements` for warm calls.
- `cuda.json`: requested sizes, checksums, wall timings and CUDA event profile.
- `cpu.json` and `parallel.json`: serial and parallel CPU baselines.
- `validation.json`: full Java comparison and the `compiled_cpu` acceptance result.

Dependency installation, hardware discovery, tests and validation are outside
the reported solver timings. CPU and CUDA first-call measurements include JIT
work as applicable; use warm measurements for throughput comparisons. This is
a single-node, single-GPU benchmark; increasing the allocation does not
partition the grid across GPUs or nodes.

Downloaded packages live in `cluster/.state/uv-cache` on shared storage.
Enroot data and per-allocation environments/JIT caches live under
`$SCRATCH_ROOT`. Each allocation starts with empty Numba and CUDA caches to make
the cold/cached comparison repeatable. Scratch directories are retained for
inspection; remove old `job-*` directories when their allocations have ended.
Results and shared dependency state are ignored by Git.

## Prebuilt dependency image

From the repository root on a machine with Docker Buildx, build for the compute
node architecture (`linux/arm64` for Grace, or `linux/amd64` for x86-64):

```bash
docker buildx build --platform linux/arm64 \
  -f cluster/Dockerfile -t REGISTRY/tppropertygrid:cuda12 --push .

# On the cluster; use the image reference syntax supported by Pyxis:
IMAGE='REGISTRY#tppropertygrid:cuda12' bash cluster/run.sh smoke
IMAGE='REGISTRY#tppropertygrid:cuda12' bash cluster/run.sh bench
```

This image contains locked dependencies at `/opt/tpp-venv`. The launcher mounts
the current checkout read-only at `/work` and verifies that its `pyproject.toml`
and `uv.lock` match the image. Rebuild when either changes. No package downloads
are needed at job runtime with this image. Use an immutable image tag or digest
when retaining results for comparison. `UV_IMAGE` is a Docker build argument for
overriding/pinning the base uv image.
