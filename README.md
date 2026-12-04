# NeqSim TP property grid

This repository contains an offline FP64 Python implementation of the 20-component classic Peng–Robinson well-fluid benchmark from NeqSim 3.30.0. It includes a pinned Java reference, compiled serial and parallel CPU solvers, and a Numba CUDA backend for the full grid.

## NeqSim source map

The Python packages follow the Java package names used by the benchmark. The table maps each calculation to its implementation in the port. [NeqSim 3.30.0 Java sources](https://repo.maven.apache.org/maven2/com/equinor/neqsim/neqsim/3.30.0/neqsim-3.30.0-sources.jar)

| NeqSim source under `neqsim` | Python source under `tppropertygrid` |
| --- | --- |
| `thermo.system.SystemPrEos`, `SystemThermo` | [Fluid state and property getters](tppropertygrid/thermo/system.py) |
| `thermo.phase.PhasePrEos`, `PhaseSrkEos`, `PhaseEos`, `thermo.component.ComponentPR` | [Phase EOS, fugacity and caloric properties](tppropertygrid/thermo/phase.py) |
| `thermo.mixingrule.EosMixingRuleHandler` | [Classic Peng–Robinson mixing](tppropertygrid/thermo/mixingrule.py) |
| `thermodynamicoperations.ThermodynamicOperations` | [TP operation and batch entry point](tppropertygrid/thermodynamicoperations/operations.py) |
| `thermodynamicoperations.flashops.TPflash`, `Flash`, `RachfordRice` | [TP flash](tppropertygrid/thermodynamicoperations/flashops/tp_flash.py), [stability trials](tppropertygrid/thermodynamicoperations/flashops/stability.py), [material balance](tppropertygrid/thermodynamicoperations/flashops/rachford_rice.py) |
| `mathlib.linearalgebra.EjmlLinearAlgebra` | [Dense linear solve for Newton corrections](tppropertygrid/mathlib/linearalgebra.py) |
| `physicalproperties.methods.commonphasephysicalproperties` | [PFCT viscosity and thermal conductivity](tppropertygrid/physicalproperties/methods/commonphasephysicalproperties/pfct.py) |
| `physicalproperties.methods.gasphysicalproperties.diffusivity.Diffusivity` | [Gas binary diffusion](tppropertygrid/physicalproperties/methods/gasphysicalproperties/diffusivity.py) |
| `physicalproperties.methods.liquidphysicalproperties` | [Siddiqi–Lucas diffusion](tppropertygrid/physicalproperties/methods/liquidphysicalproperties/diffusivity.py) and [pure-component viscosity](tppropertygrid/physicalproperties/methods/liquidphysicalproperties/viscosity.py) |
| `physicalproperties.system.PhysicalProperties` | [Phase diffusion matrix assembly](tppropertygrid/physicalproperties/system.py) |

The CPU and CUDA backends use the same scalar EOS and transport equations. [CUDA equation bindings](tppropertygrid/cuda/equations.py)

## Run the CPU port

```sh
uv run --extra test pytest -q
```

```python
from tppropertygrid import evaluate_tp_batch, load_model, property_grid

checksum = property_grid(pressures=5, temperatures=5)
grid = property_grid(pressures=7, temperatures=3, diagnostics=True, backend="parallel")
gpu_checksum = property_grid(backend="cuda")
batch = evaluate_tp_batch(load_model(), [280., 380.], [40., 150.])
```

`property_grid` uses temperature-major order, including the grid endpoints. The property columns are density (kg/m³), enthalpy (kJ/kg), entropy and Cp (kJ/(kg K)), viscosity (cP), conductivity (W/(m K)), and sound speed (m/s). The result also holds phase count, identity, fractions, composition, Z, iteration count, status, and auxiliary diagnostics.

`evaluate_tp_batch` broadcasts its K and bar-absolute inputs to a common shape. It returns the results at the original indices. The phase axis has two slots. Gas is encoded as 0, oil as 1, and an inactive slot as −1. `BatchResult.checksum` reports the index and cause of a solver failure.

The Python fluid has the same state lifecycle as the NeqSim benchmark. Set its temperature and pressure, call `tp_flash()` to solve the equilibrium, then call `init_properties()` before reading mixture properties. Setting a temperature or pressure invalidates the previous calculation.

```python
from tppropertygrid import SystemPrEos, ThermodynamicOperations, load_model

fluid = SystemPrEos(load_model())
ops = ThermodynamicOperations(fluid)
fluid.set_temperature(280.0)
fluid.set_pressure(40.0)
ops.tp_flash()
fluid.init_properties()
density = fluid.get_density("kg/m3")
phase = fluid.get_phase(0)
```

The getters accept the units used in the Java benchmark. The setters also accept broadcastable arrays, so `property_grid` can use the same lifecycle for a batch. Each Python state starts independently. Use `fluid.get_result()` for the full batch or the stateless `evaluate_tp_batch` convenience function. A phase view exposes its label, mole fraction `beta`, composition and compressibility factor `z`.

## Java and Python benchmark notebook

The notebook compares the pinned Java JMH benchmark with the serial CPU, parallel CPU and CUDA Python backends. Set `pressures` and `temperatures` in the configuration cell to change the grid used for timings, checksums and phase maps. Both default to 150. [Benchmark notebook](benchmark.ipynb)

To rerun it, set `JAVA_HOME` to Java 17 or make Java 17 available at `reference-output/java17` or on `PATH`. Place the pinned benchmark JAR at `reference-output/benchmarks.jar` or pass its path to `JavaBenchmark(jar=...)` in the notebook. To build the JAR, install Git and Maven and check out the pinned benchmark from the repository root.

```sh
git clone https://github.com/equinor/neqsim-benchmark.git neqsim-benchmark
git -C neqsim-benchmark checkout --detach 300ee17e2bb9fe0c811e7a12e15a178c1f1f3b76
```

The runner builds from that checkout when the default JAR is absent or when you set `jar=None`. At other resolutions, the Java runner compiles a small JMH entry point that calls the same NeqSim grid function with the selected dimensions. This requires a Java 17 JDK, including `javac`. The runner reuses the JMH 1.37 annotation processor from the local Maven repository (`MAVEN_REPOSITORY` overrides its location), or downloads it directly from Maven Central, verifies its checksum, and caches it in `reference-output/jmh`. Maven is only needed to build the reference JAR. For offline custom-size runs, populate the processor cache first. Launch JupyterLab from the repository root and run all cells.

```sh
uv sync --extra notebook --extra cuda
uv run --no-sync jupyter lab benchmark.ipynb
```

For a CPU-only run, sync with `uv sync --extra notebook` and remove `"cuda"` from `python_backends` in the notebook. Allow several minutes for the Java runs.

For a Python-only phase diagram, set `run_java = False` in the notebook's configuration cell, then run the configuration and plot cells. Set `show_mismatches=False` in the plot cell to hide the phase mismatch circles when comparing Java and Python.

## Git hook

Install the Black pre-commit hook once per checkout.

```sh
uv tool install pre-commit
pre-commit install --install-hooks
```

Black formats staged Python files before each commit. If it changes a file, review and stage the formatting changes, then retry the commit.

## Java reference and differential checks

```sh
git clone https://github.com/equinor/neqsim-benchmark.git
git -C neqsim-benchmark checkout 300ee17e2bb9fe0c811e7a12e15a178c1f1f3b76
uv run --extra test benchmarks/run.sh neqsim-benchmark
uv run python -m benchmarks.validate_port benchmarks/fixtures/5x5.npz
NUMBA_NUM_THREADS=2 uv run python -m benchmarks.validate_port benchmarks/fixtures/150x150.npz --backend parallel
```

Regeneration requires Java 17, Maven, and the Python test dependencies. The script runs the original single-thread JMH benchmark separately from the exporter. The compressed fixtures include the serial phase map and detailed phase diagnostics. The full-grid composition array lives in `150x150-composition.npz` beside `150x150.npz` to fit the remote's file limit. The validation and benchmark tools load both archives together. The model pack records hashes of the release JAR and component and interaction data. [Model pack](tppropertygrid/data/model-v1.json) · [Java phase map](benchmarks/results/java-phase-map.png)

The exported 22,500 contributions sum in Java order to **93702.16445978255**, exactly the uninstrumented Java checksum. The 5 × 5 Java sweep agrees across the tested initialization modes. The cold-start export clones an unflashed fluid for each cell. On the smoke grid, its raw export is identical to constructing the fixture anew for each cell. On the full grid, the phase count agrees everywhere. All three alternative traversal modes breach at least one numerical tolerance at index **[41, 101]**, 299.9285 K and 169.7852 bar. The gas fraction is about 5.18 × 10⁻⁷ in the serial sweep, 0.559 after a cold start, 0.441 after a row reset, and 3.60 × 10⁻⁸ in the reversed pressure sweep. Replaying the serial prefix reproduced the original result. Strict Java parity requires preserving the affected predecessor sequence or agreeing on a canonical near-critical endpoint. [History comparison](benchmarks/results/150x150-history.json) · [Exact predecessor replay](benchmarks/results/java-run.json)

The forked Java benchmark averaged **40.58 s/grid** over three local measurements on one physical AMD EPYC 7R32 core. JFR attributed 4,460 of 4,841 execution samples to flash or stability. This is a local CPU baseline. [JMH data](benchmarks/results/jmh-local.json) · [JFR summary](benchmarks/results/java-sampling.json)

## Full CUDA grid

```sh
uv run --extra cuda --extra test pytest -q
NUMBA_NUM_THREADS=2 uv run --extra cuda python -m benchmarks.validate_port benchmarks/fixtures/150x150.npz --backend cuda --compare-cpu
uv run --extra cuda python -m benchmarks.benchmark_cpu --backend cuda --cuda-profile
```

The `cuda` extra installs the CUDA 12 compiler and runtime libraries through uv. Use `backend="cuda"` with either `property_grid` or `evaluate_tp_batch`. The CUDA backend accepts the 20-component classic PR model and requires an accessible CUDA device and compatible NVIDIA driver for nonempty batches. It prepares temperature-dependent PR mixing matrices, runs TP flash and stability with private state scratch, evaluates caloric properties, PFCT transport and binary diffusion, and assembles all seven mixture properties on the device. The scalar API reads back the contributions and status flags, then sums the contributions in Java order. Diagnostic calls also read back the phase and auxiliary arrays.

All 22,500 benchmark states finished on the A10G with zero unresolved failures and zero CPU fallback. The strict comparison with the parallel CPU solver passed at every cell. The CUDA checksum is **93704.1327317426**, within **1.9 × 10⁻¹⁰** of the CPU checksum. Strict Java acceptance still flags the same 35 cells as the CPU solver. The standalone CUDA solver uses independent state initialization. The Java sweep's history-dependent cell still needs to be reconciled for strict Java parity. [Full-grid acceptance and CPU comparison](benchmarks/results/cuda-full-acceptance.json) · [Java property differences](benchmarks/results/150x150-cuda-java.png)

The warm 150 × 150 CUDA checksum call took **0.89 s** at the median of three measurements. The original uncached first call took **61.4 s**, including context creation and JIT compilation. The separate CUDA event profile recorded **959 ms** in flash and **12.6 ms** in phase property evaluation. [Timing and memory breakdown](benchmarks/results/cuda-full-times.json)

The full-grid kernels use Numba's on-disk cache. A fresh process can reuse kernels compiled on a compatible device and software stack when its cache directory is writable and retained. Kernel cache keys include the package source revision, so edits to the shared equations trigger recompilation. In a fresh-process comparison on the A10G, the first full grid took **55.6 s** with an empty cache and **1.64 s** with the cache populated. Both calls returned the same checksum. [Startup measurements](benchmarks/results/cuda-cache-startup.json) To measure an empty-cache run without affecting an existing cache, set `NUMBA_CACHE_DIR` to a new temporary directory for the benchmark.

## Future Optimisations

The A10G profile attributes about **98% of the recorded CUDA stage time** on
the 150 × 150 grid to `flash_kernel`. The changes below target that kernel.
Potential speedups still need to be measured on a GPU. [CUDA event timings](benchmarks/results/cuda-full-times.json#L125)

1. **Exploit sparse Peng–Robinson binary interactions.** The fugacity calculation
   evaluates a dense 20 × 20 attraction matrix-vector product. The bundled model
   has 122 nonzero binary interaction coefficients out of 400. Compute the
   ideal-mixing contribution with one dot product, then apply the sparse
   corrections. A local numerical check across all 37,185 active fixture phases
   found a maximum relative difference of 1.2 × 10⁻¹⁵ in the matrix-vector
   product. The changed summation order still needs full flash validation.
   [Fugacity calculation](tppropertygrid/thermo/phase.py#L159) · [Mixing matrix construction](tppropertygrid/cuda/grid_kernels.py#L28)
2. **Reuse solver evaluations.** Carry the accepted gradient from the
   tangent-plane-distance line search into the next iteration to save an EOS
   evaluation. Pass the initial Wilson K values and Rachford–Rice solution into
   the first split residual, which currently recomputes them. The Wilson
   estimates bracketed a split for 20,645 of the 22,500 benchmark states in a
   local calculation. [Line search](tppropertygrid/cuda/flash.py#L352) · [Wilson initialisation](tppropertygrid/cuda/flash.py#L473) · [Split residual](tppropertygrid/cuda/flash.py#L112)
3. **Move expensive recovery into a second kernel.** Try compacting the states
   that need recovery into a second launch and writing their results back at
   their original grid indices. In a local parallel CPU run, 342 states exceeded
   500 iterations, accounted for 18% of recorded iterations and appeared in 117
   of 704 contiguous 32-state groups. Use GPU counters to check warp imbalance
   and whether the common path uses fewer registers and less local memory.
   [Stability recovery](tppropertygrid/cuda/flash.py#L426) · [A10G kernel resource usage](benchmarks/results/cuda-full-times.json#L137)
4. **Reduce the cost of Newton Jacobians.** The split Jacobian rebuilds 20
   residuals, each evaluating the EOS for both phases. For the stability
   Jacobian, a perturbation changes one unnormalised component, so the
   matrix-vector product can reuse the base product and one matrix column.
   Measure how often Newton runs before investing in an analytic Jacobian.
   [Split Newton](tppropertygrid/cuda/flash.py#L143) · [Stability Newton](tppropertygrid/cuda/flash.py#L275)

Benchmark the sparse EOS calculation and reused solver evaluations independently
on the same GPU. Compare the warm end-to-end median and `flash_kernel` duration.
Keep FP64 and the existing convergence criteria, then check full-grid CPU
parity, solver status and the near-critical recovery cases.
[Full-grid validation](benchmarks/validate_port.py#L116) · [Near-critical tests](tests/test_cuda_grid.py#L78)

## CUDA phase evaluation

```sh
uv run --extra cuda --extra test pytest tests/test_cuda_phase.py -q
NUMBA_ENABLE_CUDASIM=1 uv run --extra cuda --extra test pytest tests/test_cuda_phase.py -q
uv run --extra cuda python -m benchmarks.benchmark_cuda_phase
```

The CUDA kernel evaluates Z and log fugacity coefficients for supplied compositions, with one thread per phase state and fast math disabled. Both CUDA tests passed on the host NVIDIA A10G. With prescribed root branches, the kernel matched Z for all **37,185 active phases** from the Java grid within **4.03 × 10⁻¹³**. The largest absolute log-fugacity difference from the CPU evaluator was **3.09 × 10⁻¹³**. The diagnostic inputs were renormalized, with a maximum original composition-sum error of 4.25 × 10⁻¹². Launches with 64 and 128 threads per block returned bitwise identical arrays.

On generated inputs, the median time for 22,500 prescribed phases was **1.75 ms** between CUDA events with resident buffers and **6.88 ms** for the synchronous call including transfers. Strict Java parity and NeqSim caller integration remain open. [A10G validation and timing samples](benchmarks/results/a10g-phase.json)

A same-host comparison timed the CPU and A10G on the same generated phase inputs. At 22,500 phases, the two-thread CPU process medians ranged from **7.84 to 13.36 ms**, and the synchronous GPU medians ranged from **6.68 to 8.48 ms**. The paired wall-time speedups across three fresh processes ranged from **1.16× to 1.58×**. The CPU rebuilt one mixing matrix per temperature on each call and reused it across pressures. [Paired CPU and A10G samples](benchmarks/results/a10g-phase-cpu-comparison.json)

## Full-grid CPU acceptance

The parallel CPU run returned all 22,500 states with zero unresolved solver failures. The strict Java comparison flags 35 cells. Thirty agree after exchanging the gas and oil labels. Two differ in phase count, and three more differ in the equilibrium split, including the history-dependent cell. All seven mixture properties pass at 22,497 cells. The CPU checksum is 93704.13273174241, a difference of about 1.9683 against a tolerance budget of 0.1246. [Full-grid report](benchmarks/results/cpu-full-parallel.json) · [Property differences](benchmarks/results/150x150-python.png)

Both one-phase Java disagreements admit a lower-Gibbs two-phase CPU solution. The largest CPU log-fugacity mismatch across a coexistence split is 2.00 × 10⁻¹¹, and the maximum feed-balance residual is 4.44 × 10⁻¹⁶. The one-thread and two-thread CPU runs produced the same checksum and differential results. [Serial report](benchmarks/results/cpu-full-serial.json)

```sh
NUMBA_NUM_THREADS=1 uv run python -m benchmarks.benchmark_cpu --backend cpu
NUMBA_NUM_THREADS=2 uv run python -m benchmarks.benchmark_cpu --backend parallel
```

The local warm CPU medians for 150 × 150 were **5.72 s** with one thread and **3.37 s** with two. These timings measure the independent CPU solver, which still fails strict full-grid acceptance. [Serial samples](benchmarks/results/cpu-serial-times.json) · [Parallel samples](benchmarks/results/cpu-parallel-times.json)
