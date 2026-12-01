# Porting NeqSim’s tpPropertyGrid to Python and CUDA

Build a standalone, double-precision Python implementation of the 20-component Peng–Robinson (PR) property grid. Use NVIDIA’s `numba-cuda` for the first GPU implementation and a compiled CPU implementation of the same equations as a control. The demonstration succeeds when the port reproduces the Java phase map and properties across the full grid, and a timed invocation completes faster on the target GPU host. Correctness and speed are separate milestones.

The first deliverable should be a **Java reference dataset and a test of whether grid points can be solved independently**. The Java benchmark carries a mutable fluid through the grid. If starting a fresh fluid changes phase selection near a boundary, that finding determines how much parallelism the GPU can safely use.

## 1. Freeze the benchmark contract

Use benchmark commit `300ee17e2bb9fe0c811e7a12e15a178c1f1f3b76`, its declared NeqSim dependency **3.30.0**, and Java 17 for the reference. Take the thermodynamic code and component data from that release. The neighbouring NeqSim development checkout is useful for future integration. The sibling `olgaThreePhaseTable` benchmark uses a different fluid and produces a file. It is a subsequent project. [Benchmark source][grid] · [Fluid fixture][fluid] · [Build definition][pom] · [Released NeqSim sources][src]

| Item | Contract to reproduce |
| --- | --- |
| Fluid | `BenchmarkFluids.wellFluid(true)` creates `SystemPrEos(298.15, 50.0)` with classic mixing. Preserve all 20 named components in insertion order and their original mole amounts, including both butane and pentane isomers, N₂, CO₂, H₂S and the heavy tail through nC15. Normalise internally with the same total as Java. |
| Grid | `propertyGrid(pressures, temperatures)` uses temperature as the outer loop and pressure as the inner loop. At indices `i,j`, use `T = 253.15 + 170*i/max(1, temperatures-1)` K and `P = 1 + 249*j/max(1, pressures-1)` bar absolute. The published case is 150 × 150, including both endpoints, or 22,500 states. |
| Per state | Set the state, perform `TPflash()`, call `initProperties()`, evaluate the seven system-level getters and read the phase count. Retain phase state and composition for validation. |
| Outputs and units | Density ρ in kg/m³, enthalpy h in kJ/kg, entropy s and isobaric heat capacity Cp in kJ/(kg K), dynamic viscosity μ in cP, thermal conductivity λ in W/(m K), sound speed a in m/s, and integer phase count N. |
| Return value | Add `0.001*ρ + 0.001*h + s + Cp + μ + λ + 0.001*a + N` to a binary64 accumulator once per state in Java traversal order. Expose a checksum-compatible entry point and an optional diagnostic table indexed by temperature then pressure. |
| Small dimensions | A dimension of one uses its lower endpoint. An empty loop gives a zero checksum. Include asymmetric and empty shapes in compatibility tests, since a square grid conceals swapped dimensions. |

### Work behind initProperties

NeqSim 3.30.0 calls `init(2)` for thermodynamic derivatives, initialises each active phase’s physical properties, then initialises the interface-property bookkeeping. The default gas and oil property classes select `PFCTViscosityMethodHeavyOil` and `PFCTConductivityMethodMod86` for this mixture. Both correlations evaluate a pure-methane **SRK** reference system inside the **PR** mixture calculation. The phase initialiser also evaluates kinematic viscosity and diffusion coefficients. The interface initialiser sets up the model and storage. It does not request a numerical surface tension here. Include the executed work in the full-workload comparison and expose representative auxiliary values in validation so an optimiser cannot silently remove the work. [Released NeqSim sources][src]

## 2. Establish the Java reference and find the available parallelism

| Level | Work that can run concurrently | Dependency to preserve |
| --- | --- | --- |
| Grid points in `propertyGrid()` | The largest potential batch is 22,500 T–P solves, each with private fluid state. | The original sweep reuses one fluid. The history test below determines whether a cell, a temperature row or a longer sequence can start independently. |
| Within `TPflash()` | At fixed trial compositions, the liquid and vapour fugacity evaluations can run concurrently. Each phase EOS evaluation also exposes sums over 20 components and their pairs. | Both fugacity results feed the equilibrium update. Successive flash iterations depend on the preceding update. |
| Within `initProperties()` | After convergence, evaluate the active phases independently with private scratch, including each phase’s methane-reference state. Diffusion coefficients expose further component-pair work once their inputs are ready. | Mixture getters consume the required phase results. Store each cell’s contribution by index so the checksum can be accumulated in Java traversal order. |

1. **Build and time the original method.** On the intended GPU host, record the benchmark SHA, resolved JAR and data hashes, JDK, JVM flags, CPU configuration and upstream JMH settings. Use a separate untimed exporter for diagnostics. From a checkout at the pinned commit, the following selects only this benchmark. [Upstream timing runner][runner]

   ```sh
   mvn -Dneqsim.version=3.30.0 -DskipTests clean package
   java -jar target/benchmarks.jar '.*PropertyTableBenchmark\.tpPropertyGrid$' \
     -bm avgt -tu ms -t 1 -f 1 -wf 0 -wi 1 -w 1ms -i 3 -r 1ms \
     -rf json -rff tp-property-grid-jmh.json
   ```

2. **Export model inputs once.** Read the actual identifiers, amounts, molar masses, critical constants, acentric factors, selected attractive terms, binary interaction matrix, Cp correlations and reference states, volume corrections, and transport/diffusion coefficients from the released fixture and database. Include units, active model flags, methane-reference parameters and provenance in a versioned model file. Check the pack against the live Java objects, including non-hydrocarbon interaction pairs and nC15. The Python runtime should be able to build the fluid from those inputs without starting a JVM.
3. **Generate a serial reference.** Run a single fluid through the original loops. Export indexed FP64 properties and per-cell contributions on the full grid. Record phase identities, mole fractions of each phase (β), compositions, compressibility factors (Z), and available convergence diagnostics. For selected states export phase properties, log fugacity coefficients, EOS derivatives, methane-reference states and diffusion matrices. Verify that summing the exported rows in order reproduces the uninstrumented return value. Preserve the fixture, reference arrays and regeneration command together.
4. **Test the history dependence explicitly.** Compare the reference against Java runs starting with a fresh fluid per state, a fresh fluid per temperature row, and reversed pressure sweeps. Start with the upstream 5 × 5 smoke size, then compare all 22,500 cells. Plot phase-count mismatches and property differences in T–P coordinates. Repeat suspect cells with their exact predecessor. Use independent GPU states if the cold-start run passes the per-cell criteria below. If only row continuation passes, batch rows with sequential pressure sweeps. If boundaries between rows matter, reproduce the necessary predecessor sequence for affected segments, include its cost, and revalidate. Reference solutions may diagnose differences but must never seed a timed run. [Upstream smoke test][smoke]
5. **Profile Java before partitioning the kernels.** Use a sampling profiler and a second instrumented run to allocate time to fluid construction, flash/stability, thermodynamic initialisation, physical properties including diffusion and methane-reference work, and getter/checksum assembly. Record iteration distributions and class dispatch by phase. Use these results to decide whether flash or transport deserves the first tuning effort.

This stage delivers a timing from the original JMH method, a regenerable full-grid reference, a tested initialisation strategy and a runtime breakdown. The archived 3.30.0 comparison gives **26.54 s per grid** on its runner. Use that figure to estimate run budgets and measure the speedup denominator anew on the target host. [Archived CPU result][archive]

## 3. Implement the Python numerical path

Build each layer as small FP64 routines over arrays. Validate each with frozen inputs from the preceding Java stage before composing the whole calculation. Keep the fixed benchmark fixture separate from the reusable equations.

| Stage | Code to port | Evidence required to advance |
| --- | --- | --- |
| A. Phase EOS | Trace `SystemPrEos`, `ComponentPR`, the selected attractive-term class, `EosMixingRuleHandler`, `PhasePrEos` and `PhaseEos`. Implement pure-component a(T), b and T derivatives, classic mixing with resolved pair interactions, admissible molar-volume roots, Gibbs-based decisions and component log fugacities. Keep NeqSim’s pressure and volume conversion factors explicit. | At fixed T, P and prescribed composition, reproduce liquid-like and vapour-like roots, Z, log fugacities and derivatives for Java feed and separated phases. Include near-coincident roots. |
| B. TP flash and stability | Follow the executed dry-fluid paths through `ThermodynamicOperations.TPflash`, `TPflash`, its parent `Flash` and `RachfordRice`. Implement K-value initialisation, safeguarded β solution, phase compositions, fugacity updates, stability trials, phase creation/removal, and the acceleration, recovery and stopping branches exercised by the reference. Retain explicit iteration limits and return a diagnostic status on failure. | Match phase identity, β, compositions and material balance on the serial reference. Exercise both sides of each observed phase transition. A small fugacity residual for a proposed split alone cannot certify that a one-phase decision is stable. |
| C. Caloric and acoustic properties | Port the ideal-gas contributions and reference offsets, PR residual enthalpy and entropy, and the derivatives needed by phase Cp, Cv and sound speed. System h, s and Cp sum extensive phase results and convert using total mass. Sound speed uses the β-weighted phase speeds, with each phase speed calculated from Cv, Cp, volume and the pressure derivative. | Match phase values before checking the system getters. Diagnose offsets in h or s separately from errors in temperature derivatives. Check phase derivatives against centred differences away from phase boundaries. |
| D. Density, transport and full initialisation | Reproduce the phase density and volume corrections. Port both PFCT correlations including their methane reference root selection, density, thresholds and unit conversions. Include the gas diffusion implementation, the liquid Siddiqi–Lucas path, kinematic viscosity and the relevant interface setup. At system level density uses corrected volume fractions with Java’s invalid-fraction fallback. Viscosity and conductivity use phase mole fractions. | Reproduce reference-fluid intermediate values, both phase transport outputs, sampled diffusion matrices and mixture getters. Check conversion from Pa s to cP and the difference between corrected-volume and mole-fraction weighting at a two-phase cell. |
| E. Grid driver | Implement `property_grid(pressures=150, temperatures=150)` and the indexed diagnostic output. Use a serial FP64 reduction in Java order for the reference checksum. Give callers a cell index and reason for any failure. | Run the complete Python CPU path with Java offline. Pass all fields and the checksum on the 5 × 5, rectangular and full-grid cases. Retain this implementation as the independent execution path for debugging CUDA. |

Stage D can proceed against exported Java phase states while stage B is being developed. This also allows a first GPU experiment on an expensive transport routine even if phase stability takes longer to reproduce. Such an experiment measures that routine alone. [NeqSim 3.30.0 Java implementations and data][src]

## 4. Map the validated calculation to the GPU

**Choose Numba CUDA first.** The work consists of bounded loops over 20 components, component pairs, phase candidates and flash iterations. Numba exposes the CUDA launch geometry, device functions, arrays and timing events needed to test this mapping. Use NumPy arrays for the model and host data, CPU Numba for serial and parallel controls, and NVIDIA’s separately distributed `numba-cuda` package for device compilation. Pin the tested Python, Numba, driver and CUDA stack on the benchmark machine. [Numba CUDA kernels][numba] · [Installation][install] · [Event timing][events]

**Warp is a credible alternative** if maintaining one explicitly typed kernel implementation on CPU and CUDA becomes the priority. A bounded comparison would port the same FP64 phase fugacity routine and one PFCT property, with identical inputs, acceptance tests and timing boundaries. Choose it for the whole solver if that trial improves maintenance or measured performance on the target machine. Budget for one complete GPU backend. [NVIDIA Warp][warp]

Use the full-grid Java history test to choose the flash launch geometry. If fresh cells pass, start with one CUDA thread per state and profile before splitting work within a state. If only fresh rows pass, the grid supplies 150 concurrent temperature rows, each with 150 sequential pressure solves. With only 150 flash sequences available, profile a cooperative mapping for the component-pair sums within each solve. If fresh rows also fail, preserve the predecessor sequence for each affected segment and include that work in the timing.

1. **Prove one kernel on hardware.** Run a prescribed-composition PR phase evaluation, initially one CUDA thread per state. Verify FP64 results with fast math disabled. Keep model data resident and separate immutable component/pair constants from mutable per-state scratch. Store per-component values as contiguous state lanes, e.g. `x[phase, component, state]`. Preserve the canonical cell index through scheduling and retries.
2. **Assemble the complete path.** Use an EOS/flash kernel followed by phase-property kernels and a mixture/output stage. Keep x, β, roots, derivatives and methane-reference scratch on the device between launches. Reuse temperature-only terms across pressures where the model permits. Write per-state results or contributions to indexed buffers. For comparison with Java, reduce contributions in the same order and count any copy or host reduction in elapsed time.
3. **Control memory and divergent iteration.** An FP64 20 × 20 matrix for every state would consume 72 MB for one such field alone. Tile or stream pair work, keep a few diffusion matrices for diagnostic readback, and measure spills and peak allocation. Use Nsight Systems to find launch/transfer gaps and Nsight Compute to inspect registers, local memory and active lanes. If warranted, compare one warp per state for pair sums, or compact unconverged states for a second pass. Recheck root and phase choices after changing reduction order.
4. **Deal with difficult states visibly.** Keep per-cell flags for invalid roots, stability ambiguity, exceeded iteration limits and non-finite properties. Retry flagged indices with the validated robust path and restore canonical order. During development the compiled Python CPU solver can handle an explicit retry queue. Record its count and time. For a full-GPU claim, require every benchmark state to complete its numerical work on the GPU. Publish any hybrid result with its fallback costs and coverage.

## 5. Decide whether the port passes

Run fast tests on a singleton, 1 × N, N × 1, 3 × 7, empty axes and the upstream 5 × 5 grid. On every candidate release, run all 22,500 cells on both backends. Pin additional cases just above and below observed phase transitions, the smallest retained phase, the largest flash iteration count and the worst property residual. Also use a small held-out set of off-grid T–P points from the same domain to catch grid-specific assumptions.

| Check | Proposed starting criterion |
| --- | --- |
| Coverage and topology | Every requested index returned once, all seven properties finite, exact reference phase count and identities at every grid point, zero unresolved solver failures. Align phases by identity before comparing compositions. |
| Flash solution | Absolute errors in β and phase mole fractions ≤ 1e-7. Check non-negativity within round-off, phase and component fraction sums, and maximum component feed-balance residual ≤ 1e-8. Check equality of log fugacities of present components across coexisting phases against the reference solver’s convergence tolerance. |
| Thermodynamic and transport outputs | Start with per-cell `abs(port − java) ≤ atol + rtol × abs(java)`. Try rtol 1e-6 for ρ, h, s, Cp and sound speed and 1e-5 for μ and λ. Initial absolute floors in the stated units are 1e-6 for ρ, h and sound speed, 1e-8 for s and Cp, and 1e-9 for μ and λ. |
| Checksum and reproducibility | Record absolute and relative checksum differences and use a checksum error budget derived from the weighted per-cell tolerances. Also report max/p99 error and worst T, P for each property. Re-run with different batch sizes and repeated launches to expose stale scratch or nondeterministic results. |

Calibrate the proposed thresholds against repeated Java runs, the actual flash stopping tolerances and the conditioning of difficult states before GPU tuning. Freeze them in the test manifest. Investigate topology disagreements individually and retain reproducing inputs. Report any unresolved discrepancy even if its checksum contribution is small.

## 6. Measure the acceleration

Run the original serial Java JMH benchmark and Python CUDA on the **same host and fluid**. Add a multicore Java grid with isolated fluids and the validated scheduling policy. Time compiled Python CPU with one thread and with a declared physical-core count. Use the same FP64 model and full initialisation work. Measure the cold first call and the warm operation separately. A large kernel speedup can coexist with a small whole-grid gain when model preparation, transfers, serial continuations or transport dominate.

| Measurement | Timing boundary and result |
| --- | --- |
| Upstream-compatible wall time | Start with fluid/model construction for one invocation. Include grid creation, allocation/packing, device transfers, flash, full property initialisation, all retries, synchronisation, reduction and delivery of the scalar. Keep diagnostic file export outside this run. Account for work if a reusable parameter pack replaces Java database setup. |
| Repeated use in NeqSim | Measure a separately labelled resident-model case. Amortise upload over a disclosed number of grids and measure full-array readback for a table consumer. Report the first-use costs of import, JIT, context creation and model upload. |
| Device and CPU breakdown | Use CUDA events for copies and kernels, host wall time for the synchronous public call. Report flash and property time, phase counts, solver iterations, retry fractions, transfer bytes and peak device memory. Measure profiler runs separately. [CUDA host API][events] |
| Scaling and decision | Sweep singleton, 5 × 5, 32 × 32, 75 × 75 and 150 × 150 grids. Larger grids or ensembles can show saturation. Report raw times, spread across fresh processes, states/s, Java/GPU and multicore-CPU/GPU ratios, and the smallest batch giving a repeatable gain. Record CPU, core count, GPU, FP64 capability, driver, software versions and power configuration. |

Use the upstream one-warm-up/three-measurement protocol for a reproducible first result, then repeat across independent processes to estimate uncertainty. Call the demonstration accelerated when the full 150 × 150 operation passes the numerical criteria and the same-host speedup over original Java is repeatably above 1×, with its uncertainty interval above 1×. Report the comparison with the fastest validated CPU control alongside it. If the full grid falls below crossover, record the measured break-even batch and use the profile to decide whether another optimisation pass is justified.

## 7. Deliverables and route into NeqSim

| Milestone | Deliverable and decision |
| --- | --- |
| M1. Reproducible reference | Pinned Java exporter and JMH command, versioned model pack, full-grid fixtures, phase map, profile and order-dependence experiment. Decide the safe unit of parallelism. |
| M2. Numerical vertical slice | Tested Python CPU EOS and flash, then one GPU phase-evaluation kernel on the target hardware. Demonstrate the first one-phase and two-phase cases before scaling. |
| M3. Complete CPU port | All seven getters, phase count, full initialisation and checksum pass. Differential tests identify a failure at the level of EOS, equilibrium, phase property or mixture assembly. |
| M4. Complete CUDA port | Full-grid correctness report, memory and iteration profile, measured fallbacks and a reproducible side-by-side benchmark. Produce a phase map, per-property error plots and a wall-time breakdown for the demonstration. |
| M5. First integration | Add an opt-in batched PT route for a compatible NeqSim caller. Measure the enclosing Java or Python application, including the bridge. Extend support following evidence from that caller. |

For M5, expose one coarse-grained `evaluate_tp_batch(model, t_k, p_bar)` interface returning indexed columns, phase information and per-state status. Start with Python callers and a bulk call from NeqSim’s `ThermodynamicOperations.propertyFlash` PT path, or the rectangular `FlashTable.build` in the two-fluid pipeline code. Choose the first caller by profiling batch size and overlap with the validated model. For a Java caller, prototype one persistent Python worker with contiguous batch input/output, measure serialisation and synchronisation, and preserve Java handling of unsupported models and failed rows. Map all fields that the chosen caller needs and test its real API and units before enabling dispatch. [NeqSim source release][src]

Expand in three increments. First, validate a second classic-PR composition and component count using the same data interface. Next, add an EOS or operation with demonstrated demand, for example SRK mixtures or batched PH/PS solves that reuse the TP primitive. Finally, evaluate process ensembles or pipeline table generation where many states are ready together. Each increment needs a pinned Java reference, a demonstrated batch size above crossover, and a whole-caller timing. Water-bearing three-phase OLGA tables also require aqueous properties, phase appearance/disappearance and validation of the written table.

[grid]: https://github.com/equinor/neqsim-benchmark/blob/300ee17e2bb9fe0c811e7a12e15a178c1f1f3b76/src/main/java/com/equinor/neqsim/benchmark/longrun/PropertyTableBenchmark.java
[fluid]: https://github.com/equinor/neqsim-benchmark/blob/300ee17e2bb9fe0c811e7a12e15a178c1f1f3b76/src/main/java/com/equinor/neqsim/benchmark/util/BenchmarkFluids.java
[pom]: https://github.com/equinor/neqsim-benchmark/blob/300ee17e2bb9fe0c811e7a12e15a178c1f1f3b76/pom.xml
[smoke]: https://github.com/equinor/neqsim-benchmark/blob/300ee17e2bb9fe0c811e7a12e15a178c1f1f3b76/src/test/java/com/equinor/neqsim/benchmark/LongRunSmokeTest.java
[runner]: https://github.com/equinor/neqsim-benchmark/blob/300ee17e2bb9fe0c811e7a12e15a178c1f1f3b76/.github/scripts/run-benchmark-timings.sh
[archive]: https://github.com/equinor/neqsim-benchmark/blob/300ee17e2bb9fe0c811e7a12e15a178c1f1f3b76/benchmark-results/releases/neqsim-3.30.0/from-3.29.0/run-45952906227-1/comparison.md
[src]: https://repo.maven.apache.org/maven2/com/equinor/neqsim/neqsim/3.30.0/neqsim-3.30.0-sources.jar
[numba]: https://nvidia.github.io/numba-cuda/user/kernels.html
[install]: https://nvidia.github.io/numba-cuda/user/installation.html
[events]: https://nvidia.github.io/numba-cuda/reference/host.html
[warp]: https://github.com/NVIDIA/warp
