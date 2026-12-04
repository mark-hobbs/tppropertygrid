"""Run and compare the full-grid Java and Python benchmarks from the notebook."""

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
import hashlib
import json
import operator
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, SupportsIndex
from urllib.request import urlopen

if TYPE_CHECKING:
    from benchmarks.check import GridData

REPO = Path(__file__).resolve().parents[1]
REFERENCE_OUTPUT = REPO / "reference-output"
DEFAULT_JAR = REFERENCE_OUTPUT / "benchmarks.jar"
BENCHMARK_COMMIT = "300ee17e2bb9fe0c811e7a12e15a178c1f1f3b76"
GRID_SIZE = 150
JMH_VERSION = "1.37"
JMH_PROCESSOR_SHA256 = (
    "6a5604b5b804e0daca1145df1077609321687734a8b49387e49f10557c186c77"
)
JVM_ARGS = ("-Xms512m", "-Xmx2g")


@dataclass(frozen=True)
class BenchmarkResult:
    """Store timing samples in milliseconds and the checksum for one workload.

    ``shape`` gives temperature and pressure counts in that order.
    ``first_call_ms`` records the Python warm-up call when available.
    """

    label: str
    samples_ms: list[float]
    checksum: float
    first_call_ms: float | None = None
    shape: tuple[int, int] = (GRID_SIZE, GRID_SIZE)


def _grid_dimensions(
    pressures: SupportsIndex, temperatures: SupportsIndex
) -> tuple[int, int]:
    """Validate positive integer grid lengths in pressure–temperature order."""
    pressures, temperatures = operator.index(pressures), operator.index(temperatures)
    if min(pressures, temperatures) < 1:
        raise ValueError("Grid dimensions must be positive integers")
    return pressures, temperatures


def _command_output(
    args: Sequence[str], *, cwd: Path = REPO, env: Mapping[str, str] | None = None
) -> str:
    """Capture command output and print diagnostics if the command fails."""
    result = subprocess.run(args, cwd=cwd, env=env, capture_output=True, text=True)
    if result.returncode:
        print(result.stdout, end="")
        print(result.stderr, end="", file=sys.stderr)
        result.check_returncode()
    return result.stdout


def _java17() -> tuple[str, str | None]:
    """Resolve and verify Java 17 using JAVA_HOME, the local install or PATH."""
    java_home = os.environ.get("JAVA_HOME")
    local_java_home = REFERENCE_OUTPUT / "java17"
    if not java_home and (local_java_home / "bin" / "java").is_file():
        java_home = str(local_java_home)
    java = str(Path(java_home) / "bin" / "java") if java_home else "java"

    settings = subprocess.run(
        [java, "-XshowSettings:properties", "-version"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    properties = {line.strip() for line in settings.stdout.splitlines()}
    if settings.returncode or "java.specification.version = 17" not in properties:
        raise RuntimeError(
            f"Set JAVA_HOME to a Java 17 installation (current: {java})."
        )
    return java, java_home


def _build_jar(java_home: str | None) -> Path:
    """Build the reference JAR from a clean checkout at the pinned revision."""
    checkout = REPO / "neqsim-benchmark"
    if not checkout.is_dir():
        raise FileNotFoundError(
            f"Supply a pinned JAR or check out neqsim-benchmark at {checkout} "
            f"(see the benchmark setup in README.md)."
        )
    git = ["git", "-C", str(checkout)]
    commit = _command_output([*git, "rev-parse", "HEAD"]).strip()
    changes = _command_output([*git, "status", "--porcelain", "--untracked-files=no"])
    if commit != BENCHMARK_COMMIT or changes:
        raise ValueError(f"Use a clean benchmark checkout at {BENCHMARK_COMMIT}.")

    maven = ["mvn"]
    if maven_repository := os.environ.get("MAVEN_REPOSITORY"):
        maven.append(f"-Dmaven.repo.local={Path(maven_repository).resolve()}")
    env = {**os.environ, "JAVA_HOME": java_home} if java_home else None
    print("Building the pinned Java benchmark…", flush=True)
    _command_output(
        [*maven, "-Dneqsim.version=3.30.0", "-DskipTests", "clean", "package"],
        cwd=checkout,
        env=env,
    )
    return checkout / "target" / "benchmarks.jar"


def _jmh_processor() -> Path:
    """Resolve a local JMH processor or download and cache the verified JAR."""
    artifact = "jmh-generator-annprocess"
    repository = Path(
        os.environ.get("MAVEN_REPOSITORY", str(Path.home() / ".m2/repository"))
    )
    repository = repository.expanduser().resolve()
    processor = (
        repository
        / f"org/openjdk/jmh/{artifact}/{JMH_VERSION}/{artifact}-{JMH_VERSION}.jar"
    )
    if processor.is_file():
        return processor

    processor = REFERENCE_OUTPUT / "jmh" / processor.name
    if processor.is_file():
        return processor

    url = (
        "https://repo.maven.apache.org/maven2/org/openjdk/jmh/"
        f"{artifact}/{JMH_VERSION}/{processor.name}"
    )
    print(f"Downloading the JMH {JMH_VERSION} annotation processor…", flush=True)
    try:
        with urlopen(url, timeout=30) as response:
            data = response.read()
    except OSError as exc:
        raise RuntimeError(
            f"Could not download the JMH annotation processor from {url}. "
            f"Check network access or place the JAR at {processor} "
            f"(or in the Maven repository at {repository})."
        ) from exc
    if hashlib.sha256(data).hexdigest() != JMH_PROCESSOR_SHA256:
        raise ValueError(f"JMH annotation processor checksum mismatch: {url}")
    processor.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".download-", dir=processor.parent) as tmp:
        download = Path(tmp) / processor.name
        download.write_bytes(data)
        download.replace(processor)
    return processor


class JavaBenchmark:
    """Reuse one resolved reference JAR for timings and diagnostic exports.

    Parameters
    ----------
    jar : str or pathlib.Path, optional
        Benchmark JAR. Pass None to build from the pinned source. The default
        JAR is used when present and built from source when missing.
    """

    def __init__(self, jar: str | Path | None = DEFAULT_JAR) -> None:
        self.jar = jar

    @cached_property
    def _installation(self) -> tuple[str, str | None, Path]:
        """Resolve and cache the Java executable, home and benchmark JAR."""
        java, java_home = _java17()
        jar = self.jar
        if jar == DEFAULT_JAR and not DEFAULT_JAR.is_file():
            jar = None
        benchmark_jar = _build_jar(java_home) if jar is None else Path(jar).resolve()
        if not benchmark_jar.is_file():
            raise FileNotFoundError(benchmark_jar)
        return java, java_home, benchmark_jar

    def _export(self, *args: str | int | Path) -> str:
        """Run the Java exporter with the resolved JAR on its classpath."""
        java, _, jar = self._installation
        return _command_output(
            [
                java,
                *JVM_ARGS,
                "--class-path",
                str(jar),
                str(Path(__file__).with_name("Export.java")),
                *map(str, args),
            ]
        )

    def _jmh_command(
        self, directory: Path, pressures: int, temperatures: int
    ) -> list[str]:
        """Select the standard JMH target or compile the custom-size entry point."""
        java, java_home, jar = self._installation
        if (pressures, temperatures) == (GRID_SIZE, GRID_SIZE):
            return [
                java,
                "-jar",
                str(jar),
                r".*PropertyTableBenchmark\.tpPropertyGrid$",
            ]

        javac = str(Path(java_home) / "bin" / "javac") if java_home else "javac"
        processor = _jmh_processor()
        _command_output(
            [
                javac,
                "--release",
                "17",
                "-cp",
                str(jar),
                "-processorpath",
                os.pathsep.join((str(processor), str(jar))),
                "-processor",
                "org.openjdk.jmh.generators.BenchmarkProcessor",
                "-d",
                str(directory),
                str(Path(__file__).with_name("ConfigurablePropertyGridBenchmark.java")),
            ]
        )
        classpath = os.pathsep.join((str(directory), str(jar)))
        return [
            java,
            "-cp",
            classpath,
            "org.openjdk.jmh.Main",
            r".*ConfigurablePropertyGridBenchmark\.propertyGrid$",
            "-p",
            f"pressures={pressures}",
            "-p",
            f"temperatures={temperatures}",
        ]

    def run(
        self,
        *,
        pressures: SupportsIndex = GRID_SIZE,
        temperatures: SupportsIndex = GRID_SIZE,
        repeats: int = 3,
    ) -> BenchmarkResult:
        """Time the selected grid with JMH and read its checksum in a separate JVM.

        Parameters
        ----------
        pressures, temperatures : int, optional
            Positive grid lengths along the pressure and temperature axes.
        repeats : int, optional
            Number of JMH measurement iterations.

        Returns
        -------
        BenchmarkResult
            Warm timing samples and the reference checksum.
        """
        pressures, temperatures = _grid_dimensions(pressures, temperatures)
        jmh_options = "-bm avgt -tu ms -t 1 -f 1 -wf 0 -wi 1 -w 1ms -r 1ms".split()
        with TemporaryDirectory(prefix="tp-grid-jmh-") as tmp:
            report_path = Path(tmp) / "jmh.json"
            command = self._jmh_command(Path(tmp), pressures, temperatures)
            print(
                f"Running Java JMH on the {temperatures} × {pressures} grid…",
                flush=True,
            )
            _command_output(
                [
                    *command,
                    *jmh_options,
                    "-i",
                    str(repeats),
                    "-jvmArgs",
                    " ".join(JVM_ARGS),
                    "-foe",
                    "true",
                    "-rf",
                    "json",
                    "-rff",
                    str(report_path),
                ]
            )
            (report,) = json.loads(report_path.read_text())
            (samples_ms,) = report["primaryMetric"]["rawData"]

        print(f"Computing the Java {report['jdkVersion']} checksum…", flush=True)
        checksum = float(
            self._export("checksum", pressures, temperatures).splitlines()[-1]
        )
        return BenchmarkResult(
            "Java JMH (1 thread)", samples_ms, checksum, shape=(temperatures, pressures)
        )

    def phase_grid(
        self,
        *,
        pressures: SupportsIndex = GRID_SIZE,
        temperatures: SupportsIndex = GRID_SIZE,
    ) -> "GridData":
        """Export and read the serial Java grid outside the timing runs."""
        from benchmarks.check import read_export

        pressures, temperatures = _grid_dimensions(pressures, temperatures)
        print(
            f"Exporting the Java {temperatures} × {pressures} phase grid…", flush=True
        )
        with TemporaryDirectory(prefix="tp-grid-java-phases-") as tmp:
            self._export("SERIAL", tmp, pressures, temperatures)
            return read_export(
                Path(tmp) / f"{temperatures}x{pressures}-serial.tsv.gz",
                temperatures,
                pressures,
            )


def run_java(
    *,
    pressures: SupportsIndex = GRID_SIZE,
    temperatures: SupportsIndex = GRID_SIZE,
    repeats: int = 3,
    jar: str | Path | None = DEFAULT_JAR,
) -> BenchmarkResult:
    """Run Java JMH with a new benchmark runner.

    See Also
    --------
    JavaBenchmark.run : Grid dimensions, repeats and return value.
    """
    return JavaBenchmark(jar).run(
        pressures=pressures, temperatures=temperatures, repeats=repeats
    )


def run_python(
    backends: Iterable[str],
    *,
    pressures: SupportsIndex = GRID_SIZE,
    temperatures: SupportsIndex = GRID_SIZE,
    repeats: int = 3,
    parallel_threads: int = 2,
) -> list[BenchmarkResult]:
    """Time each requested backend in a fresh Python process.

    Parameters
    ----------
    backends : iterable of str
        Backend names in the desired reporting order.
    pressures, temperatures : int, optional
        Positive grid lengths along the pressure and temperature axes.
    repeats : int, optional
        Warm samples collected after the first call.
    parallel_threads : int, optional
        Numba thread count for the parallel CPU backend.

    Returns
    -------
    list of BenchmarkResult
        First-call and warm timings with checksums, in backend order.
    """
    pressures, temperatures = _grid_dimensions(pressures, temperatures)
    results = []
    for backend in backends:
        threads = parallel_threads if backend == "parallel" else 1
        print(
            f"Running Python ({backend}) on the {temperatures} × {pressures} grid…",
            flush=True,
        )
        output = _command_output(
            [
                sys.executable,
                "-m",
                "benchmarks.benchmark_cpu",
                "--backend",
                backend,
                "--shape",
                str(pressures),
                str(temperatures),
                "--repeats",
                str(repeats),
            ],
            env={**os.environ, "NUMBA_NUM_THREADS": str(threads)},
        )
        (runs,) = json.loads(output)["sizes"].values()
        measurements = runs["measurements"]
        if backend == "cuda":
            label = "Python CUDA"
        else:
            unit = "thread" if threads == 1 else "threads"
            label = f"Python {backend} ({threads} {unit})"
        results.append(
            BenchmarkResult(
                label,
                [sample["seconds"] * 1000 for sample in measurements],
                measurements[-1]["checksum"],
                first_call_ms=runs["warmup"]["seconds"] * 1000,
                shape=(temperatures, pressures),
            )
        )
    return results


def comparison_markdown(
    java: BenchmarkResult | None = None, python: Iterable[BenchmarkResult] = ()
) -> str:
    """Format same-resolution timing and checksum results as a Markdown table.

    Supply ``java`` to include speedups and checksum differences against Java.
    """
    python = tuple(python)
    results = python if java is None else (java, *python)
    if not results:
        raise ValueError("Provide at least one benchmark result")
    shape = results[0].shape
    if any(result.shape != shape for result in results):
        raise ValueError(
            "Run all benchmarks at the same grid resolution before comparing"
        )
    temperatures, pressures = shape
    columns = [
        "Implementation",
        "Warm samples (ms)",
        "Warm median (ms)",
        "Python first call (ms)",
    ]
    if java is not None:
        java_median_ms = median(java.samples_ms)
        columns.append("Speedup vs Java")
    columns.append("Checksum")
    if java is not None:
        columns.append("Δ vs Java")
    rows = [
        f"**Grid size {temperatures} × {pressures} (temperature × pressure)**",
        "",
        "| " + " | ".join(columns) + " |",
        "| :--- |" + " ---: |" * (len(columns) - 1),
    ]
    for result in results:
        samples = ", ".join(f"{sample:.1f}" for sample in result.samples_ms)
        warm_ms = median(result.samples_ms)
        first_ms = result.first_call_ms
        first = "—" if first_ms is None else f"{first_ms:.1f}"
        cells = [result.label, samples, f"{warm_ms:.1f}", first]
        if java is not None:
            cells.append(f"{java_median_ms / warm_ms:.2f}×")
        cells.append(f"{result.checksum:.2f}")
        if java is not None:
            delta = "—" if result is java else f"{result.checksum - java.checksum:+.2f}"
            cells.append(delta)
        rows.append("| " + " | ".join(cells) + " |")
    return "\n".join(rows)
