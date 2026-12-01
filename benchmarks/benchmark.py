"""Run and compare the full-grid Java and Python benchmarks from the notebook."""

from dataclasses import dataclass
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory

REPO = Path(__file__).resolve().parents[1]
REFERENCE_OUTPUT = REPO / "reference-output"
DEFAULT_JAR = REFERENCE_OUTPUT / "benchmarks.jar"
BENCHMARK_COMMIT = "300ee17e2bb9fe0c811e7a12e15a178c1f1f3b76"
GRID_SIZE = 150
JVM_ARGS = ("-Xms512m", "-Xmx2g")


@dataclass(frozen=True)
class BenchmarkResult:
    label: str
    samples_ms: list[float]
    checksum: float
    first_call_ms: float | None = None


def _command_output(args, *, cwd=REPO, env=None):
    result = subprocess.run(args, cwd=cwd, env=env, capture_output=True, text=True)
    if result.returncode:
        print(result.stdout, end="")
        print(result.stderr, end="", file=sys.stderr)
        result.check_returncode()
    return result.stdout


def _java17():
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


def _build_jar(java_home):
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


def run_java(*, repeats=3, jar=DEFAULT_JAR):
    """Time the upstream JMH benchmark and read its checksum in a separate JVM."""
    java, java_home = _java17()
    if jar == DEFAULT_JAR and not DEFAULT_JAR.is_file():
        jar = None
    benchmark_jar = _build_jar(java_home) if jar is None else Path(jar).resolve()
    if not benchmark_jar.is_file():
        raise FileNotFoundError(benchmark_jar)

    jmh_options = "-bm avgt -tu ms -t 1 -f 1 -wf 0 -wi 1 -w 1ms -r 1ms".split()
    print("Running Java JMH on the full grid…", flush=True)
    with TemporaryDirectory(prefix="tp-grid-jmh-") as tmp:
        report_path = Path(tmp) / "jmh.json"
        _command_output(
            [
                java,
                "-jar",
                str(benchmark_jar),
                r".*PropertyTableBenchmark\.tpPropertyGrid$",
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
    checksum_output = _command_output(
        [
            java,
            *JVM_ARGS,
            "--class-path",
            str(benchmark_jar),
            str(Path(__file__).with_name("Export.java")),
            "checksum",
            str(GRID_SIZE),
            str(GRID_SIZE),
        ]
    )
    checksum = float(checksum_output.splitlines()[-1])
    return BenchmarkResult("Java JMH (1 thread)", samples_ms, checksum)


def run_python(backends, *, repeats=3, parallel_threads=2):
    """Time each requested backend in a fresh Python process."""
    results = []
    for backend in backends:
        threads = parallel_threads if backend == "parallel" else 1
        print(f"Running Python ({backend}) on the full grid…", flush=True)
        output = _command_output(
            [
                sys.executable,
                "-m",
                "benchmarks.benchmark_cpu",
                "--backend",
                backend,
                "--sizes",
                str(GRID_SIZE),
                "--repeats",
                str(repeats),
            ],
            env={**os.environ, "NUMBA_NUM_THREADS": str(threads)},
        )
        runs = json.loads(output)["sizes"][str(GRID_SIZE)]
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
            )
        )
    return results


def comparison_markdown(java, python):
    """Format the warm timings, first calls and checksum differences as one table."""
    java_median_ms = median(java.samples_ms)
    rows = [
        "| Implementation | Warm samples (ms) | Warm median (ms) | Python first call (ms) | Speedup vs Java | Checksum | Δ vs Java |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for result in (java, *python):
        samples = ", ".join(f"{sample:.1f}" for sample in result.samples_ms)
        warm_ms = median(result.samples_ms)
        first_ms = result.first_call_ms
        first = "—" if first_ms is None else f"{first_ms:.1f}"
        delta = "—" if result is java else f"{result.checksum - java.checksum:+.11f}"
        rows.append(
            f"| {result.label} | {samples} | {warm_ms:.1f} | {first} | "
            f"{java_median_ms / warm_ms:.2f}× | {result.checksum:.11f} | {delta} |"
        )
    return "\n".join(rows)
