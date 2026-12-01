"""Check cluster orchestration without requiring Slurm or a CUDA device."""

import json
from pathlib import Path
import subprocess
import sys

import pytest

from cluster import worker


@pytest.mark.parametrize(
    ("mode", "names"),
    [
        ("prepare", []),
        ("smoke", ["cuda.json"]),
        (
            "bench",
            [
                "cuda-cold.json",
                "cuda-cached.json",
                "cuda.json",
                "cpu.json",
                "parallel.json",
            ],
        ),
    ],
)
def test_modes_and_validation(tmp_path, monkeypatch, mode, names):
    commands = []
    reports = []
    monkeypatch.setattr(sys, "argv", ["worker.py", mode, "--results", str(tmp_path)])
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "8")
    monkeypatch.setattr(worker, "metadata", lambda: {"gpu": "test"})

    def run_json(results, name, module, *arguments, env=None):
        reports.append(name)
        if name == "cpu.json":
            assert env["NUMBA_NUM_THREADS"] == "1"
        elif name == "parallel.json":
            assert env["NUMBA_NUM_THREADS"] == "8"

    def run(command, **kwargs):
        commands.append(command)
        if "benchmarks.validate_port" in command:
            Path(command[-1]).write_text(
                json.dumps(
                    {
                        "compiled_cpu": {"passed": True},
                        "solver_failures": [],
                        "passed": False,
                        "failed_cells": 35,
                    }
                )
            )
            # Known Java differences must not fail an otherwise valid GPU run.
            return subprocess.CompletedProcess(command, 1)
        assert reports  # CUDA timings must precede tests and validation.
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(worker, "run_json", run_json)
    monkeypatch.setattr(worker.subprocess, "run", run)
    worker.main()
    assert reports == names
    assert (tmp_path / "metadata.json").exists()
    assert len(commands) == {"prepare": 0, "smoke": 1, "bench": 2}[mode]


@pytest.mark.parametrize("failure", ["cpu_mismatch", "solver_failure", "no_report"])
def test_validation_failure_is_fatal(tmp_path, monkeypatch, failure):
    monkeypatch.setattr(sys, "argv", ["worker.py", "bench", "--results", str(tmp_path)])
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "8")
    monkeypatch.setattr(worker, "metadata", lambda: {})
    monkeypatch.setattr(worker, "run_json", lambda *args, **kwargs: {})

    def run(command, **kwargs):
        if "benchmarks.validate_port" in command and failure != "no_report":
            Path(command[-1]).write_text(
                json.dumps(
                    {
                        "compiled_cpu": {"passed": failure != "cpu_mismatch"},
                        "solver_failures": [1] if failure == "solver_failure" else [],
                    }
                )
            )
        return subprocess.CompletedProcess(command, 1)

    monkeypatch.setattr(worker.subprocess, "run", run)
    with pytest.raises(RuntimeError):
        worker.main()


def test_gpu_profile_queries_the_allocated_device(monkeypatch):
    from types import SimpleNamespace

    from benchmarks import benchmark_cuda_phase

    def query(command, **kwargs):
        assert "--id=GPU-allocated-device" in command
        return "Test GPU, 580.0, 9.0, 80000, 400, P0\n"

    monkeypatch.setattr(
        benchmark_cuda_phase.cuda,
        "get_current_device",
        lambda: SimpleNamespace(uuid="GPU-allocated-device"),
    )
    monkeypatch.setattr(benchmark_cuda_phase.subprocess, "check_output", query)
    assert benchmark_cuda_phase.gpu_info()["name"] == "Test GPU"
