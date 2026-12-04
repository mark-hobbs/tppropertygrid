"""Attribute Java Flight Recorder execution samples to the benchmark stages."""

import argparse
from collections import Counter
import json
from pathlib import Path
from typing import TypedDict


class MethodType(TypedDict):
    """Represent the declaring Java class in a stack frame."""

    name: str


class Method(TypedDict):
    """Represent a Java method name and its declaring class."""

    type: MethodType
    name: str


class Frame(TypedDict):
    """Represent the method in a Java Flight Recorder stack frame."""

    method: Method


class StackTrace(TypedDict, total=False):
    """Represent optional stack frames in leaf-first order."""

    frames: list[Frame]


class EventValues(TypedDict, total=False):
    """Represent the optional stack trace in an execution sample."""

    stackTrace: StackTrace | None


class Event(TypedDict):
    """Represent the values associated with a sampled event."""

    values: EventValues


class Recording(TypedDict):
    """Represent the sampled events in a Java Flight Recorder export."""

    events: list[Event]


class FlightRecording(TypedDict):
    """Describe the root object of the Java Flight Recorder JSON export."""

    recording: Recording


class ProfileSummary(TypedDict):
    """Store sample counts by stage and the most frequent leaf methods."""

    samples: int
    stages: Counter[str]
    top_methods: list[tuple[str, int]]


STAGE_MARKERS = {
    "construction": ("BenchmarkFluids.wellFluid",),
    "flash": ("ThermodynamicOperations.TPflash",),
    "thermo_init": ("SystemInterface.initThermoProperties",),
    "diffusion": (".calcDiffusionCoefficients",),
    "methane_reference": (
        ".getRefComponentViscosity",
        ".getRefComponentConductivity",
        ".getLowestGibbsEnergyPhase",
    ),
    "physical_init": (".initPhysicalProperties",),
    "getters": (
        "SystemThermo.getDensity",
        "SystemThermo.getEnthalpy",
        "SystemThermo.getEntropy",
        "SystemThermo.getCp",
        "SystemThermo.getViscosity",
        "SystemThermo.getThermalConductivity",
        "SystemThermo.getSoundSpeed",
    ),
}


def summarize(recording: FlightRecording) -> ProfileSummary:
    """Count sampled leaf methods and assign samples to benchmark stages.

    Use the first stage whose marker appears anywhere in the stack. Skip
    samples without frames and retain the 20 most frequent leaf methods.
    """
    stages: Counter[str] = Counter()
    methods: Counter[str] = Counter()
    for event in recording["recording"]["events"]:
        frames: StackTrace = event["values"].get("stackTrace") or {}
        stack = []
        for frame in frames.get("frames", ()):
            method = frame["method"]
            stack.append(f"{method['type']['name'].split('/')[-1]}.{method['name']}")
        if not stack:
            continue
        methods[stack[0]] += 1
        ancestors = " ".join(stack)
        for stage, markers in STAGE_MARKERS.items():
            if any(marker in ancestors for marker in markers):
                stages[stage] += 1
                break
        else:
            stages["uncategorized"] += 1
    return {
        "samples": sum(stages.values()),
        "stages": stages,
        "top_methods": methods.most_common(20),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jfr_json", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(json.loads(args.jfr_json.read_text())), indent=2))
