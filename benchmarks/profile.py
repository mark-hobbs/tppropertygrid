"""Attribute Java Flight Recorder execution samples to the benchmark stages."""

import argparse
from collections import Counter
import json
from pathlib import Path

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


def summarize(recording):
    stages, methods = Counter(), Counter()
    for event in recording["recording"]["events"]:
        frames = event["values"].get("stackTrace") or {}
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
