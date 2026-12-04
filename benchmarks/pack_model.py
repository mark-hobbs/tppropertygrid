"""Create an offline model pack from the live-object Java export."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import cast
from zipfile import ZipFile

BENCHMARK_SHA = "300ee17e2bb9fe0c811e7a12e15a178c1f1f3b76"
NEQSIM_VERSION = "3.30.0"


def scalar(value: str) -> str | int | float | bool:
    """Parse a Java export field as a Boolean, integer, float or string."""
    if value in ("true", "false"):
        return value == "true"
    for convert in (int, float):
        try:
            return convert(value)
        except ValueError:
            pass
    return value


def pack(directory: Path, jar: Path) -> dict[str, object]:
    """Validate the Java export and assemble the model pack with JAR and data hashes."""
    with (directory / "components.tsv").open() as file:
        *components, methane = [
            {key: scalar(value) for key, value in row.items()}
            for row in csv.DictReader(file, delimiter="\t")
        ]
    with (directory / "interactions.tsv").open() as file:
        interactions = [
            [float(value) for value in row] for row in csv.reader(file, delimiter="\t")
        ]
    with (directory / "model.tsv").open() as file:
        flags = {key: scalar(value) for key, value in csv.reader(file, delimiter="\t")}
    transport: dict[str, list[float] | list[list[float]] | list[str]] = {}
    with (directory / "transport.tsv").open() as file:
        for key, *fields in csv.reader(file, delimiter="\t"):
            if len(fields) == 2:
                matrix = transport.setdefault(key, [])
                if int(fields[0]) != len(matrix):
                    raise ValueError(f"Out-of-order matrix row in {key}")
                matrix.append(json.loads(fields[1]))
            elif fields[0].startswith("["):
                values = json.loads(fields[0])
                if key in transport and transport[key] != values:
                    raise ValueError(f"Phase-specific coefficients in {key}")
                transport[key] = values
            else:
                transport[key] = fields

    n = len(components)
    if n != 20 or components[-1]["name"] != "nC15":
        raise ValueError("Unexpected benchmark component set")
    total_moles = cast(float, flags["total_moles"])
    if sum(cast(float, c["moles"]) for c in components) != total_moles:
        raise ValueError("Unexpected total moles")
    if any(
        abs(cast(float, c["z"]) - cast(float, c["moles"]) / total_moles) > 2e-16
        for c in components
    ):
        raise ValueError("Unexpected feed normalization")
    if len(interactions) != n or any(len(row) != n for row in interactions):
        raise ValueError("Unexpected interaction matrix shape")
    if any(
        interactions[i][j] != interactions[j][i] for i in range(n) for j in range(n)
    ):
        raise ValueError("Asymmetric classic mixing interaction matrix")
    if interactions[0][1] != -0.019997 or interactions[1][2] != 0.12:
        raise ValueError("Unexpected non-hydrocarbon interactions")
    with ZipFile(jar) as archive:
        data_hashes = {
            path: hashlib.sha256(archive.read(path)).hexdigest()
            for path in ("data/COMP.csv", "data/COMP_EXT.csv", "data/INTER.csv")
        }
    with jar.open("rb") as stream:
        jar_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    return {
        "schema_version": 1,
        "benchmark_sha": BENCHMARK_SHA,
        "neqsim_version": NEQSIM_VERSION,
        "neqsim_jar_sha256": jar_hash,
        "data_sha256": data_hashes,
        "scaled_volume_m3_mol": 1e-5,
        "flags": flags,
        "components": components,
        "binary_interactions": interactions,
        "methane_srk": methane,
        "transport": transport,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("jar", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(pack(args.directory, args.jar), indent=2) + "\n")
