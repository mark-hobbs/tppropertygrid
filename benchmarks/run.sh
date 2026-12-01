#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
benchmark_sha=300ee17e2bb9fe0c811e7a12e15a178c1f1f3b76
benchmark=$(realpath "${1:?usage: benchmarks/run.sh /path/to/neqsim-benchmark [output-directory]}")
output=$(realpath -m "${2:-$repo/reference-output}")
python_executable=${PYTHON:-python3}
java_executable=${JAVA_HOME:+$JAVA_HOME/bin/}java
javac_executable=${JAVA_HOME:+$JAVA_HOME/bin/}javac
maven_repository=${MAVEN_REPOSITORY:-$HOME/.m2/repository}
jar="$maven_repository/com/equinor/neqsim/neqsim/3.30.0/neqsim-3.30.0.jar"

if [[ $(git -C "$benchmark" rev-parse HEAD) != "$benchmark_sha" ]]; then
  echo "Check out the pinned benchmark commit $benchmark_sha" >&2
  exit 1
fi
if [[ -n $(git -C "$benchmark" status --porcelain --untracked-files=no) ]]; then
  echo "Use a clean benchmark checkout" >&2
  exit 1
fi
mkdir -p "$output/classes"
(
  cd "$benchmark"
  PATH="${JAVA_HOME:+$JAVA_HOME/bin:}$PATH" mvn "-Dmaven.repo.local=$maven_repository" \
    -Dneqsim.version=3.30.0 -DskipTests clean package
)
cp="$output/classes:$benchmark/target/benchmarks.jar"
"$javac_executable" -cp "$cp" -d "$output/classes" "$repo/benchmarks/Export.java"

export_grid() {
  "$java_executable" -Xms512m -Xmx2g -cp "$cp" Export "$@"
}

"$java_executable" -version > "$output/java-version.txt" 2>&1
sha256sum "$jar" "$benchmark/target/benchmarks.jar" > "$output/jars.sha256"
lscpu > "$output/cpu.txt"

# Run JMH on its own. The sampling run, instrumentation and exports follow separately.
"$java_executable" -jar "$benchmark/target/benchmarks.jar" '.*PropertyTableBenchmark\.tpPropertyGrid$' \
  -bm avgt -tu ms -t 1 -f 1 -wf 0 -wi 1 -w 1ms -i 3 -r 1ms -jvmArgs '-Xms512m -Xmx2g' \
  -rf json -rff "$output/jmh.json"
"$java_executable" -Xms512m -Xmx2g -Xlog:jfr+startup=warning \
  "-XX:StartFlightRecording=settings=profile,filename=$output/serial.jfr" \
  -cp "$cp" Export checksum 150 150 > "$output/profile-checksum.log"
tail -n 1 "$output/profile-checksum.log" > "$output/150x150.upstream.txt"
jfr_executable=${JAVA_HOME:+$JAVA_HOME/bin/}jfr
"$jfr_executable" print --json --events jdk.ExecutionSample --stack-depth 64 "$output/serial.jfr" \
  > "$output/serial-samples.json"
"$python_executable" "$repo/benchmarks/profile.py" "$output/serial-samples.json" > "$output/java-sampling.json"

export_grid model "$output"
"$python_executable" "$repo/benchmarks/pack_model.py" "$output" "$jar" "$output/model-v1.json"

for shape in '1 1' '1 5' '5 1' '7 3' '0 5' '5 0' '5 5' '150 150'; do
  read -r pressures temperatures <<< "$shape"
  export_grid SERIAL "$output" "$pressures" "$temperatures"
  stem="${temperatures}x${pressures}"
  if [[ "$stem" != 150x150 ]]; then
    export_grid checksum "$pressures" "$temperatures" > "$output/$stem.upstream.txt"
  fi
  case "$stem" in
    5x5|150x150)
      for order in COLD ROW REVERSE; do
        export_grid "$order" "$output" "$pressures" "$temperatures"
      done
      options=(--plots)
      if [[ "$stem" == 5x5 ]]; then
        export_grid COLD_CONSTRUCTED "$output" "$pressures" "$temperatures"
        options+=(--orders cold cold_constructed row reverse)
      fi
      ;;
    *) options=(--orders) ;;
  esac
  "$python_executable" "$repo/benchmarks/check.py" "$output" "$output" \
    "$temperatures" "$pressures" "${options[@]}"
done

export_grid SERIAL "$output" 150 150 41 101
export_grid off-grid "$output"
"$python_executable" "$repo/benchmarks/check.py" "$output" "$output" 1 10 --off-grid
"$python_executable" "$repo/benchmarks/phase_map.py" "$output/150x150.npz" "$output/java-phase-map.png"
