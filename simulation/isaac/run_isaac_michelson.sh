#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
isaac_python=${ISAAC_SIM_PYTHON:-"$HOME/Documents/isaacsim/isaac-sim-standalone-5.1.0-linux-x86_64/python.sh"}
if [[ ! -x "$isaac_python" ]]; then
  printf 'Isaac Sim python.sh not found: %s\nSet ISAAC_SIM_PYTHON to your Isaac Sim python.sh path.\n' "$isaac_python" >&2
  exit 1
fi
mkdir -p runs
args=("$@")
simulation_args=()
replay=false
live=false
for ((i=0; i<${#args[@]}; i++)); do
  if [[ ${args[i]} == --replay ]]; then
    replay=true
    continue
  fi
  if [[ ${args[i]} == --view ]]; then
    live=true
  fi
  if [[ ${args[i]} == --output ]]; then
    output=${args[i+1]-}
  elif [[ ${args[i]} == --output=* ]]; then
    output=${args[i]#--output=}
  fi
  simulation_args+=("${args[i]}")
done
if $replay && { $live || [[ -z ${output-} ]]; }; then
  printf 'Use --replay with --output and leave out --view.\n' >&2
  exit 2
fi
if [[ -n ${output-} && ( -e $output || -L $output ) ]]; then
  printf 'Isaac output directory already exists: %s\nChoose a new --output path; the existing run is preserved.\n' "$output" >&2
  exit 2
fi
run_log=${output:+${output%/}.log}
run_log=${run_log:-runs/isaac-michelson-current.log}
mkdir -p -- "$(dirname -- "$run_log")"
printf 'Starting Isaac Sim. Run log: %s\n' "$run_log"
if env -u PYTHONPATH -u ROS_DISTRO -u CONDA_PREFIX -u CONDA_DEFAULT_ENV \
  "$isaac_python" \
  simulation/isaac/isaac_michelson.py "${simulation_args[@]}" >"$run_log" 2>&1; then
  if $replay; then
    exec bash simulation/isaac/run_isaac_michelson_replay.sh --folder "$output" --fps 30
  fi
else
  code=$?
  tail -n 24 "$run_log" >&2
  if $replay && [[ -s $output/result.json && -s $output/physx-trajectory.npz && -s $output/scene.usda ]]; then
    printf 'Simulation stopped. Opening the saved partial trajectory.\n' >&2
    bash simulation/isaac/run_isaac_michelson_replay.sh --folder "$output" --fps 30 || true
  fi
  exit "$code"
fi
