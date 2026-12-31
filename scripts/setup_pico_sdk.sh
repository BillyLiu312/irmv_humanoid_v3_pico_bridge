#!/usr/bin/env bash
# Run on the Linux machine that will receive Pico data. Needs cmake, g++, and
# an installed XRoboToolkit PC Service. This script does not start the service.
set -euo pipefail
project_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project_root"
uv sync --frozen --python 3.10 --inexact
case $(uname -m) in
  x86_64) sdk_suffix='' ;;
  aarch64) sdk_suffix='/aarch64' ;;
  *) echo 'Supported SDK architectures: x86_64 or aarch64' >&2; exit 1 ;;
esac
if [[ ! -d external/XRoboToolkit-PC-Service/.git ]]; then
  git clone https://github.com/XR-Robotics/XRoboToolkit-PC-Service.git external/XRoboToolkit-PC-Service
fi
if [[ ! -d external/XRoboToolkit-PC-Service-Pybind/.git ]]; then
  git clone https://github.com/YanjieZe/XRoboToolkit-PC-Service-Pybind.git external/XRoboToolkit-PC-Service-Pybind
fi
sdk_source="$project_root/external/XRoboToolkit-PC-Service/RoboticsService/PXREARobotSDK"
binding_dir="$project_root/external/XRoboToolkit-PC-Service-Pybind"
bash -c 'cd "$1" && bash build.sh' _ "$sdk_source"
mkdir -p "$binding_dir/include$sdk_suffix" "$binding_dir/lib$sdk_suffix"
cp "$sdk_source/PXREARobotSDK.h" "$binding_dir/include$sdk_suffix/"
cp -a "$sdk_source/nlohmann" "$binding_dir/include$sdk_suffix/"
cp "$sdk_source/build/libPXREARobotSDK.so" "$binding_dir/lib$sdk_suffix/"
uv pip install --python .venv/bin/python pybind11 setuptools wheel
pybind11_DIR=$(uv run --frozen python -c 'import pybind11; print(pybind11.get_cmake_dir())')
export pybind11_DIR
uv pip install --python .venv/bin/python --no-build-isolation -e "$binding_dir"
.venv/bin/python -c 'import xrobotoolkit_sdk; print("Pico Python binding imports successfully")'
