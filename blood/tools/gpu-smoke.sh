#!/bin/sh
# From blood/: make -C gpu && tools/gpu-smoke.sh [cuda|vulkan]
# Optional GPU_LIB_DIR selects a directory containing already built kernels.
# GPU_SMOKE_LARGE=1 also checks a 131 MiB packed matrix across tile boundaries.
set -eu
cd "$(dirname "$0")/.."
if [ "$#" -eq 0 ]; then set -- cuda vulkan; fi
libdir=${GPU_LIB_DIR:-.}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
trap 'exit 1' HUP INT TERM
mkdir -p "$tmp/project"
cp package.blood package.lock gpu.blood driver.blood vk_types.blood cuda.blood vulkan.blood vk_tensor.blood vk_schedule.blood gpu_graph.blood tensor_schedule.blood math.blood model.blood gguf_quant.blood "$tmp/project/"
cp tools/gpu-smoke.blood.in "$tmp/project/main.blood"
for backend do
    case "$backend" in
        cuda) cp "$libdir/colibri-cuda.fatbin" "$tmp/project/" ;;
        vulkan) cp -R "$libdir/colibri-vulkan" "$tmp/project/" ;;
        *) echo "usage: tools/gpu-smoke.sh [cuda|vulkan]" >&2; exit 2 ;;
    esac
done
# Exercise the exact Blood FFI and kernel loader used by the CLI.
# Keep the smoke entry point and the compiler's database outside the project.
cd "$tmp/project"
git init -q .
export BLOOD_DB="$tmp/db"
blood load .
blood check
blood build colibri.main -o gpu-smoke
for backend do
    ./gpu-smoke "$backend" "${GPU_SMOKE_LARGE:-0}"
done
