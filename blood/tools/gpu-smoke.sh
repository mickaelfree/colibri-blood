#!/bin/sh
# From blood/: make -C gpu && tools/gpu-smoke.sh [cuda|vulkan]
# Optional GPU_LIB_DIR selects a directory containing already built plugins.
# GPU_SMOKE_LARGE=1 also checks a 131 MiB packed matrix across tile boundaries.
set -eu
cd "$(dirname "$0")/.."
if [ "$#" -eq 0 ]; then set -- cuda vulkan; fi
libdir=${GPU_LIB_DIR:-.}
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
trap 'exit 1' HUP INT TERM
mkdir -p "$tmp/project/gpu"
cp package.blood package.lock gpu.blood math.blood model.blood gguf_quant.blood "$tmp/project/"
cp gpu/loader.c gpu/api.h gpu/graph.h "$tmp/project/gpu/"
cp tools/gpu-smoke.blood.in "$tmp/project/main.blood"
for backend do
    case "$backend" in
        cuda|vulkan) cp "$libdir/libcolibri_$backend.so" "$tmp/project/" ;;
        *) echo "usage: tools/gpu-smoke.sh [cuda|vulkan]" >&2; exit 2 ;;
    esac
done
# Exercise the exact Blood FFI and sibling-library loader used by the CLI.
# Keep the smoke entry point and the compiler's database outside the project.
cd "$tmp/project"
git init -q .
export BLOOD_DB="$tmp/db"
blood load .
blood check
blood build -o gpu-smoke
for backend do
    ./gpu-smoke "$backend" "${GPU_SMOKE_LARGE:-0}"
done
