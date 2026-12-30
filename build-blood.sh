#!/bin/sh
# Linux. The CLI only needs Blood and Clang. Build extra targets on request.
set -eu
root=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
out=${OUT:-"$root/dist-blood"}
mkdir -p "$out"
out=$(CDPATH= cd -- "$out" && pwd)
db=$(mktemp -d)
trap 'rm -rf "$db"' EXIT
trap 'exit 1' HUP INT TERM
compile() (
    cd "$root/$1"
    export BLOOD_DB="$db/$1"
    blood load .
    blood check
    blood build "$3" -o "$out/$2"
)
compile blood colibri-blood colibri.main
for target do
    case "$target" in
        cuda|vulkan) make -C "$root/blood/gpu" OUT="$out" "$target" ;;
        llama)
            (cd "$root/blood" && BLOOD_DB="$db/blood" blood build colibri.llama.main -o "$out/llama-blood")
            ;;
        desktop)
            compile blood-desktop colibri-blood-desktop desktop.main
            cat >"$out/colibri-gui" <<'LAUNCH'
#!/bin/sh
set -eu
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
exec "$here/colibri-blood-desktop" "${1:-}" "$here/colibri-blood" "${2:-cpu}"
LAUNCH
            chmod +x "$out/colibri-gui"
            ;;
        *) echo "usage: $0 [cuda] [vulkan] [desktop] [llama]" >&2; exit 2 ;;
    esac
done
printf 'Built in %s\n' "$out"
