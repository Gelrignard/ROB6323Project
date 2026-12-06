#!/usr/bin/env bash
set -euo pipefail
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
ROOT="${ROOT:-$HOME/isaac/g1_wind_sac_14dof}"
(cd "$HERE" && sha256sum -c audit/SHA256SUMS.txt)
test -d "$ROOT/G1script"
for f in "$HERE"/source/*.py; do
    target="$ROOT/G1script/$(basename "$f")"
    if [[ -e "$target" ]] && ! cmp -s -- "$f" "$target"; then
        echo "Refusing to overwrite different source: $target" >&2
        exit 1
    fi
done
for f in "$HERE"/source/*.py; do
    target="$ROOT/G1script/$(basename "$f")"
    if [[ ! -e "$target" ]]; then cp -- "$f" "$target"; fi
    cmp -- "$f" "$target"
done
