#!/usr/bin/env bash
# Pull the surface importer from a sediment-interface checkout into this repo.
#
#   bash dev/sync_surface.sh [path-to-sediment-interface]
#
# surface.js is owned by sediment-interface, where it is changed and checked
# (dev/surface_checks.js). The copy here is that file under a two-line header.
# dev/surface.lock records the commit and the hash of the file's body, and
# dev/section_checks.js fails if the copy no longer matches it. To change the
# importer, change it in sediment-interface, commit there, then run this.
set -euo pipefail
here="$(cd "$(dirname "$0")/.." && pwd)"
src="${1:-/mnt/vault/projects/sediment-interface}"
[ -d "$src/.git" ] || { echo "not a git checkout: $src" >&2; exit 1; }
if [ -n "$(git -C "$src" status --porcelain -- surface.js)" ]; then
  echo "uncommitted changes to surface.js in $src; commit them first" >&2; exit 1
fi
commit="$(git -C "$src" rev-parse HEAD)"
{
  echo "// Vendored from bradcantrell/sediment-interface (surface.js), where it is changed and checked (dev/surface_checks.js)."
  echo "// Written by dev/sync_surface.sh. Do not edit. The flume uses parseOBJ, heightGrid and section."
  git -C "$src" show HEAD:surface.js
} > "$here/surface.js"
{
  echo "# Written by dev/sync_surface.sh. Do not edit."
  echo "source bradcantrell/sediment-interface"
  echo "commit $commit"
  echo "sha256 $(tail -n +3 "$here/surface.js" | sha256sum | cut -d' ' -f1) surface.js (without its two-line header)"
} > "$here/dev/surface.lock"
echo "synced surface.js from $src at ${commit:0:7}"
