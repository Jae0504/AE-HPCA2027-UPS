#!/usr/bin/env bash
# run_build.sh — fetch the submodules and build them (hnswlib, QPL).
#
#   1. hnswlib (submodule, header-only, pinned at ca42672): applies
#      patches/hnswlib-mmap-loader.patch, which adds the read-only mmap loader
#      (HierarchicalNSW::loadIndexReadOnly) that figure3 uses to open the ~500 GB
#      SIFT1B graph without copying it into RAM. The loader is compiled only when
#      figure3/mapped_file.hpp is on the include path; every other hnswlib
#      behaviour is unchanged. Already applied -> skipped. A compile check then
#      builds a translation unit against the patched headers.
#   2. Intel QPL (submodule, v2.0.0): static library build/qpl/sources/libqpl.a
#      (Release, no tests/examples, libaccel-config loaded at run time). Used by
#      figure13/15/16/17/19 and table4.
#
# Figures 15-19 and table4 build their own copied hnswlib sources with their
# run_all.sh; only figure3 uses this submodule.
#
# Usage: bash run_build.sh [--jobs N]
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
JOBS="$(nproc)"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --jobs) JOBS="$2"; shift 2 ;;
    -h|--help) grep '^#' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "Unknown argument: $1" >&2; exit 1 ;;
  esac
done

# Fetch the submodules only if their sources are missing (never resets local state).
if [[ ! -f "$ROOT/hnswlib/hnswlib/hnswlib.h" || ! -f "$ROOT/qpl/CMakeLists.txt" ]]; then
  echo "=== [build] fetching submodules ==="
  git -C "$ROOT" submodule update --init --recursive
fi

echo "=== [build] hnswlib: mmap loader patch ==="
PATCH="$ROOT/patches/hnswlib-mmap-loader.patch"
if git -C "$ROOT/hnswlib" apply --reverse --check "$PATCH" 2>/dev/null; then
  echo "already applied"
elif git -C "$ROOT/hnswlib" apply --check "$PATCH" 2>/dev/null; then
  git -C "$ROOT/hnswlib" apply "$PATCH"
  echo "applied $PATCH"
else
  echo "ERROR: $PATCH does not apply to hnswlib/ ($(git -C "$ROOT/hnswlib" rev-parse --short HEAD))." >&2
  echo "  Expected commit ca42672 without other local changes (git -C hnswlib status)." >&2
  exit 1
fi
CHECK="$(mktemp -d)"; trap 'rm -rf "$CHECK"' EXIT
cat > "$CHECK/check.cpp" <<'EOF'
#include <hnswlib/hnswlib.h>
#ifndef HNSWLIB_HAVE_MMAP_LOADER
#error "mmap loader not enabled"
#endif
int main() {
    hnswlib::L2Space space(4);
    hnswlib::HierarchicalNSW<float> index(&space);
    (void)&hnswlib::HierarchicalNSW<float>::loadIndexReadOnly;
    return 0;
}
EOF
"${CXX:-g++}" -std=c++17 -O1 -I"$ROOT/hnswlib" -I"$ROOT/figure3" "$CHECK/check.cpp" -o "$CHECK/check" -pthread
"$CHECK/check"
echo "hnswlib OK (loadIndexReadOnly available)"

echo "=== [build] QPL ==="
make -C "$ROOT" qpl JOBS="$JOBS"
test -f "$ROOT/build/qpl/sources/libqpl.a"
echo "QPL OK: $ROOT/build/qpl/sources/libqpl.a"
