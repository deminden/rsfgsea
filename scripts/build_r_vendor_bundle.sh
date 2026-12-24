#!/usr/bin/env bash
# Build the offline Cargo bundle (vendor.tar.xz) that goes into the R source
# tarball. The bundle is generated (locally or in CI) and never committed.
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
rust_root="$repo_root/r-pkg/rsfgseaR/src/rust"
vendor_tarball="$rust_root/vendor.tar.xz"
python_bin="${PYTHON:-}"

if [[ -z "$python_bin" ]]; then
  python_bin="$(command -v python3 || command -v python || true)"
fi
if [[ -z "$python_bin" ]]; then
  echo "Neither python3 nor python was found on PATH" >&2
  exit 1
fi

tmp_vendor_dir="$(mktemp -d)"

cleanup() {
  rm -rf "$tmp_vendor_dir"
}
trap cleanup EXIT

cargo vendor --locked --manifest-path "$rust_root/Cargo.toml" "$tmp_vendor_dir" >/dev/null

rm -f "$vendor_tarball"
"$python_bin" - "$tmp_vendor_dir" "$vendor_tarball" <<'PY'
import os
import sys
import tarfile
from pathlib import Path

src = Path(sys.argv[1])
out = Path(sys.argv[2])


def reset_metadata(info: tarfile.TarInfo) -> tarfile.TarInfo:
    info.uid = 0
    info.gid = 0
    info.uname = ""
    info.gname = ""
    info.mtime = 0
    return info


with tarfile.open(out, "w:xz") as tar:
    for path in sorted(src.rglob("*")):
        arcname = Path(".") / path.relative_to(src)
        tar.add(path, arcname=os.fspath(arcname), recursive=False, filter=reset_metadata)
PY

echo "Built offline Cargo bundle at $vendor_tarball"
