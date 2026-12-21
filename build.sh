#!/bin/bash
# Repack using the embedded, relocatable runtime from the published tarball.
set -euo pipefail
cd "$(dirname "$0")"
name=DuskVR-3.2-Online-Ubuntu-x86_64-RTX5090.tar.xz
out="${OUTPUT:-dist}"
mkdir -p "$out"
stage=$(mktemp -d "$out/.repack-XXXXXX")
root="$stage/DuskVR"
mkdir -p "$root/app" "$root/models/Qwen3.5-4B"
if [[ $# == 1 ]]; then
  cp -a "$1" "$root/runtime"
else
  runtime_archive=DuskVR-3.0-Online-Ubuntu-x86_64-RTX5090.tar.xz
  (cd release && sha256sum --check "$runtime_archive.sha256")
  tar -xJf "release/$runtime_archive" -C "$stage" DuskVR/runtime
fi
test ! -e "$root/runtime/lib/python3.10/site-packages"
cp -a app/*.py app/lock.json app/scenes.json app/assets "$root/app/"
cp -a web licenses 打开方法.txt "$root/"
cp -a models/Qwen3.5-4B/{README.md,LICENSE,SOURCE.txt} "$root/models/Qwen3.5-4B/"
gcc -Wall -Wextra -Werror -O2 -s launcher.c -o "$root/Start-DuskVR"
gcc -Wall -Wextra -Werror -O2 -s -DPICO launcher.c -o "$root/Start-PICO"
python3 -IB - "$root" <<'PY'
from pathlib import Path
import sys,ast
root=Path(sys.argv[1])
for p in (root/'app').glob('*.py'):ast.parse(p.read_text(),feature_version=(3,10))
for p in root.rglob('*'):
    assert not p.is_symlink(),p
    if p.is_file():
        assert p.suffix not in ('.pyc','.onnx','.safetensors','.npz','.STL','.whl'),p
        assert b'/home/' not in p.read_bytes() if 'runtime' not in p.parts else True,p
        p.chmod(0o755 if p.name in ('Start-DuskVR','Start-PICO','python3.10') else 0o644)
    else:p.chmod(0o755)
assert len(list((root/'app/assets').glob('*.pt')))==5
PY
tar --sort=name --mtime='2026-12-21 00:00:00 UTC' --numeric-owner --owner=0 --group=0 --mode=go-w -C "$stage" -cf - DuskVR | xz -T2 -6 > "$out/$name.tmp"
mv "$out/$name.tmp" "$out/$name"
(cd "$out" && sha256sum "$name" > "$name.sha256" && sha256sum -c "$name.sha256")
printf '%s\n' "$root"
