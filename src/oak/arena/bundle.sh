#!/usr/bin/env bash
# Assembles pkmn.ai's native rby5 bundle in DIST (https://pkmn.ai/rules:
# executable ./run at the root, <= 500 MiB unpacked and compressed, <= 25,000 entries).
# DIST must already hold python/ (standalone CPython with numpy) and net.bin
# (from `python -m oak.nn.rby5_export`), and env.so + rby5net.so must be built
# in src/oak/_native/Release/ for that Python.
#
#   src/oak/arena/bundle.sh DIST [POOL_FILE]
set -euo pipefail
[ $# -ge 1 ] && [ $# -le 2 ] || { sed -n 2,9p "$0"; exit 2; }
repo=$(cd "$(dirname "$0")/../../.." && pwd)
dist=$1
pool=${2:-$repo/src/oak/arena/oak1500.txt}
py=$dist/python/bin/python3
[ -x "$py" ] || { echo "no $py" >&2; exit 1; }
[ -f "$dist/net.bin" ] || { echo "no $dist/net.bin" >&2; exit 1; }
[ -f "$pool" ] || { echo "no $pool" >&2; exit 1; }

app=$dist/app/oak
rm -rf "$dist/app"
mkdir -p "$app/_native/Release" "$app/nn" "$app/search/mmd" "$app/arena"
cp "$repo/src/oak/__init__.py" "$repo/src/oak/env.py" "$app/"
cp "$repo/src/oak/_native/Release/env.so" "$repo/src/oak/_native/Release/rby5net.so" "$app/_native/Release/"
cp "$repo/src/oak/nn/__init__.py" "$repo/src/oak/nn/rby5_native.py" "$repo/src/oak/nn/rby5_export.py" "$app/nn/"
cp "$repo/src/oak/search/__init__.py" "$repo/src/oak/search/rby5_native.py" "$app/search/"
cp "$repo/src/oak/search/mmd/__init__.py" "$repo/src/oak/search/mmd/solver.py" "$app/search/mmd/"
cp "$repo/src/oak/arena/__init__.py" "$repo/src/oak/arena/main.py" "$app/arena/"
cp "$pool" "$dist/oak1500.txt"

if [ "$(uname)" = Darwin ]; then
  for so in "$app"/_native/Release/*.so; do
    omp=$(otool -L "$so" | awk '/libomp/ {print $1}')
    [ -n "$omp" ] || continue
    if [ ! -f "$app/_native/Release/libomp.dylib" ]; then
      cp "${OMP_DIR:?set OMP_DIR to the libomp prefix}/lib/libomp.dylib" "$app/_native/Release/libomp.dylib"
      chmod u+w "$app/_native/Release/libomp.dylib"
      install_name_tool -id @loader_path/libomp.dylib "$app/_native/Release/libomp.dylib"
    fi
    install_name_tool -change "$omp" @loader_path/libomp.dylib "$so"
  done
fi

run_args="${RUN_ARGS:---algo rd_mat --depth 4 --rounds 4 --budget 8177 --budget-tiers 2044,4088,8177,16355 --target-sec 8.0 --temp 1.0 --clip 1.0 --rollout-temp 1.0 --rollout-clip 0.0}"
cat > "$dist/run" <<EOF
#!/bin/bash
# pkmn.ai entry point: torch-free Oak rby5 Metal bot (oak.arena.main).
DIR="\$(cd "\$(dirname "\${BASH_SOURCE[0]}")" && pwd)"
export OAK_MINIMAL=1 PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONPATH="\$DIR/app"
exec "\$DIR/python/bin/python3" -s -u -m oak.arena.main --net "\$DIR/net.bin" --pool "\$DIR/oak1500.txt" --gpu mps $run_args "\$@"
EOF
chmod +x "$dist/run"

# Prune stdlib/test files never imported at runtime
lib=$(ls -d "$dist"/python/lib/python3.* | head -1)
rm -rf "$dist/python/include" "$dist/python/share" "$dist/python/lib/pkgconfig" \
  "$lib"/{test,idlelib,tkinter,turtledemo,ensurepip,pydoc_data,lib2to3} \
  "$dist"/python/lib/libtcl* "$dist"/python/lib/libtk* "$dist"/python/lib/tcl* "$dist"/python/lib/tk* \
  "$lib"/config-* "$lib"/site-packages/{pip,setuptools}* "$lib"/site-packages/numpy/*/tests \
  "$lib"/site-packages/numpy/tests "$lib"/site-packages/numpy/_pyinstaller
find "$dist" -name '*.a' -delete
find "$dist" -name '*.pyi' -delete

# Strip and ad-hoc sign on macOS arm64
find "$dist" -type f \( -name '*.so' -o -name '*.dylib' -o -path '*/bin/python3*' \) | while read -r f; do
  chmod u+w "$f"
  if [ "$(uname)" = Darwin ]; then
    strip -x "$f" 2>/dev/null || true
    codesign --force --sign - "$f" 2>/dev/null || true
  else
    strip --strip-unneeded "$f" 2>/dev/null || true
  fi
done

"$py" - "$dist" <<'EOF'
import os, sys
root = sys.argv[1]
files, entries = 0, 0
for dp, dn, fn in os.walk(root, followlinks=False):
    entries += len(dn) + len(fn)
    files += sum(os.path.getsize(os.path.join(dp, f)) for f in fn if not os.path.islink(os.path.join(dp, f)))
print(f"bundle: {files / 2**20:.1f} MiB unpacked, {entries} entries (limits 500 MiB, 25000)")
assert files <= 500 * 2**20 and entries <= 25000
EOF
