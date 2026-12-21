#!/usr/bin/env bash
# Assemble vllm/_genesis for the container: pinned Genesis plus the Glimmer package.
# Usage: build.sh [OUT]   (default deploy; OUT/_genesis is created)
set -euo pipefail
cd "$(dirname "$0")"
out=${1:-deploy}
# A running server bind-mounts deploy/_genesis: deleting it under a live container empties the mount
# for every process the server spawns later.
if [[ $out == deploy ]] && docker ps -q --filter name=glimmer-genesis | grep -q .; then
    echo "a server container is using deploy/: stop it before rebuilding" >&2
    exit 1
fi
rm -rf "$out/_genesis"
mkdir -p "$out"
cp -a ../vllm/_genesis "$out/_genesis"
cp -a genesis_glimmer "$out/_genesis/glimmer"
mkdir -p "$out/_genesis/glimmer/cuda"
cp cuda/fusions.cu cuda/glimmer_attn.cu cuda/sk30_glimmer.cu cuda/glimmer_common.cuh "$out/_genesis/glimmer/cuda/"
find "$out/_genesis" -name __pycache__ -prune -exec rm -rf {} +
# PN159 candidate subset: Glimmer token order (make_pn159.py). Qwen's order has ids beyond Glimmer's
# 202,048-token vocabulary, so a missing file must stop the build.
# work/ holds the order from your own calibration run (make_pn159.py); otherwise the bundled one is used.
order=work/pn159_orden_glimmer.npy
[[ -f $order ]] || order=pn159_orden_glimmer.npy
if [[ ! -f $order ]]; then
    echo "pn159_orden_glimmer.npy is missing: run make_pn159.py first" >&2
    exit 1
fi
cp "$order" "$out/_genesis/datos/pn159_orden.npy"
GLIMMER_OUT=$out python3 - <<'PY'
import os
p = os.path.join(os.environ["GLIMMER_OUT"], "_genesis/plugins_arranque.py")
s = open(p).read()
anchor = "\ndef _avisar_si_falta_disco"
hook = (
    "\n    # Genesis Glimmer: model and attention backend. A failure must stop the server, because the\n"
    "    # rotated checkpoint would otherwise load into the stock class and generate garbage.\n"
    "    from vllm._genesis.glimmer.plugin import cargar as _glimmer_cargar\n"
    "    _glimmer_cargar()\n\n"
)
assert s.count(anchor) == 1
s = s.replace(anchor, hook + anchor)
# Genesis's tree installer needs Qwen's GDN tape (PN122) and refuses with an error. On Glimmer the tree
# is installed by vllm._genesis.glimmer.tree, from the hook above.
old = 'if _prendido("GENESIS_ENABLE_ARBOL"):'
assert s.count(old) == 1
s = s.replace(old, 'if _prendido("GENESIS_ENABLE_ARBOL") and not _prendido("GENESIS_GLIMMER"):')
open(p, "w").write(s)
PY
echo "deploy ready: $(find "$out/_genesis" -type f | wc -l) files in $out/_genesis"

