#!/usr/bin/env bash
# Run a conversion or test script inside the pinned vLLM 0.29.0 image, offline, as your own user.
#
#   BF16=/path/to/Muse-Glimmer-1.5-30B-bf16  ASSISTANT=/path/to/Muse-Glimmer-1.5-30B-assistant \
#     ./sandbox.sh [--gpu] python3 SCRIPT.py ARGS...
#
# Mounts: this directory read-only at /port (working directory), ./work read-write at /work,
# $BF16 at /bf16 and $ASSISTANT at /assistant (both read-only, optional). calibration.py needs pyarrow, which
# the image lacks: run it on the host instead (pip install pyarrow tokenizers jinja2 numpy).
# --gpu exposes both GPUs. Without it the container sees no GPU.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p work
image=${IMAGE:-vllm/vllm-openai:v0.29.0}
gpu=()
if [[ ${1:-} == --gpu ]]; then
    shift
    gpu=(--gpus all --ipc=host -e CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1})
fi
src=()
# After build.sh, the assembled Genesis + Glimmer package is visible as vllm._genesis (tests need it).
[[ -d deploy/_genesis ]] && src+=(-v "$PWD/deploy/_genesis:/usr/local/lib/python3.12/dist-packages/vllm/_genesis:ro")
[[ -n ${BF16:-} ]] && src+=(-v "$BF16:/bf16:ro")
[[ -n ${ASSISTANT:-} ]] && src+=(-v "$ASSISTANT:/assistant:ro")
exec docker run --rm --network none --hostname localhost "${gpu[@]}" --user "$(id -u):$(id -g)" \
  -e GLOO_SOCKET_IFNAME=lo -e NCCL_SOCKET_IFNAME=lo -e NCCL_P2P_LEVEL=SYS -e NCCL_NVLS_ENABLE=0 \
  -e HOME=/work -e PYTHONDONTWRITEBYTECODE=1 -e TORCH_CUDA_ARCH_LIST=8.6 -e MAX_JOBS=1 -e OMP_NUM_THREADS=2 \
  -e GENESIS_MARLIN_S16_BUILD=/work/marlin -e GENESIS_ENABLE_PN130_MARLIN_S16=1 \
  -e GENESIS_ENABLE_PN152_AR_P2P=1 -e GENESIS_PN152_MIN_I8=1 \
  -v "$PWD:/port:ro" -v "$PWD/..:/genesis:ro" -e GENESIS_ROOT=/genesis -v "$PWD/work:/work" "${src[@]}" \
  -w /port --entrypoint /usr/bin/env "$image" "$@"
