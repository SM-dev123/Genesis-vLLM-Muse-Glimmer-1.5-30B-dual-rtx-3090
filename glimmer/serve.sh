#!/usr/bin/env bash
# Genesis + Muse Glimmer 1.5 30B, OpenAI-compatible server on two RTX 3090s (TP2).
#
#   ./build.sh                                   # once: pinned Genesis + genesis_glimmer -> deploy/_genesis
#   MODELS=/path/to/weights ./serve.sh            # MODELS holds target/ and draft/
#
# Env: HOST (127.0.0.1), PORT (8000), NAME (glimmer-genesis), API_KEY (optional, passed to --api-key),
#      SPEC_K (8, 0 = no draft), UTIL (0.95) or KV_BYTES, MAX_SEQS (11), MAXLEN (1048576),
#      L2_BYTES (12884901888 = 12 GiB host-RAM KV tier, 0 = off), GROUP (PN146, 8),
#      CHECKPOINT=1 (adds /checkpoint/prepare|restore|status for CRIU + cuda-checkpoint snapshots; token in
#      work/checkpoint-token), EXTRA_ENV ("K=V K=V"), EXTRA_ARGS, IMAGE (vllm/vllm-openai:v0.29.0).
# The first start compiles the PN130 Marlin build and torch.compile caches into ./work (several minutes).
# Logs: docker logs -f $NAME
set -euo pipefail
cd "$(dirname "$0")"
: "${MODELS:?set MODELS to the folder that contains target/ and draft/}"
[[ -d deploy/_genesis ]] || { echo "deploy/_genesis is missing: run ./build.sh first" >&2; exit 1; }
mkdir -p work/home
name=${NAME:-glimmer-genesis}
host=${HOST:-127.0.0.1}
port=${PORT:-8000}
l2=${L2_BYTES:-12884901888}
image=${IMAGE:-vllm/vllm-openai:v0.29.0}
env_file=work/serve-$name.env
cat > "$env_file" <<EOF
HOME=/work/home
VLLM_CACHE_ROOT=/work/home/vllm
TORCHINDUCTOR_CACHE_DIR=/work/home/torchinductor
TRITON_CACHE_DIR=/work/home/triton
VLLM_LOGGING_CONFIG_PATH=/port/logging.json
VLLM_LOGGING_LEVEL=INFO
GENESIS_LOG_LEVEL=INFO
GENESIS_VERBOSE=0
PYTHONDONTWRITEBYTECODE=1
HF_HUB_OFFLINE=1
TRANSFORMERS_OFFLINE=1
DO_NOT_TRACK=1
NCCL_P2P_DISABLE=0
NCCL_P2P_LEVEL=PHB
NCCL_CUMEM_ENABLE=0
NCCL_CUMEM_HOST_ENABLE=0
NCCL_NVLS_ENABLE=0
NCCL_SOCKET_IFNAME=lo
GLOO_SOCKET_IFNAME=lo
VLLM_SKIP_P2P_CHECK=0
GENESIS_GLIMMER=1
VLLM_MARLIN_INPUT_DTYPE=int8
VLLM_MARLIN_USE_ATOMIC_ADD=1
GENESIS_ENABLE_PN130_MARLIN_S16=1
GENESIS_MARLIN_S16_BUILD=/work/marlin
GENESIS_ENABLE_PN125_MARLIN_W4A8_ESCALAS=1
GENESIS_ENABLE_PN139_LM_HEAD_INT4=1
GENESIS_PN139_A8=1
GENESIS_ENABLE_PN124_TRITON_AMPERE=1
GENESIS_PN124_Q_MAX=16
GENESIS_PN124_VERIFICAR=0
GENESIS_PN124_Q3D=16
GENESIS_PN124_SK31=0
GENESIS_ENABLE_PN126_ROT_QK=1
GENESIS_PN126_ROT=hadamard
GENESIS_ENABLE_PN120_AR_INT8=1
GENESIS_PN120_M_MIN=512
GENESIS_PN120_GRUPO=64
GENESIS_ENABLE_B3_CUSTOM_AR=1
GENESIS_ENABLE_PN152_AR_P2P=1
GENESIS_PN152_MIN_I8=1
GENESIS_ENABLE_PN158_EMBED_P2P=1
GENESIS_ENABLE_PN153_LOGITS_RANGO=1
GENESIS_PN153_VERIFICAR=0
GENESIS_ENABLE_PN142_DFLASH2=1
GENESIS_ENABLE_PN149_ROT_BORRADOR=1
GENESIS_PN144_ESCALA_RESIDUAL=32
GENESIS_ENABLE_ARBOL=1
GENESIS_ARBOL_CERRADA=0
GENESIS_ENABLE_PN150_GRAFO_BORRADOR=1
GENESIS_ENABLE_PN157_BORRADOR_MARLIN=1
GENESIS_PN157_BITS_CONV=0
GENESIS_PN157_GRUPO_CONV=-1
GENESIS_ENABLE_PN160_BORRADOR_FUSION=0
GENESIS_ENABLE_PN161_BORRADOR_QKKV=0
GENESIS_ENABLE_PN162_BORRADOR_NORMA=0
GENESIS_ENABLE_PN159_VOCAB_BORRADOR=1
GENESIS_PN159_VOCAB=65536
GENESIS_PN159_SK28=0
GENESIS_PN159_DINAMICO=0
GENESIS_ENABLE_PN147_SANEO_SPEC=1
GENESIS_ENABLE_B5_REJECTION_SAMPLER=1
GENESIS_ENABLE_P82=1
GENESIS_ENABLE_P58_ASYNC_PLACEHOLDER_FIX=0
GENESIS_ENABLE_PN8_MTP_DRAFT_ONLINE_QUANT=0
GENESIS_ENABLE_P107_MTP_TRUNCATION_DETECTOR=1
GENESIS_ENABLE_PN145_SW_BLOCK_SIZE=1
GENESIS_ENABLE_PN146_GROUP_SIZE=1
GENESIS_PN146_GROUP_SIZE=${GROUP:-8}
GENESIS_ENABLE_PN81_KV_DISK_QUOTA=1
GENESIS_KV_DISK_MAX_GB=20
GENESIS_KV_DISK_CHECK_SECS=60
GENESIS_KV_DISK_ORPHAN_DAYS=3
GENESIS_KV_DISK_ORPHAN_CHECK_SECS=3600
GENESIS_KV_DISK_TARGET_RATIO=0.85
GENESIS_PN81_ASYNC=1
GENESIS_ENABLE_PN88_KV_TIER_METRICS=1
GENESIS_ENABLE_PN90_KV_DISK_WRITE_GATING=1
GENESIS_PN90_MAX_PENDING_MB=256
GENESIS_ENABLE_PN91_KV_LAZY_STREAMING=1
GENESIS_PN91_MAX_DEFER_SECONDS=15.0
GENESIS_PN91_MAX_DEFER_STEPS=400
GENESIS_PN100_RING_BLOCKS=32
GENESIS_DISABLE_PN97=1
GENESIS_ENABLE_PN92_KV_FP4_COMPRESSION=0
GENESIS_ENABLE_PN99_GPU_COMPRESSED_L2=0
GENESIS_ENABLE_PN121_PREEMPT_GUARD=1
GENESIS_ENABLE_PN169_SESION=1
GENESIS_ENABLE_PN171_BORRADOR_RECORTADO=1
GENESIS_PN171_SEGMENTO=14080
GENESIS_ENABLE_PN172_DESALOJO_SESION=0
GENESIS_ENABLE_PN174_UNLINK_L2=1
GENESIS_ENABLE_PN115_PID_GATING=1
GENESIS_PN115_KV_GATING=1
GENESIS_PN115_LATENCY_PID=0
GENESIS_PN115_MAX_CONCURRENT_PREFILLS=1
GENESIS_PN115_PROMPT_CORTO_TOKENS=2000
GENESIS_PN115_FALTAN_TOKENS=8192
GENESIS_PID_HEADROOM_RATIO=0.10
GENESIS_PID_MIN_CONCURRENCY=2
GENESIS_PID_HIGH_PRIO_THRESHOLD=0
GENESIS_ENABLE_PN173_CHUNK_DINAMICO=1
GENESIS_PN173_CHUNK_SOLO=2640
GENESIS_PN173_CHUNK_CON_DECODE=880
GENESIS_ENABLE_PN176_RECORTE_MM=1
GENESIS_PN176_POR_TURNO=4
GENESIS_ENABLE_P66_CUDAGRAPH_SIZE_FILTER=1
GENESIS_P66_GENERAR_TALLAS=1
GENESIS_P66_MAX_REQS=4
GENESIS_ENABLE_B2_FULL_CG=0
GENESIS_ENABLE_P100=0
GENESIS_ENABLE_PN129_FLASHINFER_DECODE_UNPIN=0
GENESIS_ENABLE_P61B_STREAMING_OVERLAP=1
GENESIS_ENABLE_P5B=1
GENESIS_ENABLE_PN19_SCOPED_MAX_SPLIT=1
GENESIS_ENABLE_PN131_SK18=0
GENESIS_ENABLE_PN148_ROT_DOWN=0
GENESIS_ENABLE_PN154_HAD_SALIDAS=0
GENESIS_ENABLE_PN155_BA_EN_QKVZ=0
GENESIS_ENABLE_PN156_NORMA_Q8=0
GENESIS_ENABLE_PN122_GDN_CINTA=0
GENESIS_ENABLE_PN170_L2_GDN=0
GENESIS_ENABLE_PN168_RETENCION_EAGLE=0
GENESIS_ENABLE_PN175_CIERRE_FORZADO=0
GENESIS_ENABLE_PN177_RESERVA=0
GENESIS_ENABLE_PN77_FP8_LM_HEAD=0
GENESIS_ENABLE_PN12_FFN_INTERMEDIATE_POOL=0
GENESIS_ENABLE_PN56_QWEN3CODER_XML_FALLBACK=0
GENESIS_ENABLE_P59_QWEN3_TOOL_RECOVERY=0
GENESIS_ENABLE_P69_LONG_CTX_TOOL_REMINDER=0
GENESIS_ENABLE_PN51_QWEN3_STREAMING_THINKING_DISABLED=0
GENESIS_ENABLE_PN66=0
VLLM_FLOAT32_MATMUL_PRECISION=high
VLLM_MULTI_STREAM_GEMM_TOKEN_THRESHOLD=1024
VLLM_USE_FLASHINFER_SAMPLER=1
VLLM_WORKER_MULTIPROC_METHOD=spawn
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True,max_split_size_mb:512
CUDA_DEVICE_SCHEDULE=1
OMP_NUM_THREADS=1
PYTHONHASHSEED=0
EOF
if [[ -n ${EXTRA_ENV:-} ]]; then tr ' ' '\n' <<<"$EXTRA_ENV" >> "$env_file"; fi
snapshot=()
if [[ ${CHECKPOINT:-0} == 1 ]]; then
    [[ -s work/checkpoint-token ]] || (umask 077; head -c 32 /dev/urandom | od -An -tx1 | tr -d ' \n' > work/checkpoint-token)
    echo "GENESIS_GLIMMER_CHECKPOINT_TOKEN_FILE=/work/checkpoint-token" >> "$env_file"
    snapshot=(--worker-extension-cls vllm._genesis.glimmer.snapshot.GlimmerSnapshotWorker
              --middleware vllm._genesis.glimmer.checkpoint_api.GlimmerCheckpointMiddleware)
fi
memory=(--gpu-memory-utilization "${UTIL:-0.95}")
[[ -n ${KV_BYTES:-} ]] && memory=(--kv-cache-memory-bytes "$KV_BYTES")
offload=()
if [[ $l2 != 0 ]]; then
    offload=(--kv-transfer-config "{\"kv_connector\": \"OffloadingConnector\", \"kv_role\": \"kv_both\", \"kv_connector_extra_config\": {\"spec_name\": \"TieringOffloadingSpec\", \"cpu_bytes_to_use\": $l2, \"eviction_policy\": \"arc\", \"store_threshold\": 1, \"secondary_tiers\": []}}")
fi
spec=()
if [[ ${SPEC_K:-8} != 0 ]]; then
    spec=(--speculative-config "{\"method\":\"dflash\",\"model\":\"/models/draft\",\"num_speculative_tokens\":${SPEC_K:-8}}")
fi
auth=()
[[ -n ${API_KEY:-} ]] && auth=(--api-key "$API_KEY")
read -r -a extra <<<"${EXTRA_ARGS:-}"
docker run -d --name "$name" --network host --gpus all --ipc=host --shm-size 16g \
  --env-file "$env_file" \
  -v "$PWD/deploy/_genesis:/usr/local/lib/python3.12/dist-packages/vllm/_genesis:ro" \
  -v "$PWD:/port:ro" -v "$PWD/work:/work" -v "$MODELS:/models:ro" \
  --entrypoint /bin/bash "$image" \
  -c 'python3 -m vllm._genesis.patches.apply_all; exec vllm serve "$@"' -- \
  /models/target --served-model-name muse-glimmer-1.5-30b --host "$host" --port "$port" \
  --tensor-parallel-size 2 --dtype float16 --quantization compressed-tensors --trust-remote-code \
  --kv-cache-dtype int8_per_token_head --attention-backend TRITON_ATTN --block-size 128 \
  --max-model-len "${MAXLEN:-1048576}" "${memory[@]}" \
  --max-num-seqs "${MAX_SEQS:-11}" --max-num-batched-tokens 8192 --enable-chunked-prefill \
  --long-prefill-token-threshold 2640 --enable-prefix-caching --generation-config auto \
  --enable-prompt-tokens-details --disable-access-log-for-endpoints /metrics,/health \
  --enable-auto-tool-choice --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer \
  --chat-template-content-format openai \
  --limit-mm-per-prompt '{"image":32,"video":0}' --mm-processor-cache-gb 1 \
  --enable-flashinfer-autotune --enable-cumem-allocator "${offload[@]}" \
  --performance-mode throughput --cudagraph-capture-sizes 4 8 12 16 20 24 28 32 36 40 \
  --async-scheduling --scheduling-policy priority \
  "${spec[@]}" "${snapshot[@]}" "${auth[@]}" "${extra[@]}"
echo "started $name: http://$host:$port/v1 (model muse-glimmer-1.5-30b); docker logs -f $name"
