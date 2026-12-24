#!/usr/bin/env bash
# Run only with a CANN build linked against the PI0.5 Ascend C library.
set -eu
if [[ $# -ne 2 ]]; then
    echo "Usage: $0 /path/to/llama-server /path/to/pi05" >&2
    exit 2
fi
[[ -x "$1" && -r "$2/pi_llm.gguf" && -r "$2/mmproj-model-f16.gguf" ]] || {
    echo "Missing server executable or PI0.5 GGUF pair" >&2
    exit 2
}
export PI_MODEL=pi05 PI0_PERSISTENT_DECODE=1 PI0_DECODE_UNROLL=10
export GGML_CANN_WEIGHT_NZ=off GGML_CANN_OPERATOR_FUSION=off
export GGML_CANN_ACL_GRAPH="${GGML_CANN_ACL_GRAPH:-on}"
export GGML_CANN_AE_GRAPH_ONLY=on GGML_CANN_AE_ROPE_CACHE=on
export PI05_CACHE_TIME_MODULATION=1 PI05_FP16_SHARED_CAST=0 PI05_FP16_SHARED_CAST_VISION=0
export PI05_FUSE_NORM=1 PI05_FUSE_RESIDUAL=1 PI05_FUSE_GEGLU=1
export EAGLE_AE_FAST_PREP=1 EAGLE_GRAPH_UID_FAST=on EAGLE_TIME_UPLOAD_ONCE=1
export EAGLE_AE_FLAT_ATTN=1 EAGLE_AE_KV_BUFFER=1 EAGLE_PREFIX_ASYNC_COPY=1
export EAGLE_VISION_DEVICE_BRIDGE=1 EAGLE_NORM_F16=1 EAGLE_PREFIX_GRAPH_REUSE=1
export EAGLE_PIXEL_STAGING_REUSE=1 EAGLE_DEVICE_PREFIX_BORROW=1 EAGLE_VISION_GRAPH_REUSE=1
export EAGLE_PREFIX_ROPE_CACHE=on EAGLE_PREFIX_ACL=on EAGLE_VISION_ACL=on
export EAGLE_ATTENTION_READY=1 EAGLE_ATTENTION_GROUPS=2
exec "$1" -m "$2/pi_llm.gguf" --mmproj "$2/mmproj-model-f16.gguf" \
    -ngl 99 -dev CANN0 -sm none -fa off --chat-template vicuna \
    --host 127.0.0.1 --port 8080 -np 1 -c 4096 -t 4 -tb 4
