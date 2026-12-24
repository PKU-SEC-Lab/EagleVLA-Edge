# PI0.5 on Ascend 950

This path runs a single PI0.5 foreground session on Linux with CANN 9.3.0
and Ascend950DT_9574. It captures the vision encoder, prefix encoder and
ten-step Action Expert trajectory with ACL Graph. The model reuses device
buffers, cached time modulation and rotary coefficients. Ascend C kernels
handle normalization with FP16 output, residual updates, GEGLU and attention
input preparation. The latter combines conversion, rotary embedding, scaling
and writes to the action section of the KV buffer.

Use the [PI0.5 GGUF pair](https://huggingface.co/diantoudefengshan/EagleVLA-GGUF/tree/8e7c87066c693f43feb36e605a8b2dc779125560/pi05)
and matching normalization statistics. The launcher uses CANN0, one slot,
two camera images and ten action tokens. Keep weights, adapters and device
selection fixed for the lifetime of the process.

## Build

Run from the repository root with a CANN-compatible Python environment.
Build the Ascend C library separately and keep it at its configured path.

```bash
export CANN_ROOT=/usr/local/Ascend/cann
source "$CANN_ROOT/set_env.sh"
cmake -S ggml/src/ggml-cann/pi05 -B build-pi05-kernels \
    -DCMAKE_BUILD_TYPE=Release -DSOC_VERSION=Ascend950DT_9574 \
    -DASCEND_CANN_PACKAGE_PATH="$CANN_ROOT"
cmake --build build-pi05-kernels -j3
cmake -S . -B build-pi05 -DCMAKE_BUILD_TYPE=Release \
    -DGGML_CANN=ON -DGGML_CUDA=OFF -DUSE_ACL_GRAPH=ON \
    -DSOC_TYPE=Ascend950DT_9574 -DCANN_INSTALL_DIR="$CANN_ROOT" \
    -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF \
    -DGGML_CANN_PI05_LIBRARY="$PWD/build-pi05-kernels/lib/libpi05_fusions.so"
cmake --build build-pi05 --target llama-server -j4
```

## Prepare the static operator package

The reported run selected a private installation of CANN static operators
before graph capture. Generate the 29 compiler inputs in a new directory.
They target the measured shapes, including a prefix of 570 tokens and
ten action tokens. Other shapes or toolkit versions can change kernel selection.
The repository contains the generator and kernel sources only.

```bash
export HI_PYTHON="$(command -v python3)"
export PYTHONPATH="$CANN_ROOT/python/site-packages/opc_tool:${PYTHONPATH:-}"
export STATIC_DIR="$PWD/build-pi05-static"
(
    set -e
    "$HI_PYTHON" scripts/pi05_ascend_specs.py "$STATIC_DIR/specs"
    mkdir -p "$STATIC_DIR/compiled" "$STATIC_DIR/install"
    "$HI_PYTHON" "$CANN_ROOT/python/site-packages/op_compile_tool/op_compiler_tool.py" \
        --op_params_dir="$STATIC_DIR/specs" --output="$STATIC_DIR/compiled/" \
        --soc_version=Ascend950DT_9574 --enable_super_kernel \
        --follow_op_params_jit=true --job=2
    packages=("$STATIC_DIR"/compiled/*.run)
    [[ ${#packages[@]} -eq 1 && -f "${packages[0]}" ]] || exit 1
    bash "${packages[0]}" --install-path="$STATIC_DIR/install" -q
    test -f "$STATIC_DIR/install/static_kernel/ai_core/config.ini"
)
```

Check that installation succeeded before selecting this package. The compiler
flag enables package support. The Action Expert still runs multiple kernels.

## Run and check replay

In the server shell, set the paths for your model and statistics. Use a clean
environment with the default PI0.5 noise generator for both processes.

```bash
export MODEL_DIR=/path/to/pi05
export PI0_NORM_STATS_JSON=/path/to/norm_stats.json
unset PI0_ACTION_NOISE_BIN
export EAGLE_STATIC_KERNEL_PATH="$STATIC_DIR/install"
export SERVER="$PWD/build-pi05/bin/llama-server"
```

For an eager reference, start the server with capture disabled. The reference
uses the same numerical options as the optimized launcher.

```bash
GGML_CANN_ACL_GRAPH=off bash scripts/run_pi05_ascend.sh "$SERVER" "$MODEL_DIR"
```

In a second shell on the same host, prepare observation directories `A` and
`B`. Each needs `scene.png`, `wrist.png` and `input.json` with a string
`instruction` and an array `state_padded` of 32 normalized, padded values.
Use different images of equal dimensions and the same instruction. The
[foreground API](foreground_server_usage.md) reads the images by local path.

```bash
python3 scripts/check_pi05_replay.py A B --save eager.json
```

Stop the eager process and launch the optimized server in the first shell.

```bash
bash scripts/run_pi05_ascend.sh "$SERVER" "$MODEL_DIR"
```

Check stderr for `EAGLE_STATIC_KERNEL selected`. To inspect capture and replay,
use `GGML_CANN_GRAPH_TRACE=on` for a separate diagnostic run. Keep tracing off
during measurement. In the second shell, run the following command.

```bash
python3 scripts/check_pi05_replay.py A B --compare eager.json --timings run1.json
```

The check submits A, A, B, A and requires finite 10 × 32 raw actions, an
output change for B, restoration of A and exact agreement with the saved
actions. Timing then uses A for 50 warmup and 50 measured requests. Each
response is checked against A. Repeat with a fresh server and `run2.json`.
Combine both files from the repository root to compute pooled percentiles.

```bash
python3 - <<'PY'
import json
from pathlib import Path
from scripts.check_pi05_replay import summarize

summarize([row for path in ("run1.json", "run2.json")
           for row in json.loads(Path(path).read_text())])
PY
```

## Measurement protocol

The [README](../README.md#pi05-inference-latency) reports earlier measurements
on a shared device with a fixed LIBERO-Spatial task 0 observation. The input
included two images, a normalized state, a fixed instruction and the default
initial noise. These measurements describe single-request latency. They do
not measure closed-loop success or guarantee latency for a new build.

- **Baseline and graph reuse** used four runs each with 20 warmup and 100
  measured requests per run. The baseline advanced one denoising step at a
  time. The graph row unrolled all ten steps and replayed the Action Expert.
- **Dataflow and kernel optimizations** used two processes, each with six
  validation requests, 50 warmups and 50 measured requests. The check above
  uses four validation requests as a compact replay test. The published
  summary pools all 100 measured requests with no outlier removal.
- **Total** is the median of `vit_ms + encode_ms + decode_ms` computed per
  request. Stage medians are calculated separately. The foreground response
  field `total_ms` omits ViT. Model time excludes HTTP and client setup.

The optimized model P50 was **41.91 ms**, P90 was **48.74 ms** and the
maximum was **735.17 ms**. The inference HTTP round-trip P50 was **45.38 ms**.
The original observation files, weights and generated packages are external
to this repository. Use the same inputs when comparing builds.
