#include "kernel_operator.h"
using namespace AscendC;

// Append only the action suffix to the prepared K/V buffer.
extern "C" __global__ __aicore__ void eagle_kv_append(GM_ADDR  key,
                                                      GM_ADDR  value,
                                                      GM_ADDR  packed,
                                                      uint32_t total_tokens) {
    constexpr uint32_t                                   D = 256, T = 10;
    uint32_t                                             block = GetBlockIdx(), which = block / T, token = block % T;
    TPipe                                                pipe;
    TQueBind<QuePosition::VECIN, QuePosition::VECOUT, 1> iq;
    pipe.InitBuffer(iq, 1, D * sizeof(float));
    GlobalTensor<float> input, output;
    input.SetGlobalBuffer((__gm__ float *) (which ? value : key) + token * D);
    output.SetGlobalBuffer((__gm__ float *) packed + (which * total_tokens + total_tokens - T + token) * D);
    auto in = iq.AllocTensor<float>();
    DataCopy(in, input, D);
    iq.EnQue(in);
    in = iq.DeQue<float>();
    DataCopy(output, in, D);
    iq.FreeTensor(in);
}
#ifndef ASCENDC_CPU_DEBUG
extern "C" void eagle_launch_kv_append(void * k, void * v, void * out, uint32_t total, void * stream) {
    eagle_kv_append<<<20, nullptr, stream>>>((uint8_t *) k, (uint8_t *) v, (uint8_t *) out, total);
}

#endif
