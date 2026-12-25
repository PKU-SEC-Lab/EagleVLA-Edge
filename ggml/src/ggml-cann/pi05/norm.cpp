#include "kernel_operator.h"
using namespace AscendC;

// Identical FP32 normalization DAG, fused final rounding to FP16.
extern "C" __global__ __aicore__ void eagle_norm_f16(GM_ADDR input,
                                                     GM_ADDR scale,
                                                     GM_ADDR shift,
                                                     GM_ADDR out,
                                                     float   eps) {
    constexpr uint32_t           N = 1024;
    TPipe                        pipe;
    TQue<QuePosition::VECIN, 1>  iq;
    TQue<QuePosition::VECOUT, 1> oq;
    TBuf<TPosition::VECCALC>     tmp;
    pipe.InitBuffer(iq, 1, N * 3 * sizeof(float));
    pipe.InitBuffer(oq, 1, N * sizeof(half));
    pipe.InitBuffer(tmp, N * 4 * sizeof(float));
    GlobalTensor<float> x, s, b;
    GlobalTensor<half>  y;
    x.SetGlobalBuffer((__gm__ float *) input + GetBlockIdx() * N, N);
    s.SetGlobalBuffer((__gm__ float *) scale, N);
    b.SetGlobalBuffer((__gm__ float *) shift, N);
    y.SetGlobalBuffer((__gm__ half *) out + GetBlockIdx() * N, N);
    auto in = iq.AllocTensor<float>();
    DataCopy(in, x, N);
    DataCopy(in[N], s, N);
    DataCopy(in[2 * N], b, N);
    iq.EnQue(in);
    in     = iq.DeQue<float>();
    auto t = tmp.Get<float>();
    auto o = t[3 * N];
    Mul(t, in, in, N);
    ReduceSum(t[N], t, t[2 * N], N);
    Muls(t[N], t[N], 1.0f / N, 8);
    Adds(t[N], t[N], eps, 8);
    Rsqrt(t[N], t[N], 8);
    PipeBarrier<PIPE_ALL>();
    float factor = t.GetValue(N);
    Muls(o, in, factor, N);
    Mul(t, o, in[N], N);
    Add(o, o, t, N);
    Add(o, o, in[2 * N], N);
    auto h = oq.AllocTensor<half>();
    Cast(h, o, RoundMode::CAST_RINT, N);
    oq.EnQue(h);
    h = oq.DeQue<half>();
    DataCopy(y, h, N);
    oq.FreeTensor(h);
    iq.FreeTensor(in);
}
#ifndef ASCENDC_CPU_DEBUG
extern "C" void eagle_launch_norm_f16(void * x, void * s, void * b, void * y, float eps, void * stream) {
    eagle_norm_f16<<<10, nullptr, stream>>>((uint8_t *) x, (uint8_t *) s, (uint8_t *) b, (uint8_t *) y, eps);
}
#endif
