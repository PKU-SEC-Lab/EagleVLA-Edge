#include "kernel_operator.h"
using namespace AscendC;

// Fixed AE width 1024. A block handles one action row. Separate vector Mul/Add
// preserves the original modulation and gated-residual arithmetic ordering.
extern "C" __global__ __aicore__ void eagle_residual(GM_ADDR residual, GM_ADDR branch, GM_ADDR gate, GM_ADDR out) {
    constexpr uint32_t           N = 1024;
    TPipe                        pipe;
    TQue<QuePosition::VECIN, 1>  iq;
    TQue<QuePosition::VECOUT, 1> oq;
    pipe.InitBuffer(iq, 1, N * 3 * sizeof(float));
    pipe.InitBuffer(oq, 1, N * sizeof(float));
    GlobalTensor<float> r, b, g, y;
    r.SetGlobalBuffer((__gm__ float *) residual + GetBlockIdx() * N, N);
    b.SetGlobalBuffer((__gm__ float *) branch + GetBlockIdx() * N, N);
    g.SetGlobalBuffer((__gm__ float *) gate, N);
    y.SetGlobalBuffer((__gm__ float *) out + GetBlockIdx() * N, N);
    auto in = iq.AllocTensor<float>();
    DataCopy(in, r, N);
    DataCopy(in[N], b, N);
    DataCopy(in[2 * N], g, N);
    iq.EnQue(in);
    in     = iq.DeQue<float>();
    auto o = oq.AllocTensor<float>();
    Mul(o, in[N], in[2 * N], N);
    Add(o, in, o, N);
    oq.EnQue(o);
    o = oq.DeQue<float>();
    DataCopy(y, o, N);
    oq.FreeTensor(o);
    iq.FreeTensor(in);
}

extern "C" __global__ __aicore__ void eagle_norm(GM_ADDR input, GM_ADDR scale, GM_ADDR shift, GM_ADDR out, float eps) {
    constexpr uint32_t           N = 1024;
    TPipe                        pipe;
    TQue<QuePosition::VECIN, 1>  iq;
    TQue<QuePosition::VECOUT, 1> oq;
    TBuf<TPosition::VECCALC>     tmp;
    pipe.InitBuffer(iq, 1, N * 3 * sizeof(float));
    pipe.InitBuffer(oq, 1, N * sizeof(float));
    pipe.InitBuffer(tmp, N * 3 * sizeof(float));
    GlobalTensor<float> x, s, b, y;
    x.SetGlobalBuffer((__gm__ float *) input + GetBlockIdx() * N, N);
    s.SetGlobalBuffer((__gm__ float *) scale, N);
    b.SetGlobalBuffer((__gm__ float *) shift, N);
    y.SetGlobalBuffer((__gm__ float *) out + GetBlockIdx() * N, N);
    auto in = iq.AllocTensor<float>();
    DataCopy(in, x, N);
    DataCopy(in[N], s, N);
    DataCopy(in[2 * N], b, N);
    iq.EnQue(in);
    in     = iq.DeQue<float>();
    auto o = oq.AllocTensor<float>();
    auto t = tmp.Get<float>();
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
    oq.EnQue(o);
    o = oq.DeQue<float>();
    DataCopy(y, o, N);
    oq.FreeTensor(o);
    iq.FreeTensor(in);
}

// Two FP16 projection outputs -> FP32 tanh-GELU and product -> FP16.
// The GELU sequence follows the installed CANN arch35 Gelu DAG. The Axpy
// step is intentional: replacing it with an algebraic rewrite changes rounding.
extern "C" __global__ __aicore__ void eagle_geglu(GM_ADDR gate, GM_ADDR up, GM_ADDR out) {
    constexpr uint32_t           N = 1024;
    TPipe                        pipe;
    TQue<QuePosition::VECIN, 1>  iq;
    TQue<QuePosition::VECOUT, 1> oq;
    TBuf<TPosition::VECCALC>     tmp;
    pipe.InitBuffer(iq, 1, N * 2 * sizeof(half));
    pipe.InitBuffer(oq, 1, N * sizeof(half));
    pipe.InitBuffer(tmp, N * 4 * sizeof(float));
    GlobalTensor<half> g, u, y;
    g.SetGlobalBuffer((__gm__ half *) gate + GetBlockIdx() * N, N);
    u.SetGlobalBuffer((__gm__ half *) up + GetBlockIdx() * N, N);
    y.SetGlobalBuffer((__gm__ half *) out + GetBlockIdx() * N, N);
    auto in = iq.AllocTensor<half>();
    DataCopy(in, g, N);
    DataCopy(in[N], u, N);
    iq.EnQue(in);
    in     = iq.DeQue<half>();
    auto o = oq.AllocTensor<half>();
    auto t = tmp.Get<float>();
    Cast(t, in, RoundMode::CAST_NONE, N);
    Cast(t[N], in[N], RoundMode::CAST_NONE, N);
    Mul(t[2 * N], t, t, N);
    Mul(t[2 * N], t[2 * N], t, N);
    Axpy(t[2 * N], t, float(1 / 0.044715), N);
    Muls(t[2 * N], t[2 * N], float(-1.595769121 * 0.044715), N);
    Exp(t[2 * N], t[2 * N], N);
    Adds(t[2 * N], t[2 * N], 1.0f, N);
    Div(t[3 * N], t, t[2 * N], N);
    Mul(t[3 * N], t[3 * N], t[N], N);
    Cast(o, t[3 * N], RoundMode::CAST_RINT, N);
    oq.EnQue(o);
    o = oq.DeQue<half>();
    DataCopy(y, o, N);
    oq.FreeTensor(o);
    iq.FreeTensor(in);
}

#ifndef ASCENDC_CPU_DEBUG
extern "C" void eagle_launch_residual(void * r, void * b, void * g, void * y, void * stream) {
    eagle_residual<<<10, nullptr, stream>>>((uint8_t *) r, (uint8_t *) b, (uint8_t *) g, (uint8_t *) y);
}

extern "C" void eagle_launch_norm(void * x, void * s, void * b, void * y, float eps, void * stream) {
    eagle_norm<<<10, nullptr, stream>>>((uint8_t *) x, (uint8_t *) s, (uint8_t *) b, (uint8_t *) y, eps);
}

extern "C" void eagle_launch_geglu(void * g, void * u, void * y, void * stream) {
    eagle_geglu<<<40, nullptr, stream>>>((uint8_t *) g, (uint8_t *) u, (uint8_t *) y);
}
#endif
